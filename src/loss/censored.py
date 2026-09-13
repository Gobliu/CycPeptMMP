"""Unified Censored MSE for Single and Pair modes.

Treats assay detection bounds (PAMPA_norm in [-1, 1]) as one-sided constraints:
  - upper bound (true <= target): predicting below target is consistent with truth (resid = 0 or alpha * resid)
  - lower bound (true >= target): predicting above target is consistent with truth (resid = 0 or alpha * resid)
  - uncensored: standard residual pred - target.
Leaky censoring scales the residual by alpha, penalizing bound-consistent
predictions by alpha * |resid| in MAE and alpha^2 * resid^2 in MSE.
"""

from __future__ import annotations

import logging
from typing import Any
import torch

from src.loss.base import BaseObjective
from src.loaders.pair_dataset import collate_edges

_CLAMP = 1.0
_CLAMP_ATOL = 1e-5


# ---------------------------------------------------------------------------
# Core Censoring Math
# ---------------------------------------------------------------------------
def censored_residual(
    pred: torch.Tensor,
    target: torch.Tensor,
    is_upper: torch.Tensor | None = None,
    is_lower: torch.Tensor | None = None,
    alpha: float = 0.0,
) -> torch.Tensor:
    """Compute the one-sided (or leaky) censored residual: pred - target.

    Args:
        pred: Predicted values.
        target: Observed targets.
        is_upper: Boolean mask where true value <= target (upper bound).
        is_lower: Boolean mask where true value >= target (lower bound).
        alpha: Weight for bound-consistent residuals (0.0 = hard censoring, >0.0 = leaky censoring).
    """
    if pred.shape != target.shape:
        raise ValueError(
            f"shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}"
        )

    resid = pred - target
    if is_upper is None and is_lower is None:
        return resid

    if is_upper is None:
        is_upper = torch.zeros_like(target, dtype=torch.bool)
    if is_lower is None:
        is_lower = torch.zeros_like(target, dtype=torch.bool)

    # Upper bound: predicting below is consistent (free / leaky).
    # Lower bound: predicting above is consistent (free / leaky).
    bound_consistent = (is_upper & (resid < 0)) | (is_lower & (resid > 0))

    if alpha == 0.0:
        return torch.where(bound_consistent, torch.zeros_like(resid), resid)
    return torch.where(bound_consistent, alpha * resid, resid)


def censored_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    is_upper: torch.Tensor | None = None,
    is_lower: torch.Tensor | None = None,
    alpha: float = 0.0,
) -> torch.Tensor:
    """Mean squared censored residual."""
    resid = censored_residual(pred, target, is_upper, is_lower, alpha=alpha)
    return (resid ** 2).mean()


def censored_mae(
    pred: torch.Tensor,
    target: torch.Tensor,
    is_upper: torch.Tensor | None = None,
    is_lower: torch.Tensor | None = None,
    alpha: float = 0.0,
) -> torch.Tensor:
    """Mean absolute censored residual."""
    resid = censored_residual(pred, target, is_upper, is_lower, alpha=alpha)
    return resid.abs().mean()


def delta_bound_direction(
    pampa_i: torch.Tensor,
    pampa_j: torch.Tensor,
    assert_no_same_end_clamped: bool = True,
    clamp_val: float = _CLAMP,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive (is_upper, is_lower) boolean masks for pair Delta_y = y_i - y_j.

    A clipped endpoint turns the observed difference into a one-sided bound:
      * i at the floor or j at the ceiling  -> true Delta <= observed (upper bound)
      * i at the ceiling or j at the floor  -> true Delta >= observed (lower bound)
    Both endpoints clipped at opposite ends agree on the side, so they are
    ordinary one-sided edges with a certain direction. Both clipped at the
    same end give an observed difference of 0 with unknown sign; such edges
    carry no direction, get neither mask, and raise unless
    ``assert_no_same_end_clamped`` is False. The training filter
    ``clamp_min_absdiff`` removes them upstream.
    """
    ci = pampa_i.abs() >= (clamp_val - _CLAMP_ATOL)
    cj = pampa_j.abs() >= (clamp_val - _CLAMP_ATOL)
    same_end = ci & cj & ((pampa_i < 0) == (pampa_j < 0))
    if assert_no_same_end_clamped and bool(same_end.any()):
        raise ValueError(
            f"delta_bound_direction: {int(same_end.sum())} edge(s) have both "
            "endpoints clamped at the same end. Check clamp_min_absdiff."
        )
    directional = (ci | cj) & ~same_end
    upper = directional & ((ci & (pampa_i < 0)) | (cj & (pampa_j > 0)))
    lower = directional & ~upper
    return upper, lower


def _require_alpha(loss_cfg: dict) -> float:
    """Read the leak weight, rejecting a negative one at construction.

    ``validate_config`` also bounds it, but only on the YAML path; an objective
    built directly in a test or notebook would otherwise take any value.
    """
    alpha = float(loss_cfg.get("alpha", 0.0))
    if alpha < 0.0:
        raise ValueError(f"loss.alpha must be >= 0; got {alpha}")
    return alpha


def _empty_metrics(regime_name: str) -> dict[str, float]:
    """Metrics for a pool with no samples -- the same keys a full pool emits.

    MetricsCsvLogger fixes the CSV header from the first row it writes and
    drops unknown keys from later rows. An empty pool at epoch 0 that returned
    a shorter dict would therefore delete these columns from the whole run.
    """
    return {
        f"{regime_name}/n": 0,
        f"{regime_name}/MAE": float("nan"),
        f"{regime_name}/RMSE": float("nan"),
        f"{regime_name}/uncensored_n": 0,
        f"{regime_name}/uncensored_MAE": float("nan"),
    }


def _uncensored_metrics(
    all_resid: torch.Tensor,
    censored: torch.Tensor,
    regime_name: str,
) -> dict[str, float]:
    """MAE restricted to samples with no censored bound, as a diagnostic.

    The headline ``MAE`` is a *censored* residual: a prediction that runs past
    a bound in the free direction scores 0, so the number rewards compliance
    with the bounds as well as accuracy, and a model can lower it by pushing
    censored samples further out. That effect is bounded by ``alpha`` when
    leaky censoring is on and unbounded when ``alpha == 0``.

    This splits the part that is a plain error -- samples where nothing was
    censored, so the residual is just ``pred - target``. Early stopping still
    watches the censored ``MAE`` (see ``val_metric_key``); this is only logged
    beside it, so the two can be compared when reading a run.
    """
    uncensored = all_resid[~censored]
    n = int(uncensored.numel())
    return {
        f"{regime_name}/uncensored_n": n,
        f"{regime_name}/uncensored_MAE": uncensored.abs().mean().item() if n else float("nan"),
    }


# ---------------------------------------------------------------------------
# Single Mode Objective
# ---------------------------------------------------------------------------
class SingleCensoredMseObjective(BaseObjective):
    """Censored MSE objective for Single peptide property prediction."""

    val_metric_key = "val/MAE"
    train_metric_name = "train/MAE"

    def __init__(self, loss_cfg: dict) -> None:
        self.censor_lo = float(loss_cfg.get("censor_lo", -_CLAMP))
        self.censor_hi = float(loss_cfg.get("censor_hi", _CLAMP))
        self.alpha = _require_alpha(loss_cfg)

    def assert_targets_censored(self, y: torch.Tensor) -> None:
        """Refuse to run censored MSE on a pool that contains nothing censored.

        Called by the train script once the loader exists, because this cannot
        be decided from config alone. Choosing ``censored_mse`` and then
        pointing ``data.sources`` at graphs whose peptides were all filtered
        above the bounds produces all-False masks at every step, so the run is
        plain MSE while the config and the logs say otherwise -- the failure
        that ``assert_sources_valid`` cannot see.
        """
        is_upper, is_lower = self.get_masks(y)
        if not bool(is_upper.any() or is_lower.any()):
            raise ValueError(
                f"censored_mse: no target reaches a censoring bound "
                f"[{self.censor_lo}, {self.censor_hi}] in a pool of {y.numel()} "
                "peptides, so every mask is empty and this is plain MSE. Either "
                "point data.sources at graphs that retain clipped peptides, or "
                "narrow censor_lo/censor_hi to where this assay actually saturates."
            )

    def get_masks(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (is_upper, is_lower) masks from single PAMPA targets."""
        is_upper = y <= (self.censor_lo + _CLAMP_ATOL)
        is_lower = y >= (self.censor_hi - _CLAMP_ATOL)
        return is_upper, is_lower

    def training_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        is_upper: torch.Tensor | None = None,
        is_lower: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if is_upper is None or is_lower is None:
            is_upper, is_lower = self.get_masks(target)
        return censored_mse(pred, target, is_upper, is_lower, alpha=self.alpha)

    def train_metric(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        is_upper: torch.Tensor | None = None,
        is_lower: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> float:
        if is_upper is None or is_lower is None:
            is_upper, is_lower = self.get_masks(target)
        return censored_mae(pred, target, is_upper, is_lower, alpha=self.alpha).item()

    @torch.no_grad()
    def evaluate(
        self,
        model: torch.nn.Module,
        pids: list[int],
        loader: Any,
        device: torch.device,
        regime_name: str = "val",
        batch_size: int = 256,
    ) -> dict[str, float]:
        """Evaluate validation MAE and RMSE."""
        if len(pids) == 0:
            return _empty_metrics(regime_name)

        model.eval()
        resid_chunks, censored_chunks = [], []

        for batch_in, y in loader.iter_peptide_batches(pids, batch_size):
            batch_in = loader.to_device(batch_in, device)
            y = y.to(device)
            pred = model(batch_in)
            is_upper, is_lower = self.get_masks(y)
            resid = censored_residual(pred, y, is_upper, is_lower, alpha=self.alpha)
            resid_chunks.append(resid.cpu())
            censored_chunks.append((is_upper | is_lower).cpu())

        if not resid_chunks:
            return _empty_metrics(regime_name)

        all_resid = torch.cat(resid_chunks)
        return {
            f"{regime_name}/n": int(all_resid.numel()),
            f"{regime_name}/MAE": all_resid.abs().mean().item(),
            f"{regime_name}/RMSE": (all_resid ** 2).mean().sqrt().item(),
            **_uncensored_metrics(all_resid, torch.cat(censored_chunks), regime_name),
        }


# ---------------------------------------------------------------------------
# Pair Mode Objective
# ---------------------------------------------------------------------------
class PairCensoredMseObjective(BaseObjective):
    """Censored MSE objective for Pairwise Delta_y prediction."""

    val_metric_key = "R2_val/MAE"
    train_metric_name = "train/MAE"

    def __init__(self, loss_cfg: dict) -> None:
        self.alpha = _require_alpha(loss_cfg)
        # Pair censoring reads the same YAML bounds as Single rather than a
        # module constant, so changing the normalization does not silently move
        # one mode and not the other. delta_bound_direction tests |y| against a
        # single value, so asymmetric bounds cannot be expressed here -- say so
        # instead of quietly using the ceiling for both ends.
        censor_lo = float(loss_cfg.get("censor_lo", -_CLAMP))
        censor_hi = float(loss_cfg.get("censor_hi", _CLAMP))
        if censor_lo != -censor_hi:
            raise ValueError(
                f"pair censored_mse needs symmetric bounds; got censor_lo="
                f"{censor_lo}, censor_hi={censor_hi}. The pair bound direction "
                "is derived from |PAMPA_norm| against one clamp value."
            )
        self.clamp_val = censor_hi

    def assert_edges_valid(self, edges: Any, pool_name: str) -> None:
        """Check a whole edge pool for same-end clamped edges, once, on CPU.

        The per-step path cannot afford this check: ``delta_bound_direction``
        ends in ``bool(same_end.any())``, and on CUDA tensors that forces a
        device-to-host sync every batch, stalling the kernel pipeline. Run over
        each pool at startup instead -- the pools are fixed for the run, so one
        pass proves the invariant for every batch drawn from them, and the hot
        path then passes ``assert_no_same_end_clamped=False``.
        """
        if len(edges) == 0:
            return
        try:
            delta_bound_direction(
                torch.tensor(edges["pampa_i"].values, dtype=torch.float32),
                torch.tensor(edges["pampa_j"].values, dtype=torch.float32),
                clamp_val=self.clamp_val,
            )
        except ValueError as exc:
            raise ValueError(f"edge pool {pool_name!r}: {exc}") from exc

    def training_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        is_upper: torch.Tensor | None = None,
        is_lower: torch.Tensor | None = None,
        pampa_i: torch.Tensor | None = None,
        pampa_j: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if is_upper is None or is_lower is None:
            if pampa_i is None or pampa_j is None:
                raise ValueError("Either (is_upper, is_lower) or (pampa_i, pampa_j) must be provided.")
            # Guard runs once per pool in assert_edges_valid; repeating it here
            # would sync CUDA->CPU on every batch.
            is_upper, is_lower = delta_bound_direction(
                pampa_i, pampa_j, assert_no_same_end_clamped=False, clamp_val=self.clamp_val,
            )
        return censored_mse(pred, target, is_upper, is_lower, alpha=self.alpha)

    def train_metric(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        is_upper: torch.Tensor | None = None,
        is_lower: torch.Tensor | None = None,
        pampa_i: torch.Tensor | None = None,
        pampa_j: torch.Tensor | None = None,
    ) -> float:
        if is_upper is None or is_lower is None:
            if pampa_i is None or pampa_j is None:
                raise ValueError("Either (is_upper, is_lower) or (pampa_i, pampa_j) must be provided.")
            # Guard runs once per pool in assert_edges_valid; repeating it here
            # would sync CUDA->CPU on every batch.
            is_upper, is_lower = delta_bound_direction(
                pampa_i, pampa_j, assert_no_same_end_clamped=False, clamp_val=self.clamp_val,
            )
        return censored_mae(pred, target, is_upper, is_lower, alpha=self.alpha).item()

    @torch.no_grad()
    def evaluate(
        self,
        model: torch.nn.Module,
        edges: Any,
        loader: Any,
        device: torch.device,
        regime_name: str,
        batch_size: int = 256,
    ) -> dict[str, float]:
        """Evaluate {regime/n, regime/MAE, regime/RMSE} on censored Delta residuals."""
        if len(edges) == 0:
            return _empty_metrics(regime_name)

        model.eval()
        edges = edges.reset_index(drop=True)
        resid_chunks, censored_chunks = [], []

        for start in range(0, len(edges), batch_size):
            rows = edges.iloc[start:start + batch_size]
            batch, idx_A, idx_B = collate_edges(loader, rows)
            batch = loader.to_device(batch, device)
            pred = model(batch, idx_A.to(device), idx_B.to(device))

            delta_y = torch.tensor(rows["pampa_diff"].values, dtype=torch.float32, device=device)
            pampa_i = torch.tensor(rows["pampa_i"].values, dtype=torch.float32, device=device)
            pampa_j = torch.tensor(rows["pampa_j"].values, dtype=torch.float32, device=device)

            # Same default as training: a same-end clamped edge is a config
            # error, not an edge to score. clamp_min_absdiff drops them from
            # every pool before bucketing (their observed gap is exactly 0), so
            # one reaching here means the filter is off. Without the guard it
            # would get neither mask and be scored against a fabricated Delta
            # of 0, quietly corrupting the metric early stopping selects on.
            # Guard runs once per pool in assert_edges_valid; repeating it here
            # would sync CUDA->CPU on every batch.
            is_upper, is_lower = delta_bound_direction(
                pampa_i, pampa_j, assert_no_same_end_clamped=False, clamp_val=self.clamp_val,
            )
            resid = censored_residual(pred, delta_y, is_upper, is_lower, alpha=self.alpha)
            resid_chunks.append(resid.cpu())
            censored_chunks.append((is_upper | is_lower).cpu())

        if not resid_chunks:
            return _empty_metrics(regime_name)

        all_resid = torch.cat(resid_chunks)
        return {
            f"{regime_name}/n": int(all_resid.numel()),
            f"{regime_name}/MAE": all_resid.abs().mean().item(),
            f"{regime_name}/RMSE": (all_resid ** 2).mean().sqrt().item(),
            **_uncensored_metrics(all_resid, torch.cat(censored_chunks), regime_name),
        }

    def assert_sources_valid(self, data_cfg: dict) -> None:
        """The pair graphs keep clipped peptides, so the clipped-edge filter is mandatory."""
        if data_cfg.get("clamp_min_absdiff") is None:
            raise ValueError(
                "censored_mse in pair mode requires a non-null data.clamp_min_absdiff. "
                "Without it, edges with both endpoints clamped at the same end survive "
                "into training, and their Delta carries no direction at all (it is a "
                "difference of two bounds)."
            )
