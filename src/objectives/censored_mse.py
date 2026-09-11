"""Unified Censored MSE for Single and Pair modes.

Treats assay detection bounds (PAMPA_norm in [-1, 1]) as one-sided constraints:
  - upper bound (true <= target): predicting below target is consistent with truth (loss = 0 or alpha * resid^2)
  - lower bound (true >= target): predicting above target is consistent with truth (loss = 0 or alpha * resid^2)
  - uncensored: standard residual pred - target.
"""

from __future__ import annotations

import logging
from typing import Any
import torch

from src.objectives.base import BaseObjective
from src.pair_edge_sampler import collate_edges

_CLAMP = 1.0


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
    ci = pampa_i.abs() >= clamp_val
    cj = pampa_j.abs() >= clamp_val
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


# ---------------------------------------------------------------------------
# Single Mode Objective
# ---------------------------------------------------------------------------
class SingleCensoredMseObjective(BaseObjective):
    """Censored MSE objective for Single peptide property prediction."""

    val_metric_key = "val/MAE"
    train_metric_name = "train/MAE"

    def __init__(self, loss_cfg: dict) -> None:
        self.censor_lo = float(loss_cfg.get("censor_lo", -1.0))
        self.censor_hi = float(loss_cfg.get("censor_hi", 1.0))
        self.alpha = float(loss_cfg.get("alpha", loss_cfg.get("leaky_alpha", 0.0)))

    def get_masks(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (is_upper, is_lower) masks from single PAMPA targets."""
        is_upper = y <= self.censor_lo
        is_lower = y >= self.censor_hi
        return is_upper, is_lower

    def training_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        is_upper: torch.Tensor | None = None,
        is_lower: torch.Tensor | None = None,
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
            return {f"{regime_name}/n": 0, f"{regime_name}/MAE": float("nan"), f"{regime_name}/RMSE": float("nan")}

        model.eval()
        resid_chunks = []

        for batch_in, y in loader.iter_peptide_batches(pids, batch_size, shuffle=False, seed=0):
            batch_in = loader.to_device(batch_in, device)
            y = y.to(device)
            pred = model(batch_in)
            is_upper, is_lower = self.get_masks(y)
            resid = censored_residual(pred, y, is_upper, is_lower, alpha=self.alpha)
            resid_chunks.append(resid.cpu())

        all_resid = torch.cat(resid_chunks)
        return {
            f"{regime_name}/n": int(all_resid.numel()),
            f"{regime_name}/MAE": all_resid.abs().mean().item(),
            f"{regime_name}/RMSE": (all_resid ** 2).mean().sqrt().item(),
        }


# ---------------------------------------------------------------------------
# Pair Mode Objective
# ---------------------------------------------------------------------------
class PairCensoredMseObjective(BaseObjective):
    """Censored MSE objective for Pairwise Delta_y prediction."""

    val_metric_key = "R2_val/MAE"
    train_metric_name = "train/MAE"

    def __init__(self, loss_cfg: dict) -> None:
        self.alpha = float(loss_cfg.get("alpha", loss_cfg.get("leaky_alpha", 0.0)))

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
            is_upper, is_lower = delta_bound_direction(pampa_i, pampa_j, assert_no_same_end_clamped=True)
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
            is_upper, is_lower = delta_bound_direction(pampa_i, pampa_j, assert_no_same_end_clamped=True)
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
            return {
                f"{regime_name}/n": 0,
                f"{regime_name}/MAE": float("nan"),
                f"{regime_name}/RMSE": float("nan"),
            }

        model.eval()
        edges = edges.reset_index(drop=True)
        resid_chunks = []

        for start in range(0, len(edges), batch_size):
            rows = edges.iloc[start:start + batch_size]
            batch, idx_A, idx_B = collate_edges(loader, rows)
            batch = loader.to_device(batch, device)
            pred = model(batch, idx_A.to(device), idx_B.to(device))

            delta_y = torch.tensor(rows["pampa_diff"].values, dtype=torch.float32, device=device)
            pampa_i = torch.tensor(rows["pampa_i"].values, dtype=torch.float32, device=device)
            pampa_j = torch.tensor(rows["pampa_j"].values, dtype=torch.float32, device=device)

            is_upper, is_lower = delta_bound_direction(pampa_i, pampa_j, assert_no_same_end_clamped=False)
            resid = censored_residual(pred, delta_y, is_upper, is_lower, alpha=self.alpha)
            resid_chunks.append(resid.cpu())

        all_resid = torch.cat(resid_chunks)
        return {
            f"{regime_name}/n": int(all_resid.numel()),
            f"{regime_name}/MAE": all_resid.abs().mean().item(),
            f"{regime_name}/RMSE": (all_resid ** 2).mean().sqrt().item(),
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
