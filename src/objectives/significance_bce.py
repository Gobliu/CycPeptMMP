"""Directional significance BCE objective for Pair training."""

from __future__ import annotations

import math
from typing import Any
import torch
import torch.nn.functional as F

from src.objectives.base import BaseObjective
from src.objectives.censored_mse import delta_bound_direction
from src.pair_edge_sampler import collate_edges

_SQRT2 = math.sqrt(2.0)
_NOCLIP_MARKER = "_noclip_pair_graph.pkl"
_CLIP_MARKER = "_pair_graph.pkl"


def soft_significance_label(
    delta_obs: torch.Tensor,
    se_diff: float,
    label_eps: float,
) -> torch.Tensor:
    """t = Phi(delta_obs / se_diff), clamped to [label_eps, 1 - label_eps]."""
    t = 0.5 * (1.0 + torch.erf(delta_obs / (se_diff * _SQRT2)))
    return t.clamp(label_eps, 1.0 - label_eps)


def significance_bce_residual(
    logit: torch.Tensor,
    delta_obs: torch.Tensor,
    is_upper: torch.Tensor | None = None,
    is_lower: torch.Tensor | None = None,
    se_diff: float = 0.13,
    label_eps: float = 0.02,
) -> torch.Tensor:
    """Per-edge BCE-with-logits toward the soft label, one-sided for clamp edges."""
    t = soft_significance_label(delta_obs, se_diff, label_eps)
    bce = F.binary_cross_entropy_with_logits(logit, t, reduction="none")

    if is_upper is None and is_lower is None:
        return bce

    if is_upper is None:
        is_upper = torch.zeros_like(delta_obs, dtype=torch.bool)
    if is_lower is None:
        is_lower = torch.zeros_like(delta_obs, dtype=torch.bool)

    s = torch.sigmoid(logit)
    resid = s - t
    free = (is_upper & (resid < 0)) | (is_lower & (resid > 0))
    return torch.where(free, torch.zeros_like(bce), bce)


def pair_significance_loss(
    logit: torch.Tensor,
    delta_obs: torch.Tensor,
    is_upper: torch.Tensor | None = None,
    is_lower: torch.Tensor | None = None,
    se_diff: float = 0.13,
    label_eps: float = 0.02,
) -> torch.Tensor:
    """Mean directional-significance BCE over the batch."""
    return significance_bce_residual(
        logit, delta_obs, is_upper, is_lower, se_diff, label_eps,
    ).mean()


class PairSignificanceBceObjective(BaseObjective):
    """Directional significance BCE objective for Pair training."""

    val_metric_key = "R2_val/BCE"
    train_metric_name = None

    def __init__(self, loss_cfg: dict) -> None:
        self.se_diff = float(loss_cfg["se_diff"])
        self.label_eps = float(loss_cfg["label_eps"])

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
            is_upper, is_lower = delta_bound_direction(pampa_i, pampa_j, assert_no_both_clamped=True)
        return pair_significance_loss(
            pred, target, is_upper, is_lower, self.se_diff, self.label_eps,
        )

    def train_metric(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        is_upper: torch.Tensor | None = None,
        is_lower: torch.Tensor | None = None,
    ) -> float:
        raise NotImplementedError("SignificanceBceObjective reports no training metric.")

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
        """Evaluate uncensored soft-label BCE, directional accuracy, and clamp accuracy."""
        if len(edges) == 0:
            return {
                f"{regime_name}/n": 0,
                f"{regime_name}/BCE": float("nan"),
                f"{regime_name}/dir_acc": float("nan"),
                f"{regime_name}/clamp_n": 0,
                f"{regime_name}/clamp_acc": float("nan"),
            }

        model.eval()
        edges = edges.reset_index(drop=True)
        bce_sum, n = 0.0, 0
        n_correct, n_decisive = 0, 0
        clamp_correct, clamp_n = 0, 0

        for start in range(0, len(edges), batch_size):
            rows = edges.iloc[start:start + batch_size]
            batch, idx_A, idx_B = collate_edges(loader, rows)
            batch = loader.to_device(batch, device)
            z = model(batch, idx_A.to(device), idx_B.to(device))

            delta_y = torch.tensor(rows["pampa_diff"].values, dtype=torch.float32, device=device)
            pampa_i = torch.tensor(rows["pampa_i"].values, dtype=torch.float32, device=device)
            pampa_j = torch.tensor(rows["pampa_j"].values, dtype=torch.float32, device=device)

            t = soft_significance_label(delta_y, self.se_diff, self.label_eps)
            bce = F.binary_cross_entropy_with_logits(z, t, reduction="none")
            bce_sum += bce.sum().item()
            n += bce.numel()

            pred_pos = z > 0
            true_pos = delta_y > 0
            decisive = delta_y.abs() > self.se_diff
            n_correct += int((pred_pos[decisive] == true_pos[decisive]).sum().item())
            n_decisive += int(decisive.sum().item())

            clamp = (pampa_i.abs() >= 1.0) ^ (pampa_j.abs() >= 1.0)
            clamp_correct += int((pred_pos[clamp] == true_pos[clamp]).sum().item())
            clamp_n += int(clamp.sum().item())

        return {
            f"{regime_name}/n": n,
            f"{regime_name}/BCE": bce_sum / max(n, 1),
            f"{regime_name}/dir_acc": (n_correct / n_decisive) if n_decisive else float("nan"),
            f"{regime_name}/clamp_n": clamp_n,
            f"{regime_name}/clamp_acc": (clamp_correct / clamp_n) if clamp_n else float("nan"),
        }

    def assert_sources_valid(self, data_cfg: dict) -> None:
        """CLIP graphs only, plus the out-range filter the loss depends on."""
        bad = [
            f"  {n}: {s['graph_pkl']}" for n, s in data_cfg["sources"].items()
            if _NOCLIP_MARKER in s["graph_pkl"] or _CLIP_MARKER not in s["graph_pkl"]
        ]
        if bad:
            raise ValueError(
                "loss.kind == significance_bce requires CLIP pair graphs "
                f"(*{_CLIP_MARKER}, NOT *{_NOCLIP_MARKER}); the censored edges the "
                "loss uses are absent from noclip graphs. Offending data.sources:\n"
                + "\n".join(bad)
            )
        if data_cfg.get("clamp_min_absdiff") is None:
            raise ValueError(
                "loss.kind == significance_bce requires a non-null "
                "data.clamp_min_absdiff (e.g. 0.21) to keep censored edges."
            )
