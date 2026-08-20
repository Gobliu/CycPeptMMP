"""Objectives registry and factory for Single and Pair training."""

from __future__ import annotations

from typing import Dict, Type
from src.objectives.base import BaseObjective
from src.objectives.censored_mse import (
    SingleCensoredMseObjective,
    PairCensoredMseObjective,
    censored_mse,
    censored_mae,
    censored_residual,
    delta_bound_direction,
)
from src.objectives.significance_bce import (
    PairSignificanceBceObjective,
    pair_significance_loss,
    soft_significance_label,
)

_SINGLE_OBJECTIVES: Dict[str, Type[BaseObjective]] = {
    "censored_mse": SingleCensoredMseObjective,
}

_PAIR_OBJECTIVES: Dict[str, Type[BaseObjective]] = {
    "censored_mse": PairCensoredMseObjective,
    "significance_bce": PairSignificanceBceObjective,
}


def build_objective(cfg: dict, mode: str = "pair") -> BaseObjective:
    """Instantiate the objective for the specified mode ('single' or 'pair')."""
    if "loss" not in cfg or "kind" not in cfg["loss"]:
        raise KeyError("Config must contain 'loss.kind'")

    kind = cfg["loss"]["kind"]
    registry = _SINGLE_OBJECTIVES if mode == "single" else _PAIR_OBJECTIVES

    if kind not in registry:
        raise ValueError(
            f"Mode {mode!r} does not support loss.kind {kind!r}. "
            f"Supported kinds: {sorted(registry.keys())}"
        )

    return registry[kind](cfg["loss"])


# Backward-compatible factory for existing pair code
def build_pair_objective(cfg: dict) -> BaseObjective:
    return build_objective(cfg, mode="pair")


__all__ = [
    "BaseObjective",
    "SingleCensoredMseObjective",
    "PairCensoredMseObjective",
    "PairSignificanceBceObjective",
    "build_objective",
    "build_pair_objective",
    "censored_mse",
    "censored_mae",
    "censored_residual",
    "delta_bound_direction",
    "pair_significance_loss",
    "soft_significance_label",
]
