"""Objectives registry and factory for Single and Pair training.

``censored_mse`` is the only live objective and serves both modes. The
directional-significance BCE alternative was retired to ``archive/`` -- see
that directory's README for what it did and what would justify reviving it.
"""

from __future__ import annotations

from typing import Dict, Type
from src.loss.base import BaseObjective
from src.loss.censored import (
    SingleCensoredMseObjective,
    PairCensoredMseObjective,
    censored_mse,
    censored_mae,
    censored_residual,
    delta_bound_direction,
)

_SINGLE_OBJECTIVES: Dict[str, Type[BaseObjective]] = {
    "censored_mse": SingleCensoredMseObjective,
}

_PAIR_OBJECTIVES: Dict[str, Type[BaseObjective]] = {
    "censored_mse": PairCensoredMseObjective,
}


def build_objective(cfg: dict, mode: str = "pair") -> BaseObjective:
    """Instantiate the objective for the specified mode ('single' or 'pair')."""
    if "loss" not in cfg or "kind" not in cfg["loss"]:
        raise KeyError("Config must contain 'loss.kind'")

    if mode not in ("single", "pair"):
        raise ValueError(f"mode must be 'single' or 'pair'; got {mode!r}")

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
    "build_objective",
    "build_pair_objective",
    "censored_mse",
    "censored_mae",
    "censored_residual",
    "delta_bound_direction",
]
