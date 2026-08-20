"""Backward-compatibility shim re-exporting from src.objectives."""

from src.objectives import (
    PairCensoredMseObjective as CensoredMseObjective,
    PairSignificanceBceObjective as SignificanceBceObjective,
    build_pair_objective,
    build_objective,
)

__all__ = [
    "CensoredMseObjective",
    "SignificanceBceObjective",
    "build_pair_objective",
    "build_objective",
]
