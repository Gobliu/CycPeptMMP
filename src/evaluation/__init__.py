"""Evaluation package for lead-optimization ranking and change-type stratification."""

from src.performance_metrics import (
    compute_mae,
    compute_spearman,
    compute_pr_auc,
    compute_directional_accuracy,
    compute_brier_score,
    compute_hit_at_k,
    compute_metrics_delta,
    compute_metrics_y,
    y_to_delta_y,
    delta_y_to_y,
    _TAU,
)
from src.evaluation.change_types import (
    classify_edge_change_type,
    evaluate_change_type_subgroups,
    CHANGE_TYPE_AXES,
)

TAU = _TAU

__all__ = [
    "compute_mae",
    "compute_spearman",
    "compute_pr_auc",
    "compute_directional_accuracy",
    "compute_brier_score",
    "compute_hit_at_k",
    "compute_metrics_delta",
    "compute_metrics_y",
    "y_to_delta_y",
    "delta_y_to_y",
    "classify_edge_change_type",
    "evaluate_change_type_subgroups",
    "CHANGE_TYPE_AXES",
]
