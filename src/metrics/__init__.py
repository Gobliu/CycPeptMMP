"""Analysis package for lead-optimization ranking and change-type stratification."""

from src.metrics.performance_metrics import (
    compute_censored_mae_delta,
    compute_mae,
    compute_rmse,
    compute_spearman,
    compute_pr_auc,
    compute_directional_accuracy,
    compute_brier_score,
    y_to_delta_y,
    delta_y_to_y,
    _TAU,
)
from src.metrics.anchor_reconstruction import (
    load_pair_predictions,
    reconstruct_from_anchors,
)
from src.metrics.change_types import (
    classify_edge_change_type,
    evaluate_change_type_subgroups,
    CHANGE_TYPE_AXES,
)

TAU = _TAU

__all__ = [
    "TAU",
    "compute_censored_mae_delta",
    "compute_mae",
    "compute_rmse",
    "compute_spearman",
    "compute_pr_auc",
    "compute_directional_accuracy",
    "compute_brier_score",
    "y_to_delta_y",
    "delta_y_to_y",
    "load_pair_predictions",
    "reconstruct_from_anchors",
    "classify_edge_change_type",
    "evaluate_change_type_subgroups",
    "CHANGE_TYPE_AXES",
]
