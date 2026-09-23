"""Change-type stratification and subgroup analysis for lead-optimization."""

from __future__ import annotations

from typing import Dict, Any, List
import numpy as np
import pandas as pd

from src.metrics.performance_metrics import (
    compute_mae,
    compute_spearman,
    compute_pr_auc,
    compute_directional_accuracy,
    _TAU,
)


# The complete axis vocabulary: per_pos_dis in scripts/preprocessing/
# pair_graph_builder.py emits these four names and nothing else.
_AXIS_TO_CHANGE_TYPE = {
    "stereo":     "stereo",     # D/L flip
    "methyl":     "methyl",     # N-methylation
    "side_chain": "sidechain",  # sidechain swap
    "main_chain": "mainchain",  # mainchain swap
}

CHANGE_TYPE_AXES = (*_AXIS_TO_CHANGE_TYPE.values(), "multi")


def classify_edge_change_type(events: Any) -> str:
    """Classify edge event list into a canonical change type category.

    ``multi`` covers every edge without one named axis: more than one changed
    position, or one position changing several axes at once.

    Raises:
        ValueError: The axis name is outside ``_AXIS_TO_CHANGE_TYPE``, meaning
            the builder's vocabulary changed and this mapping is stale. Passing
            the unknown name through as a label instead would put it outside
            ``CHANGE_TYPE_AXES`` and silently mislabel the subgroup tables.
    """
    if not isinstance(events, (list, tuple)) or len(events) == 0:
        return "multi"
    if len(events) == 1 and isinstance(events[0], dict) and "axes" in events[0]:
        axes = events[0]["axes"]
        if len(axes) == 1:
            axis = axes[0]
            if axis not in _AXIS_TO_CHANGE_TYPE:
                raise ValueError(
                    f"unknown mutation axis {axis!r}; expected one of "
                    f"{sorted(_AXIS_TO_CHANGE_TYPE)}"
                )
            return _AXIS_TO_CHANGE_TYPE[axis]
    return "multi"


def evaluate_change_type_subgroups(
    pair_df: pd.DataFrame,
    pred_col: str = "delta_y_pred",
    true_col: str = "delta_y_true",
    tau: float = _TAU,
) -> pd.DataFrame:
    """Evaluate performance metrics stratified across change-type mutation subsets.

    Args:
        pair_df: DataFrame containing pair predictions and metadata (must have 'type' or 'events',
                 'dis', pred_col, true_col).
        pred_col: Column name of the model prediction.
        true_col: Column name of the true delta value.
        tau: Confidence threshold for decisive edge directional accuracy.

    Returns:
        DataFrame with one row per (regime, subset) breakdown.
    """
    if len(pair_df) == 0:
        return pd.DataFrame()

    df = pair_df.copy()
    if "type" not in df.columns and "events" in df.columns:
        df["type"] = [classify_edge_change_type(ev) for ev in df["events"]]
    elif "type" not in df.columns:
        df["type"] = "all"

    records: List[Dict[str, Any]] = []
    regimes = df["regime"].unique() if "regime" in df.columns else ["all"]

    for regime in regimes:
        sub_df = df[df["regime"] == regime] if "regime" in df.columns else df

        # 1. Overall regime
        records.append(_compute_subgroup_row(sub_df, regime, "all", pred_col, true_col, tau))

        # 2. Distance subsets (dist=1, dist=2, dist=3)
        if "dis" in sub_df.columns:
            for dist_val in sorted(sub_df["dis"].unique()):
                d_df = sub_df[sub_df["dis"] == dist_val]
                records.append(_compute_subgroup_row(d_df, regime, f"dist={dist_val}", pred_col, true_col, tau))

        # 3. Change-type subsets for dist=1
        if "type" in sub_df.columns:
            d1_df = sub_df[sub_df["dis"] == 1] if "dis" in sub_df.columns else sub_df
            for c_type in d1_df["type"].unique():
                ct_df = d1_df[d1_df["type"] == c_type]
                records.append(_compute_subgroup_row(ct_df, regime, f"dist=1,{c_type}", pred_col, true_col, tau))

    return pd.DataFrame([r for r in records if r["n"] > 0])


def _compute_subgroup_row(
    df: pd.DataFrame,
    regime: str,
    subset: str,
    pred_col: str,
    true_col: str,
    tau: float,
) -> Dict[str, Any]:
    """Compute summary metrics for a single slice of edges."""
    n = len(df)
    if n == 0:
        return {"regime": regime, "subset": subset, "n": 0}

    pred = df[pred_col].to_numpy(dtype=np.float64)
    true = df[true_col].to_numpy(dtype=np.float64)

    dir_acc, n_decisive = compute_directional_accuracy(pred, true, cutoff=tau)
    ap, n_pos = compute_pr_auc(pred, true, cutoff=tau, reorient=True)
    mae = compute_mae(pred, true)
    spearman = compute_spearman(pred, true)

    return {
        "regime": regime,
        "subset": subset,
        "n": n,
        "n_pos": n_pos,
        "n_decisive": n_decisive,
        "mae": mae,
        "spearman": spearman,
        "dir_acc": dir_acc,
        "pr_auc": ap,
    }
