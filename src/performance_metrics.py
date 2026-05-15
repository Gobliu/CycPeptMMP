"""Pair-prediction metrics for SP and MMP performance analysis.

Three metrics per regime, computed on (delta_y_pred, delta_y_true)
for all edges in that regime:

  MAE         — mean |delta_y_pred - delta_y_true|.
  Spearman    — rank correlation between delta_y_pred and delta_y_true.
  PR-AUC(POS) — average precision for the binary "is this edge
                directional?" task. Protocol:
                  * Re-orient: flip every row with delta_true < 0
                    (negate both delta_true and delta_pred). The
                    model's anti-symmetry under (i, j) <-> (j, i)
                    swap makes the negated saved delta_pred equal
                    the prediction in the flipped orientation.
                  * Label  = (delta_true_corrected > tau). Originally
                    POS and originally NEG both become label=1; HARD
                    is label=0. Default tau = 0.43.
                  * Score  = delta_pred_corrected (signed). Sign
                    errors land below zero and rank at the bottom of
                    the AP sweep, so they are penalised vs simply
                    using |delta_pred| as the score.

Used by scripts/main_perf_{mmp,sp}.py to turn per-edge predictions
into per-split metric tables.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score


_TAU = 0.43


def compute_mae(delta_pred: np.ndarray, delta_true: np.ndarray) -> float:
    """Mean absolute error between signed pred and signed truth."""
    return float(np.mean(np.abs(delta_pred - delta_true)))


def compute_spearman(delta_pred: np.ndarray, delta_true: np.ndarray) -> float:
    """Spearman rank correlation. Returns NaN if either input is constant."""
    if len(delta_pred) < 2:
        return float("nan")
    rho, _ = spearmanr(delta_pred, delta_true)
    return float(rho) if not np.isnan(rho) else float("nan")


def compute_pr_auc(
    delta_pred: np.ndarray,
    delta_true: np.ndarray,
    tau: float = _TAU,
) -> tuple[float, int]:
    """PR-AUC(POS) on the binary 'is this edge directional?' task.

    Returns (ap, n_pos). The random-ranking baseline AP = n_pos / total.
    Returns (NaN, 0) if no directional pairs are present.
    """
    delta_pred = np.asarray(delta_pred, dtype=np.float64)
    delta_true = np.asarray(delta_true, dtype=np.float64)
    flip = delta_true < 0
    delta_pred = np.where(flip, -delta_pred, delta_pred)
    delta_true = np.where(flip, -delta_true, delta_true)
    y_true = (delta_true > tau).astype(int)
    if y_true.sum() == 0:
        return float("nan"), 0
    ap = float(average_precision_score(y_true, delta_pred))
    return ap, int(y_true.sum())


def compute_metrics(
    delta_pred: np.ndarray,
    delta_true: np.ndarray,
    regime: str,
    tau: float = _TAU,
) -> dict:
    """Bundle MAE + Spearman + PR-AUC + counts for one regime.

    Returns a flat dict keyed under ``{regime}/<metric>``. Empty regime
    returns only ``{regime}/n = 0``.
    """
    delta_pred = np.asarray(delta_pred, dtype=np.float64)
    delta_true = np.asarray(delta_true, dtype=np.float64)
    n = len(delta_pred)
    if n == 0:
        return {f"{regime}/n": 0}
    ap, n_pos = compute_pr_auc(delta_pred, delta_true, tau=tau)
    return {
        f"{regime}/n":         n,
        f"{regime}/MAE":       compute_mae(delta_pred, delta_true),
        f"{regime}/spearman":  compute_spearman(delta_pred, delta_true),
        f"{regime}/pr_auc":    ap,
        f"{regime}/n_pos":     n_pos,
    }


# ---------------------------------------------------------------------------
# Per-peptide reconstruction: pair Δy predictions -> per-peptide y predictions
# ---------------------------------------------------------------------------
def y_to_delta_y(
    y_pred: dict[int, float],
    edges: pd.DataFrame,
) -> np.ndarray:
    """SP -> pair: turn per-peptide y predictions into per-pair Δy predictions.

    Δy_pred(i, j) = y_pred(i) - y_pred(j), one row per edge in ``edges``
    (which has ``id_i`` and ``id_j`` columns).
    """
    return np.array(
        [y_pred[int(i)] - y_pred[int(j)]
         for i, j in zip(edges["id_i"], edges["id_j"])],
        dtype=np.float64,
    )


def delta_y_to_y(
    predictions: pd.DataFrame,
    pampa_true: dict[int, float],
    train_pids: set[int],
    query_pids: set[int],
) -> pd.DataFrame:
    """Pair -> SP: reconstruct per-peptide y for each query peptide via its
    matched-molecular-pair neighbors in train.

    Protocol: for each query q (a val or test peptide) and each pair-graph
    neighbor t (a train peptide) that q has an edge with, one estimate of
    y_pred(q) is::

        y_pred(q | t) = y_true(t) + signed_delta(q from t)

    where the sign is set by the canonical edge orientation: if the row is
    stored as ``(i, j, Δ)`` with q = i and t = j, the estimate uses ``+Δ``;
    if q = j and t = i, it uses ``-Δ``. Final ``y_pred(q)`` is the mean
    over all valid neighbors.

    Edges where neither side or both sides fall outside the (train, query)
    role pair are silently skipped, so it is safe to pass an unfiltered
    predictions DataFrame; the caller is responsible for choosing which
    regimes are in scope (e.g., R2_val for val reconstruction, R2_test for
    test reconstruction).

    Args:
        predictions: DataFrame with columns ``id_i``, ``id_j``,
            ``delta_y_pred``. Other columns (regime, delta_y_true, zone,
            type) are ignored.
        pampa_true:  per-peptide ground-truth y, indexed by peptide id.
            Must cover every train peptide that appears as a neighbor.
        train_pids:  peptides whose ``y_true`` is used as the anchor.
        query_pids:  peptides to reconstruct.

    Returns:
        DataFrame with one row per pid in ``query_pids`` (in sorted order),
        columns:
          * ``pid``          — peptide id.
          * ``y_pred``       — mean reconstruction, NaN if no train neighbor.
          * ``n_neighbors``  — count of train neighbors used (0 if missing).
    """
    estimates: dict[int, list[float]] = defaultdict(list)
    for i, j, delta in zip(
        predictions["id_i"].astype(int),
        predictions["id_j"].astype(int),
        predictions["delta_y_pred"].astype(float),
    ):
        if i in query_pids and j in train_pids:
            estimates[i].append(pampa_true[j] + delta)
        elif j in query_pids and i in train_pids:
            estimates[j].append(pampa_true[i] - delta)

    rows = []
    for pid in sorted(query_pids):
        vals = estimates.get(pid, [])
        rows.append({
            "pid":         pid,
            "y_pred":      float(np.mean(vals)) if vals else float("nan"),
            "n_neighbors": len(vals),
        })
    return pd.DataFrame(rows)
