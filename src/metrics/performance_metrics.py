"""Performance metrics for Single and Pair analysis.

Two parallel metric suites — same three metrics in each:

  MAE         — mean |pred - true|
  Spearman    — rank correlation between pred and true
  PR-AUC      — average precision for the binary "above-cutoff" task

The two suites differ only in what the inputs mean and whether the
PR-AUC re-orients its score:

  compute_metrics_delta(delta_pred, delta_true, regime, tau=0.21)
    Pair-level Delta_y. PR-AUC re-orients (flip rows where true < 0)
    so that directional pairs end up on the +-side; signed score after
    re-orientation. cutoff = tau (default 0.21 = 90% noise-floor threshold
    on SCALED pampa_diff; = 0.43 raw PAMPA).

  compute_metrics_y(y_pred, y_true, group, cutoff=0.0)
    Per-peptide y. PR-AUC does NOT re-orient — y is on an absolute
    scale, sign is meaningful. cutoff = 0.0 (PAMPA_norm midpoint
    between low- and high-permeability).

Both bundle functions call ``compute_pr_auc`` under the hood, which
takes an explicit ``reorient`` flag.

See manuscript Methods ("Decision Metrics and Uncertainty Quantification")
for the protocol rationale.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from src.loss.censored import censored_residual, delta_bound_direction


# Decisive |Δ| threshold on SCALED pampa_diff (difference of PAMPA_norm values).
# 90% coverage of the pair-difference noise floor: SE_diff = 0.13 (scaled),
# tau = 1.645 * 0.13 ≈ 0.21. NB: the 0.43 previously used here is the RAW-PAMPA
# threshold (0.43 raw = 0.21 scaled); applying 0.43 to scaled Δ was ~2x too
# strict (see manuscript Methods: Training Loss Functions / pair noise floor).
_TAU = 0.21


def _checked(pred: np.ndarray, true: np.ndarray, where: str) -> tuple[np.ndarray, np.ndarray]:
    """Both inputs as float64 arrays, refusing a shape mismatch or a NaN.

    A NaN reaching a metric does not announce itself: it is averaged into an MAE,
    or it turns a PR-AUC into a blank cell that reads like "no positives here".
    Either way a slice of the benchmark quietly stops being scored. Callers drop
    unscorable rows themselves and report how many, which is what
    ``main_perf.py`` does for a missing pair prediction.

    An empty slice is not an error and is left to each metric to report as NaN.
    """
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    if pred.shape != true.shape:
        raise ValueError(
            f"{where}: pred shape {pred.shape} != true shape {true.shape}"
        )
    n_nan = int(np.isnan(pred).sum() + np.isnan(true).sum())
    if n_nan:
        raise ValueError(
            f"{where}: {n_nan} NaN value(s) among {2 * pred.size} inputs. Drop the "
            "unscorable rows upstream and record how many, rather than letting a "
            "NaN blank or bias the reported number."
        )
    return pred, true


def compute_mae(pred: np.ndarray, true: np.ndarray) -> float:
    """Mean absolute error. Agnostic to y vs Delta_y."""
    pred, true = _checked(pred, true, "compute_mae")
    if len(pred) == 0:
        return float("nan")
    return float(np.mean(np.abs(pred - true)))


def compute_rmse(pred: np.ndarray, true: np.ndarray) -> float:
    """Root mean squared error. Agnostic to y vs Delta_y."""
    pred, true = _checked(pred, true, "compute_rmse")
    if len(pred) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def compute_censored_mae_delta(
    delta_pred: np.ndarray,
    delta_true: np.ndarray,
    pampa_i: np.ndarray,
    pampa_j: np.ndarray,
) -> float:
    """MAE that scores a clipped edge against its bound instead of a value.

    The observed gap of an edge with a clipped endpoint is one-sided: the true
    gap lies beyond it, in a direction fixed by which endpoint is clipped and
    at which end (``delta_bound_direction``). A prediction on that side counts
    as zero error and one on the wrong side counts in full; an edge with no
    clipped endpoint reduces to plain MAE. Hard censoring, alpha = 0: the leak
    weight ``loss.alpha`` is a training-time fitting choice and does not belong
    in a reported number. Raises on an edge clipped at the same end on both
    sides, which has no direction and should have been filtered upstream.
    NaN on empty input, like ``compute_mae``.
    """
    delta_pred, delta_true = _checked(delta_pred, delta_true, "compute_censored_mae_delta")
    if len(delta_pred) == 0:
        return float("nan")
    is_upper, is_lower = delta_bound_direction(
        torch.as_tensor(np.asarray(pampa_i, dtype=np.float64)),
        torch.as_tensor(np.asarray(pampa_j, dtype=np.float64)),
    )
    resid = censored_residual(
        torch.as_tensor(delta_pred), torch.as_tensor(delta_true), is_upper, is_lower, alpha=0.0,
    )
    return float(resid.abs().mean())


def compute_spearman(pred: np.ndarray, true: np.ndarray) -> float:
    """Spearman rank correlation. Returns NaN if either input is constant."""
    pred, true = _checked(pred, true, "compute_spearman")
    if len(pred) < 2:
        return float("nan")
    rho, _ = spearmanr(pred, true)
    return float(rho) if not np.isnan(rho) else float("nan")


def compute_directional_accuracy(
    pred: np.ndarray,
    true: np.ndarray,
    cutoff: float = _TAU,
) -> tuple[float, int]:
    """Directional accuracy on decisive edges where |true| > cutoff.

    Returns (accuracy, n_decisive).
    """
    pred, true = _checked(pred, true, "compute_directional_accuracy")
    decisive = np.abs(true) > cutoff
    n_decisive = int(decisive.sum())
    if n_decisive == 0:
        return float("nan"), 0
    correct = (pred[decisive] > 0) == (true[decisive] > 0)
    return float(correct.mean()), n_decisive


def compute_brier_score(
    prob_pred: np.ndarray,
    prob_true: np.ndarray,
) -> float:
    """Mean squared probability error (Brier score)."""
    prob_pred, prob_true = _checked(prob_pred, prob_true, "compute_brier_score")
    if len(prob_pred) == 0:
        return float("nan")
    return float(np.mean((prob_pred - prob_true) ** 2))


def compute_pr_auc(
    pred: np.ndarray,
    true: np.ndarray,
    *,
    cutoff: float,
    reorient: bool,
) -> tuple[float, int]:
    """PR-AUC for the binary "above-cutoff" task.

    Two modes:

      reorient=True  -- pair-Delta protocol:
        Flip every row with true < 0 (negate both pred and true). After
        the flip, the directional class sits on the +-side. Label =
        (true_corrected > cutoff); score = pred_corrected. Use cutoff
        = tau (e.g., 0.43) for directional-pair detection.

      reorient=False -- per-peptide y protocol:
        No flip. Label = (true > cutoff); score = pred. Use cutoff = 0
        on PAMPA_norm for high-permeability detection.

    Returns (ap, n_pos). Random-ranking baseline AP = n_pos / total.
    Returns (NaN, 0) if the slice is empty or holds no positives -- the two cases
    where average precision is undefined rather than unavailable. A NaN input
    raises instead, because blanking the cell is indistinguishable from "no
    positives" once it reaches the CSV.
    """
    pred, true = _checked(pred, true, "compute_pr_auc")
    if len(pred) == 0:
        return float("nan"), 0
    if reorient:
        flip = true < 0
        pred = np.where(flip, -pred, pred)
        true = np.where(flip, -true, true)
    y_true = (true > cutoff).astype(int)
    if y_true.sum() == 0:
        return float("nan"), 0
    ap = float(average_precision_score(y_true, pred))
    return ap, int(y_true.sum())


def compute_metrics_delta(
    delta_pred: np.ndarray,
    delta_true: np.ndarray,
    regime: str,
    tau: float = _TAU,
) -> dict:
    """Bundle MAE + Spearman + PR-AUC + counts for one regime (pair-Delta).

    Returns a flat dict keyed under ``{regime}/<metric>``. Empty regime
    returns only ``{regime}/n = 0``.
    """
    delta_pred = np.asarray(delta_pred, dtype=np.float64)
    delta_true = np.asarray(delta_true, dtype=np.float64)
    n = len(delta_pred)
    if n == 0:
        return {f"{regime}/n": 0}
    ap, n_pos = compute_pr_auc(
        delta_pred, delta_true, cutoff=tau, reorient=True,
    )
    return {
        f"{regime}/n":         n,
        f"{regime}/MAE":       compute_mae(delta_pred, delta_true),
        f"{regime}/spearman":  compute_spearman(delta_pred, delta_true),
        f"{regime}/pr_auc":    ap,
        f"{regime}/n_pos":     n_pos,
    }


def compute_metrics_y(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    group: str,
    cutoff: float = 0.0,
) -> dict:
    """Bundle MAE + Spearman + PR-AUC + counts for one group (per-peptide y).

    ``group`` is a free-form label string (e.g., "train", "val", "test",
    "kelly", "all", ...) prefixed onto the output keys. Empty group
    returns only ``{group}/n = 0``.
    """
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    n = len(y_pred)
    if n == 0:
        return {f"{group}/n": 0}
    ap, n_pos = compute_pr_auc(
        y_pred, y_true, cutoff=cutoff, reorient=False,
    )
    return {
        f"{group}/n":         n,
        f"{group}/MAE":       compute_mae(y_pred, y_true),
        f"{group}/spearman":  compute_spearman(y_pred, y_true),
        f"{group}/pr_auc":    ap,
        f"{group}/n_pos":     n_pos,
    }


# ---------------------------------------------------------------------------
# Per-peptide reconstruction: pair Delta_y predictions -> per-peptide y
# ---------------------------------------------------------------------------
def y_to_delta_y(
    y_pred:     dict[int, float],
    edges:      pd.DataFrame,
    regime:     str,
    pampa_true: dict[int, float],
    train_pids: set[int],
) -> np.ndarray:
    """Single -> pair Delta_y, dispatched by regime.

    R2 regimes (``R2_val`` / ``R2_test``)
        Exactly one endpoint is in ``train_pids`` ("anchor"); use its
        ``pampa_true`` and the model's prediction on the other side:
          - if i in train_pids:   Delta_pred = pampa_true(i) - y_pred(j)
          - elif j in train_pids: Delta_pred = y_pred(i) - pampa_true(j)
        Raises ``ValueError`` for any edge with neither endpoint in
        ``train_pids`` (a sanity check that the caller really passed
        R2 edges).

    R3 regimes (``R3_val`` / ``R3_test``)
        Neither endpoint is in train. Pure prediction subtraction:
          Delta_pred = y_pred(i) - y_pred(j).
        ``pampa_true`` and ``train_pids`` are ignored.

    Other regimes raise ``ValueError`` — R1 edges have no test-time
    interpretation here.
    """
    if regime.startswith("R3"):
        return np.array(
            [y_pred[int(i)] - y_pred[int(j)]
             for i, j in zip(edges["id_i"], edges["id_j"])],
            dtype=np.float64,
        )
    if regime.startswith("R2"):
        out = np.empty(len(edges), dtype=np.float64)
        for k, (i, j) in enumerate(zip(edges["id_i"], edges["id_j"])):
            i, j = int(i), int(j)
            if i in train_pids:
                out[k] = pampa_true[i] - y_pred[j]
            elif j in train_pids:
                out[k] = y_pred[i] - pampa_true[j]
            else:
                raise ValueError(
                    f"y_to_delta_y(regime={regime!r}): edge ({i}, {j}) "
                    f"has neither endpoint in train_pids — not a valid "
                    f"R2 edge"
                )
        return out
    raise ValueError(
        f"y_to_delta_y: regime must start with 'R2' or 'R3'; got {regime!r}"
    )


def delta_y_to_y(
    predictions: pd.DataFrame,
    pampa_true: dict[int, float],
    train_pids: set[int],
    query_pids: set[int],
) -> pd.DataFrame:
    """Pair -> Single: reconstruct per-peptide y for each query peptide via its
    pair neighbors in train.

    Protocol: for each query q (a val or test peptide) and each pair-graph
    neighbor t (a train peptide) that q has an edge with, one estimate of
    y_pred(q) is::

        y_pred(q | t) = y_true(t) + signed_delta(q from t)

    where the sign is set by the canonical edge orientation: if the row is
    stored as ``(i, j, Delta)`` with q = i and t = j, the estimate uses
    ``+Delta``; if q = j and t = i, it uses ``-Delta``. Final ``y_pred(q)``
    is the mean over all valid neighbors.

    Edges where neither side or both sides fall outside the (train, query)
    role pair are silently skipped, so it is safe to pass an unfiltered
    predictions DataFrame; the caller is responsible for choosing which
    regimes are in scope (e.g., R2_val for val reconstruction, R2_test for
    test reconstruction).

    Args:
        predictions: DataFrame with columns ``id_i``, ``id_j``,
            ``delta_y_pred``. Other columns (regime, delta_y_true, type)
            are ignored.
        pampa_true:  per-peptide ground-truth y, indexed by peptide id.
            Must cover every train peptide that appears as a neighbor.
        train_pids:  peptides whose ``y_true`` is used as the anchor.
        query_pids:  peptides to reconstruct.

    Returns:
        DataFrame with one row per pid in ``query_pids`` (in sorted order),
        columns:
          * ``pid``          — peptide id.
          * ``y_pred``       — mean reconstruction, NaN if no train neighbor.
          * ``y_pred_std``   — sample standard deviation (ddof=1) of the
            per-neighbor estimates. NaN with fewer than two neighbors, where a
            spread is not defined. The ``sigma_q`` of the Methods is this
            divided by the square root of ``n_neighbors``, taken in
            ``reconstruct_from_anchors``.
          * ``n_neighbors``  — count of train neighbors used (0 if missing).
    """
    estimates: dict[int, list[float]] = defaultdict(list)
    for i, j, delta in zip(
        predictions["id_i"].astype(int),
        predictions["id_j"].astype(int),
        predictions["delta_y_pred"].astype(float),
    ):
        if np.isnan(delta):
            continue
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
            "y_pred_std":  float(np.std(vals, ddof=1)) if len(vals) >= 2 else float("nan"),
            "n_neighbors": len(vals),
        })
    return pd.DataFrame(rows)
