"""Compare Pair and Single mode on a leave-one-source-out run.

With one library held out, no pair joins a held-out peptide to a training
peptide, so every prediction for that library lands in ``R3_test``. Two
comparisons follow from that pool:

  difference level   Pair's predicted Delta_y against Single's two per-peptide
                     predictions subtracted, over the held-out library's pairs.

  per-peptide level  ``k`` measured peptides of the held-out library are
                     revealed as anchors; every remaining peptide is
                     reconstructed as anchor value + predicted difference,
                     averaged over its revealed anchors. Single mode is scored
                     on the same peptides, raw and with an offset correction
                     (the median residual over the same revealed anchors), so
                     both modes see the same measurements.

Ground truth is ``PAMPA_norm``; every reported number is in log P_app units
(a PAMPA_norm difference times two).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CLAMP_TOL = 1e-5


def compare_loso(library: str, source_label: str, anchor_budgets: tuple, n_draws: int, seed: int) -> None:
    """Print both comparisons for one held-out library."""
    split_csv = _REPO_ROOT / "data" / f"CycPeptMPDB-4D_7sources_loso_{library}.csv"
    peptides = pd.read_csv(split_csv)
    held_out = peptides[peptides["Source"] == source_label]
    if held_out.empty:
        raise ValueError(f"{source_label!r} has no rows in {split_csv.name}")
    y_true = dict(zip(held_out["CycPeptMPDB_ID"], held_out["PAMPA_norm"]))

    single = pd.read_csv(
        _REPO_ROOT / "experiments" / f"loso_{library}_single_chemprop" / "split0" / "run_0" / "per_peptide_predictions.csv"
    )
    y_single = dict(zip(single["CycPeptMPDB_ID"], single["pred"]))
    edges = pd.read_pickle(
        _REPO_ROOT / "experiments" / f"loso_{library}_pair_chemprop" / "split0" / "run_0" / "per_pair_predictions.pkl"
    )
    edges = edges[edges["regime"] == "R3_test"].copy()
    edges["y_i"] = edges["id_i"].map(y_true)
    edges["y_j"] = edges["id_j"].map(y_true)

    print(f"\n=== held out {source_label}: {len(held_out)} peptides, {len(edges)} pairs")
    report_difference_level(edges, y_single)
    report_anchored_level(edges, y_true, y_single, anchor_budgets, n_draws, seed)


def report_difference_level(edges: pd.DataFrame, y_single: dict) -> None:
    """Pair's predicted difference against Single's subtraction, in-range pairs."""
    in_range = (edges["y_i"].abs() < 1 - CLAMP_TOL) & (edges["y_j"].abs() < 1 - CLAMP_TOL)
    pairs = edges[in_range]
    truth = pairs["y_i"] - pairs["y_j"]
    subtraction = pairs["id_i"].map(y_single) - pairs["id_j"].map(y_single)

    print(f"  difference level, {len(pairs)} in-range pairs")
    for name, pred in (("pair", pairs["delta_y_pred"]), ("single, subtraction", subtraction)):
        print(f"    {name:20s} MAE {2 * (pred - truth).abs().mean():.3f}  "
              f"Spearman {spearmanr(pred, truth).statistic:+.3f}  "
              f"direction {((pred > 0) == (truth > 0)).mean():.3f}")


def report_anchored_level(edges: pd.DataFrame, y_true: dict, y_single: dict,
                          anchor_budgets: tuple, n_draws: int, seed: int) -> None:
    """Reconstruct per-peptide values from k revealed anchors, over repeated draws."""
    measured = [pid for pid, y in y_true.items() if abs(y) < 1 - CLAMP_TOL]
    rng = np.random.default_rng(seed)
    rows = []
    for k in anchor_budgets:
        if k >= len(measured):
            raise ValueError(f"anchor budget {k} needs fewer than {len(measured)} measured peptides")
        for _ in range(n_draws):
            anchors = set(rng.choice(measured, size=k, replace=False))
            rows.extend(score_one_draw(edges, y_true, y_single, anchors, k))
    summary = pd.DataFrame(rows).groupby(["k", "method"]).agg(["mean", "std"]).round(3)
    print(f"  per-peptide level, {n_draws} anchor draws")
    print(summary[[("coverage", "mean"), ("mae", "mean"), ("mae", "std"),
                   ("rho", "mean"), ("rho", "std"), ("floor", "mean")]].to_string())


def score_one_draw(edges: pd.DataFrame, y_true: dict, y_single: dict, anchors: set, k: int) -> list:
    """Score pair-anchored, single-raw and single-offset predictions for one anchor set."""
    from_j = edges[edges["id_j"].isin(anchors) & ~edges["id_i"].isin(anchors)]
    from_i = edges[edges["id_i"].isin(anchors) & ~edges["id_j"].isin(anchors)]
    estimates = pd.concat([
        pd.DataFrame({"query": from_j["id_i"], "value": from_j["y_j"] + from_j["delta_y_pred"]}),
        pd.DataFrame({"query": from_i["id_j"], "value": from_i["y_i"] - from_i["delta_y_pred"]}),
    ]).groupby("query")["value"].mean()

    offset = np.median([y_true[a] - y_single[a] for a in anchors])
    targets = pd.Series({pid: y for pid, y in y_true.items() if pid not in anchors})
    covered = estimates.index.intersection(targets.index)
    truth = targets.loc[covered]
    in_range = truth.abs() < 1 - CLAMP_TOL

    scored = []
    for name, pred in (("pair, anchored", estimates.loc[covered]),
                       ("single, raw", pd.Series({p: y_single[p] for p in covered})),
                       ("single + offset", pd.Series({p: y_single[p] + offset for p in covered}))):
        scored.append(dict(
            k=k, method=name, coverage=len(covered) / len(targets),
            mae=2 * (pred[in_range] - truth[in_range]).abs().mean(),
            rho=spearmanr(pred[in_range], truth[in_range]).statistic,
            floor=2 * np.maximum(0, pred[~in_range] + 1).mean(),
        ))
    return scored


if __name__ == "__main__":
    LIBRARY = "faris"
    SOURCE_LABEL = "2024_Faris"
    ANCHOR_BUDGETS = (5, 10, 25)
    N_DRAWS = 30
    SEED = 0

    compare_loso(LIBRARY, SOURCE_LABEL, ANCHOR_BUDGETS, N_DRAWS, SEED)
