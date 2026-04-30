"""Ranking-quality diagnostic on held-out regression predictions.

Answers the deployment question: if we rank all test peptides by predicted
PAMPA and synthesize the top K, how many are actually in the true top K?

Inputs
------
CSV with columns CycPeptMPDB_ID, target, pred, split. `target` and `pred`
are assumed to be in the MolLoader-scaled range [-1, 1] (see
src/mol_loader.py::MolLoader._transform_label). Ranks are scale-invariant;
values are inverse-transformed only for the inversions CSV (readability).

Outputs
-------
figures/<tag>_precision_at_k.png                                              Precision@K with random baseline.
figures/<tag>_rank_scatter.png                                                True vs predicted rank.
docs/experiments/regression-diagnostics-<tag>/<tag>_ranking_summary.json      Numerical summary.
docs/experiments/regression-diagnostics-<tag>/<tag>_ranking_inversions.csv    Peptides where ranking fails most despite small residual.

Example
-------
    python scripts/regression_diagnostics/ranking_metrics.py \
        --predictions experiments/dmpnn/dmpnn_baseline_splits_predictions.csv \
        --tag dmpnn-baseline
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


REPO_ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = REPO_ROOT / "figures"
DOCS_ROOT = REPO_ROOT / "docs" / "experiments"

WONG_BLUE = "#0072B2"
WONG_VERMILLION = "#D55E00"
WONG_GREY = "#999999"

LABEL_MIN = -8.0
LABEL_MAX = -4.0

K_TABLE = [5, 10, 20, 50, 100, 200, 500]
TOP_PCT_TABLE = [5, 10, 20]
N_INVERSIONS_REPORTED = 20


def inverse_transform(scaled: np.ndarray) -> np.ndarray:
    mid = (LABEL_MAX + LABEL_MIN) / 2.0
    half = (LABEL_MAX - LABEL_MIN) / 2.0
    return scaled * half + mid


def aggregate_per_peptide(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse (peptide × fold) rows to one row per peptide.

    The 10 random splits overlap: some peptides end up in the test fold of
    multiple splits, producing one prediction per fold per peptide. For the
    deployment question (pick K distinct peptides to synthesize) we need one
    ensemble prediction per peptide — the fold-averaged pred.

    Fails fast if `target` differs across rows of the same CycPeptMPDB_ID.
    """
    target_nunique = df.groupby("CycPeptMPDB_ID")["target"].nunique()
    if target_nunique.max() > 1:
        bad = target_nunique[target_nunique > 1]
        raise ValueError(
            f"target differs across folds for {len(bad)} peptide(s): "
            f"{bad.index.tolist()[:5]}..."
        )
    return df.groupby("CycPeptMPDB_ID", as_index=False).agg(
        target=("target", "first"),
        pred=("pred", "mean"),
        n_folds=("CycPeptMPDB_ID", "size"),
    )


def precision_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    """Fraction of top-K predicted (most permeable) also in top-K true."""
    top_true = np.argsort(y_true)[::-1][:k]
    top_pred = np.argsort(y_pred)[::-1][:k]
    return len(set(top_true) & set(top_pred)) / k


def enrichment_factor(y_true: np.ndarray, y_pred: np.ndarray, pct: float) -> float:
    n = len(y_true)
    k = int(round(pct / 100.0 * n))
    if k < 1:
        raise ValueError(f"pct={pct}% yields K<1 for n={n}")
    return precision_at_k(y_true, y_pred, k) / (k / n)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    n = len(y_true)
    spearman_rho, _ = stats.spearmanr(y_true, y_pred)
    kendall_tau, _ = stats.kendalltau(y_true, y_pred)
    return {
        "n": int(n),
        "spearman_rho": float(spearman_rho),
        "kendall_tau": float(kendall_tau),
        "precision_at_k": {
            str(k): float(precision_at_k(y_true, y_pred, k))
            for k in K_TABLE if k < n
        },
        "random_baseline_at_k": {
            str(k): float(k / n) for k in K_TABLE if k < n
        },
        "enrichment_factor_at_pct": {
            str(pct): float(enrichment_factor(y_true, y_pred, pct))
            for pct in TOP_PCT_TABLE
        },
    }


def find_inversions(y_true: np.ndarray, y_pred: np.ndarray,
                    ids: list, n_report: int) -> pd.DataFrame:
    """Peptides where ranking fails most despite small magnitude error.

    Filter to below-median residual, then rank by |rank_true − rank_pred|.
    These are the cases that MAE misses but ranking catches.
    """
    rank_true = stats.rankdata(-y_true, method="average")
    rank_pred = stats.rankdata(-y_pred, method="average")
    residual_abs = np.abs(y_true - y_pred)
    rank_err = np.abs(rank_true - rank_pred)

    low_residual_mask = residual_abs < np.median(residual_abs)
    candidates = np.where(low_residual_mask)[0]
    ordered = candidates[np.argsort(rank_err[candidates])[::-1][:n_report]]

    return pd.DataFrame({
        "CycPeptMPDB_ID": [ids[i] for i in ordered],
        "y_true_pampa": y_true[ordered],
        "y_pred_pampa": y_pred[ordered],
        "residual": y_true[ordered] - y_pred[ordered],
        "rank_true": rank_true[ordered].astype(int),
        "rank_pred": rank_pred[ordered].astype(int),
        "rank_error": rank_err[ordered].astype(int),
    })


def plot_precision_at_k(y_true: np.ndarray, y_pred: np.ndarray,
                        outpath: Path, tag: str) -> None:
    n = len(y_true)
    ks = np.unique(np.clip(
        np.round(np.geomspace(2, n // 2, 30)).astype(int), 1, n - 1
    ))
    p_k = np.array([precision_at_k(y_true, y_pred, int(k)) for k in ks])
    random_baseline = ks / n

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(ks, p_k, marker="o", ms=5, color=WONG_BLUE, lw=2, label="model")
    ax.plot(ks, random_baseline, color=WONG_GREY, lw=2, ls="--",
            label="random  (= K/N)")
    ax.set_xscale("log")
    ax.set_xlabel("K  (top peptides selected)", fontsize=16)
    ax.set_ylabel("Precision@K", fontsize=16)
    ax.set_title(
        f"{tag}: how often are top-K predicted actually top-K true?",
        fontsize=18,
    )
    ax.set_ylim(0, 1)
    ax.tick_params(labelsize=13)
    ax.legend(fontsize=14, loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(outpath, dpi=160)
    plt.close(fig)


def plot_rank_scatter(y_true: np.ndarray, y_pred: np.ndarray,
                      outpath: Path, tag: str, spearman_rho: float) -> None:
    rank_true = stats.rankdata(-y_true, method="average")
    rank_pred = stats.rankdata(-y_pred, method="average")
    n = len(y_true)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(rank_true, rank_pred, s=8, alpha=0.18,
               color=WONG_BLUE, edgecolor="none")
    ax.plot([1, n], [1, n], color="black", lw=1, ls="--", alpha=0.5,
            label="perfect")
    ax.set_xlabel("true rank  (1 = most permeable)", fontsize=16)
    ax.set_ylabel("predicted rank", fontsize=16)
    ax.set_title(f"{tag}: predicted vs true rank  (ρ = {spearman_rho:.2f})",
                 fontsize=18)
    ax.tick_params(labelsize=13)
    ax.legend(fontsize=14, loc="lower right")
    ax.set_aspect("equal")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(outpath, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ranking-quality diagnostic on held-out predictions.")
    parser.add_argument("--predictions", type=Path, required=True,
                        help="CSV with columns CycPeptMPDB_ID, target, pred, split")
    parser.add_argument("--tag", type=str, required=True,
                        help="short identifier used in output filenames + titles")
    args = parser.parse_args()

    df_raw = pd.read_csv(args.predictions)
    required_cols = {"CycPeptMPDB_ID", "target", "pred", "split"}
    missing = required_cols - set(df_raw.columns)
    if missing:
        raise ValueError(
            f"predictions CSV missing columns: {sorted(missing)}; "
            f"found: {sorted(df_raw.columns)}")

    df = aggregate_per_peptide(df_raw)
    n_rows, n_peptides = len(df_raw), len(df)
    print(f"aggregated {n_rows} rows → {n_peptides} unique peptides "
          f"(fold-count distribution: "
          f"{dict(df['n_folds'].value_counts().sort_index())})")

    y_true = inverse_transform(df["target"].to_numpy(dtype=np.float64))
    y_pred = inverse_transform(df["pred"].to_numpy(dtype=np.float64))
    ids = df["CycPeptMPDB_ID"].tolist()
    if np.any(np.isnan(y_true)) or np.any(np.isnan(y_pred)):
        raise ValueError("NaN values in target or pred column")

    metrics = compute_metrics(y_true, y_pred)
    inversions = find_inversions(y_true, y_pred, ids, N_INVERSIONS_REPORTED)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary_dir = DOCS_ROOT / f"regression-diagnostics-{args.tag}"
    summary_dir.mkdir(parents=True, exist_ok=True)

    p_at_k_path = FIG_DIR / f"{args.tag}_precision_at_k.png"
    rank_scatter_path = FIG_DIR / f"{args.tag}_rank_scatter.png"
    summary_path = summary_dir / f"{args.tag}_ranking_summary.json"
    inversions_path = summary_dir / f"{args.tag}_ranking_inversions.csv"

    plot_precision_at_k(y_true, y_pred, p_at_k_path, args.tag)
    plot_rank_scatter(y_true, y_pred, rank_scatter_path, args.tag,
                      metrics["spearman_rho"])

    summary = {"tag": args.tag,
               "predictions_csv": str(args.predictions),
               **metrics}
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
    inversions.to_csv(inversions_path, index=False)

    print(f"n = {metrics['n']}")
    print(f"Spearman ρ = {metrics['spearman_rho']:.3f}   "
          f"Kendall τ = {metrics['kendall_tau']:.3f}")
    print("Precision@K:")
    for k_str, val in metrics["precision_at_k"].items():
        rnd = metrics["random_baseline_at_k"][k_str]
        print(f"  K = {k_str:<4s}  P@K = {val:.3f}   "
              f"random = {rnd:.3f}   lift = {val / rnd:5.1f}×")
    print("Enrichment Factor (top X%):")
    for pct, val in metrics["enrichment_factor_at_pct"].items():
        print(f"  top {pct}%  EF = {val:.2f}")
    print(f"wrote {p_at_k_path}")
    print(f"wrote {rank_scatter_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {inversions_path}")


if __name__ == "__main__":
    main()
