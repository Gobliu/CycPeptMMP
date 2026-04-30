"""Binary-classification diagnostic over a ladder of PAMPA thresholds.

Treats the regression output as a ranking score and evaluates the "is this
peptide permeable?" decision at three label thresholds that span lax →
deployment-relevant:

    PAMPA > −6.0    "not impermeable"          ~66% positive
    PAMPA > −5.5    "moderately permeable"     ~36% positive
    PAMPA > −5.0    "deployment-relevant tail"  ~6% positive

AUPRC and AUC-ROC agree when classes are balanced (at −6) and diverge as the
threshold tightens (at −5). AUPRC is the honest summary for the deployment
question ("of the peptides I flag as permeable, what fraction really are?");
AUC-ROC is reported alongside as a sanity/comparison curve.

Inputs
------
CSV with columns CycPeptMPDB_ID, target, pred, split (MolLoader-scaled
[-1, 1]). Fold-averaged per peptide before scoring.

Outputs
-------
figures/<tag>_auprc_thresholds.png                                              PR + ROC curves at each label threshold.
docs/experiments/regression-diagnostics-<tag>/<tag>_auprc_thresholds.json       Per-threshold AUPRC / AUC-ROC summary.

Example
-------
    python scripts/regression_diagnostics/auprc_thresholds.py \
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
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = REPO_ROOT / "figures"
DOCS_ROOT = REPO_ROOT / "docs" / "experiments"

WONG_BLUE = "#0072B2"
WONG_VERMILLION = "#D55E00"
WONG_GREEN = "#009E73"
WONG_GREY = "#999999"

LABEL_MIN = -8.0
LABEL_MAX = -4.0

LABEL_THRESHOLDS = [-6.0, -5.5, -5.0]
THRESHOLD_COLORS = {
    -6.0: WONG_BLUE,
    -5.5: WONG_VERMILLION,
    -5.0: WONG_GREEN,
}
THRESHOLD_TAGS = {
    -6.0: "not impermeable",
    -5.5: "moderately permeable",
    -5.0: "deployment tail",
}


def inverse_transform(scaled: np.ndarray) -> np.ndarray:
    mid = (LABEL_MAX + LABEL_MIN) / 2.0
    half = (LABEL_MAX - LABEL_MIN) / 2.0
    return scaled * half + mid


def aggregate_per_peptide(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("CycPeptMPDB_ID", as_index=False).agg(
        target=("target", "first"),
        pred=("pred", "mean"),
    )


def compute_threshold_metrics(y_true_pampa: np.ndarray, y_score: np.ndarray,
                              threshold: float) -> dict:
    """AUPRC and AUC-ROC for the binary label y_true_pampa > threshold."""
    y_bin = (y_true_pampa > threshold).astype(np.int64)
    n_pos = int(y_bin.sum())
    n_neg = int(len(y_bin) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            f"threshold {threshold} yields degenerate split "
            f"(n_pos={n_pos}, n_neg={n_neg})")
    auprc = float(average_precision_score(y_bin, y_score))
    auc_roc = float(roc_auc_score(y_bin, y_score))
    precision, recall, _ = precision_recall_curve(y_bin, y_score)
    fpr, tpr, _ = roc_curve(y_bin, y_score)
    return {
        "threshold": threshold,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "positive_rate": n_pos / (n_pos + n_neg),
        "auprc": auprc,
        "auc_roc": auc_roc,
        "random_baseline_auprc": n_pos / (n_pos + n_neg),
        "pr_curve": {"precision": precision.tolist(), "recall": recall.tolist()},
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    }


def plot_pr_and_roc(results: list[dict], outpath: Path, tag: str) -> None:
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(15, 6.5))

    for r in results:
        thr = r["threshold"]
        color = THRESHOLD_COLORS[thr]
        label_core = f"PAMPA > {thr:g}  ({r['positive_rate']*100:.0f}% pos)"
        ax_pr.plot(r["pr_curve"]["recall"], r["pr_curve"]["precision"],
                   color=color, lw=2.2,
                   label=f"{label_core}  AUPRC = {r['auprc']:.3f}")
        ax_pr.axhline(r["positive_rate"], color=color, lw=1, ls=":", alpha=0.6)
        ax_roc.plot(r["roc_curve"]["fpr"], r["roc_curve"]["tpr"],
                    color=color, lw=2.2,
                    label=f"{label_core}  AUC-ROC = {r['auc_roc']:.3f}")

    ax_pr.set_xlabel("recall", fontsize=16)
    ax_pr.set_ylabel("precision", fontsize=16)
    ax_pr.set_title("PR curves (dotted = random-baseline precision)",
                    fontsize=17)
    ax_pr.set_xlim(0, 1)
    ax_pr.set_ylim(0, 1.02)
    ax_pr.tick_params(labelsize=13)
    ax_pr.legend(fontsize=12, loc="lower left", frameon=False)
    ax_pr.grid(alpha=0.25)
    for side in ("top", "right"):
        ax_pr.spines[side].set_visible(False)

    ax_roc.plot([0, 1], [0, 1], color=WONG_GREY, lw=1, ls="--",
                label="random (AUC = 0.5)")
    ax_roc.set_xlabel("false positive rate", fontsize=16)
    ax_roc.set_ylabel("true positive rate (recall)", fontsize=16)
    ax_roc.set_title("ROC curves", fontsize=17)
    ax_roc.set_xlim(0, 1)
    ax_roc.set_ylim(0, 1.02)
    ax_roc.tick_params(labelsize=13)
    ax_roc.legend(fontsize=12, loc="lower right", frameon=False)
    ax_roc.grid(alpha=0.25)
    for side in ("top", "right"):
        ax_roc.spines[side].set_visible(False)

    fig.suptitle(f"{tag}: AUPRC vs AUC-ROC across label-threshold ladder",
                 fontsize=18, y=1.02)
    fig.tight_layout()
    fig.savefig(outpath, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Binary classification AUPRC / AUC-ROC at a ladder "
                    "of PAMPA label thresholds.")
    parser.add_argument("--predictions", type=Path, required=True,
                        help="CSV with columns CycPeptMPDB_ID, target, pred, split")
    parser.add_argument("--tag", type=str, required=True,
                        help="short identifier used in output filenames + titles")
    args = parser.parse_args()

    df = pd.read_csv(args.predictions)
    required_cols = {"CycPeptMPDB_ID", "target", "pred", "split"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"predictions CSV missing columns: {sorted(missing)}; "
            f"found: {sorted(df.columns)}")

    df = aggregate_per_peptide(df)
    y_true = inverse_transform(df["target"].to_numpy(dtype=np.float64))
    y_score = inverse_transform(df["pred"].to_numpy(dtype=np.float64))
    if np.any(np.isnan(y_true)) or np.any(np.isnan(y_score)):
        raise ValueError("NaN in target or pred column")

    results = [compute_threshold_metrics(y_true, y_score, thr)
               for thr in LABEL_THRESHOLDS]

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary_dir = DOCS_ROOT / f"regression-diagnostics-{args.tag}"
    summary_dir.mkdir(parents=True, exist_ok=True)

    fig_path = FIG_DIR / f"{args.tag}_auprc_thresholds.png"
    summary_path = summary_dir / f"{args.tag}_auprc_thresholds.json"

    plot_pr_and_roc(results, fig_path, args.tag)

    slim = []
    for r in results:
        slim.append({k: v for k, v in r.items()
                     if k not in ("pr_curve", "roc_curve")})
    with summary_path.open("w") as f:
        json.dump({"tag": args.tag,
                   "predictions_csv": str(args.predictions),
                   "n_peptides": int(len(df)),
                   "thresholds": slim}, f, indent=2)

    header = (f"{'threshold':>9s}  {'n_pos':>6s}  {'pos_rate':>8s}  "
              f"{'AUPRC':>7s}  {'AUC-ROC':>8s}  {'rand_AUPRC':>10s}  gap")
    print(header)
    print("-" * len(header))
    for r in results:
        gap = r["auprc"] - r["auc_roc"]
        print(f"{r['threshold']:>9.2f}  {r['n_positive']:6d}  "
              f"{r['positive_rate']:8.3f}  "
              f"{r['auprc']:7.3f}  {r['auc_roc']:8.3f}  "
              f"{r['random_baseline_auprc']:10.3f}  {gap:+.3f}")
    print(f"wrote {fig_path}")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
