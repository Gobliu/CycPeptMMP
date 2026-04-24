"""Tail-error diagnostic: does error concentrate at the high-permeability tail?

Answers: PAMPA labels are heavily concentrated in [-6.5, -5) (roughly 60% of
all peptides). L1 loss weights every sample equally, so the optimum is biased
toward the bulk; the high-permeability tail (which is exactly where drug
candidates live) should show both larger magnitude error AND systematic
under-prediction.

Inputs
------
CSV with columns CycPeptMPDB_ID, target, pred, split (MolLoader-scaled
[-1, 1]). Fold-averaged per peptide before binning.

Outputs
-------
figures/<tag>_tail_errors.png                                              MAE + signed error per PAMPA bin.
docs/experiments/regression-diagnostics-<tag>/<tag>_tail_errors.json       Numerical summary per bin.

Example
-------
    python scripts/regression_diagnostics/tail_errors.py \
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


REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "figures"
DOCS_ROOT = REPO_ROOT / "docs" / "experiments"

WONG_BLUE = "#0072B2"
WONG_VERMILLION = "#D55E00"
WONG_GREY = "#999999"

LABEL_MIN = -8.0
LABEL_MAX = -4.0
BIN_WIDTH = 0.5


def inverse_transform(scaled: np.ndarray) -> np.ndarray:
    mid = (LABEL_MAX + LABEL_MIN) / 2.0
    half = (LABEL_MAX - LABEL_MIN) / 2.0
    return scaled * half + mid


def aggregate_per_peptide(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("CycPeptMPDB_ID", as_index=False).agg(
        target=("target", "first"),
        pred=("pred", "mean"),
    )


def bin_stats(y_true: np.ndarray, y_pred: np.ndarray,
              edges: np.ndarray) -> pd.DataFrame:
    """Per-bin n, MAE, mean signed error, and 95% CI on mean signed error."""
    residual = y_true - y_pred
    bin_idx = np.digitize(y_true, edges) - 1
    bin_idx = np.clip(bin_idx, 0, len(edges) - 2)

    rows = []
    for i in range(len(edges) - 1):
        mask = bin_idx == i
        n = int(mask.sum())
        if n == 0:
            rows.append({
                "bin_lo": float(edges[i]),
                "bin_hi": float(edges[i + 1]),
                "n": 0,
                "mae": float("nan"),
                "signed_err_mean": float("nan"),
                "signed_err_ci_half": float("nan"),
            })
            continue
        residuals_bin = residual[mask]
        mae = float(np.mean(np.abs(residuals_bin)))
        mean_se = float(np.mean(residuals_bin))
        sem = float(np.std(residuals_bin, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        rows.append({
            "bin_lo": float(edges[i]),
            "bin_hi": float(edges[i + 1]),
            "n": n,
            "mae": mae,
            "signed_err_mean": mean_se,
            "signed_err_ci_half": 1.96 * sem,
        })
    return pd.DataFrame(rows)


def plot_tail_errors(stats: pd.DataFrame, outpath: Path, tag: str) -> None:
    centers = (stats["bin_lo"] + stats["bin_hi"]) / 2.0
    labels = [f"[{lo:g}, {hi:g}{')' if i < len(stats) - 1 else ']'}"
              for i, (lo, hi) in enumerate(zip(stats["bin_lo"], stats["bin_hi"]))]

    fig, (ax_mae, ax_bias) = plt.subplots(1, 2, figsize=(17, 6.5))

    bars = ax_mae.bar(centers, stats["mae"], width=BIN_WIDTH * 0.85,
                      color=WONG_BLUE, edgecolor="white", linewidth=0.7)
    for rect, n in zip(bars, stats["n"]):
        ax_mae.text(rect.get_x() + rect.get_width() / 2,
                    rect.get_height(),
                    f"n={n}", ha="center", va="bottom", fontsize=11)
    ax_mae.set_xlabel("true PAMPA bin", fontsize=16)
    ax_mae.set_ylabel("MAE within bin", fontsize=16)
    ax_mae.set_title("MAE concentrates at the tails", fontsize=17)
    ax_mae.set_xticks(centers)
    ax_mae.set_xticklabels(labels, rotation=0, fontsize=11)
    ax_mae.tick_params(axis="y", labelsize=13)
    ax_mae.grid(axis="y", alpha=0.25)
    for side in ("top", "right"):
        ax_mae.spines[side].set_visible(False)

    ax_bias.errorbar(centers, stats["signed_err_mean"],
                     yerr=stats["signed_err_ci_half"],
                     fmt="o-", color=WONG_VERMILLION,
                     ecolor=WONG_VERMILLION, elinewidth=1.5,
                     capsize=5, ms=8, lw=2)
    ax_bias.axhline(0, color="black", lw=0.7, alpha=0.5)
    ax_bias.set_xlabel("true PAMPA bin", fontsize=16)
    ax_bias.set_ylabel("mean signed error  (y_true − y_pred)", fontsize=16)
    ax_bias.set_title(
        "systematic bias — positive at tail = under-prediction",
        fontsize=17)
    ax_bias.set_xticks(centers)
    ax_bias.set_xticklabels(labels, rotation=0, fontsize=11)
    ax_bias.tick_params(axis="y", labelsize=13)
    ax_bias.grid(axis="y", alpha=0.25)
    for side in ("top", "right"):
        ax_bias.spines[side].set_visible(False)

    fig.suptitle(f"{tag}: error structure across the PAMPA range",
                 fontsize=18, y=1.02)
    fig.tight_layout()
    fig.savefig(outpath, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Per-bin error diagnostic on held-out predictions.")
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
    y_pred = inverse_transform(df["pred"].to_numpy(dtype=np.float64))
    if np.any(np.isnan(y_true)) or np.any(np.isnan(y_pred)):
        raise ValueError("NaN in target or pred column")

    edges = np.arange(LABEL_MIN, LABEL_MAX + 1e-9, BIN_WIDTH)
    stats = bin_stats(y_true, y_pred, edges)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary_dir = DOCS_ROOT / f"regression-diagnostics-{args.tag}"
    summary_dir.mkdir(parents=True, exist_ok=True)

    fig_path = FIG_DIR / f"{args.tag}_tail_errors.png"
    summary_path = summary_dir / f"{args.tag}_tail_errors.json"

    plot_tail_errors(stats, fig_path, args.tag)

    with summary_path.open("w") as f:
        json.dump({"tag": args.tag,
                   "predictions_csv": str(args.predictions),
                   "n_peptides": int(len(df)),
                   "bin_width": BIN_WIDTH,
                   "bins": stats.to_dict(orient="records")}, f, indent=2)

    header = f"{'bin':<14s}  {'n':>5s}  {'MAE':>6s}  {'signed err':>11s}  {'95% CI ±':>8s}"
    print(header)
    print("-" * len(header))
    for _, r in stats.iterrows():
        bin_str = f"[{r['bin_lo']:g}, {r['bin_hi']:g})"
        if pd.isna(r["mae"]):
            print(f"{bin_str:<14s}  {int(r['n']):5d}       —            —          —")
        else:
            print(f"{bin_str:<14s}  {int(r['n']):5d}  {r['mae']:6.3f}  "
                  f"{r['signed_err_mean']:+11.3f}  {r['signed_err_ci_half']:8.3f}")
    print(f"wrote {fig_path}")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
