"""Mean-collapse diagnostic on held-out regression predictions.

Produces two plots and a JSON summary that together demonstrate whether a
model's predicted PAMPA distribution is compressed toward the training mean —
the expected failure mode of plain L1 / MSE on a concentrated, clamped label
distribution.

Inputs
------
CSV with columns CycPeptMPDB_ID, target, pred, split. `target` and `pred` are
assumed to be in the MolLoader-scaled range [-1, 1] (see
src/mol_loader.py::MolLoader._transform_label); both are inverse-transformed
to raw PAMPA (LABEL_MIN = -8, LABEL_MAX = -4) for reporting.

Outputs
-------
figures/<tag>_pampa_hist_overlay.png                              Truth vs prediction density, raw PAMPA.
figures/<tag>_residual_vs_target.png                              Residual (y_true − y_pred) vs y_true, OLS fit.
docs/experiments/regression-diagnostics-<tag>/<tag>_summary.json  Numerical summary.

Example
-------
    python scripts/regression_diagnostics/mean_collapse.py \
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


REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "figures"
DOCS_ROOT = REPO_ROOT / "docs" / "experiments"

WONG_BLUE = "#0072B2"
WONG_VERMILLION = "#D55E00"

LABEL_MIN = -8.0
LABEL_MAX = -4.0


def inverse_transform(scaled: np.ndarray) -> np.ndarray:
    mid = (LABEL_MAX + LABEL_MIN) / 2.0
    half = (LABEL_MAX - LABEL_MIN) / 2.0
    return scaled * half + mid


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    residual = y_true - y_pred
    var_true = float(y_true.var(ddof=1))
    var_pred = float(y_pred.var(ddof=1))
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    pearson_r, _ = stats.pearsonr(y_true, y_pred)
    spearman_rho, _ = stats.spearmanr(y_true, y_pred)
    slope, intercept, _, _, stderr = stats.linregress(y_true, residual)
    return {
        "n": int(len(y_true)),
        "var_true": var_true,
        "var_pred": var_pred,
        "var_ratio_pred_over_true": var_pred / var_true,
        "mae_raw_pampa": mae,
        "rmse_raw_pampa": rmse,
        "pearson_r": float(pearson_r),
        "r_squared": float(pearson_r) ** 2,
        "spearman_rho": float(spearman_rho),
        "residual_slope_vs_target": float(slope),
        "residual_intercept_vs_target": float(intercept),
        "residual_slope_stderr": float(stderr),
    }


def plot_hist_overlay(y_true: np.ndarray, y_pred: np.ndarray,
                      var_ratio: float, outpath: Path, tag: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    bins = np.linspace(LABEL_MIN, LABEL_MAX, 41)
    ax.hist(y_true, bins=bins, density=True, alpha=0.55, color=WONG_BLUE,
            label=f"truth  (Var = {y_true.var(ddof=1):.2f})",
            edgecolor="white", linewidth=0.5)
    ax.hist(y_pred, bins=bins, density=True, alpha=0.55, color=WONG_VERMILLION,
            label=f"pred   (Var = {y_pred.var(ddof=1):.2f})",
            edgecolor="white", linewidth=0.5)
    ax.set_xlabel("PAMPA", fontsize=16)
    ax.set_ylabel("density", fontsize=16)
    ax.set_title(
        f"{tag}: prediction distribution is compressed "
        f"(Var(ŷ)/Var(y) = {var_ratio:.2f})",
        fontsize=18,
    )
    ax.set_xticks(np.arange(LABEL_MIN, LABEL_MAX + 0.01, 0.5))
    ax.tick_params(labelsize=13)
    ax.legend(fontsize=14, loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(outpath, dpi=160)
    plt.close(fig)


def plot_residual_vs_target(y_true: np.ndarray, y_pred: np.ndarray,
                            metrics: dict, outpath: Path, tag: str) -> None:
    residual = y_true - y_pred
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(y_true, residual, s=10, alpha=0.25,
               color=WONG_BLUE, edgecolor="none")
    xs = np.linspace(LABEL_MIN, LABEL_MAX, 200)
    ys = (metrics["residual_slope_vs_target"] * xs
          + metrics["residual_intercept_vs_target"])
    ax.plot(xs, ys, color=WONG_VERMILLION, lw=2.5,
            label=f"OLS slope = {metrics['residual_slope_vs_target']:+.2f}")
    ax.axhline(0, color="black", lw=0.7, alpha=0.5)
    ax.set_xlabel("true PAMPA", fontsize=16)
    ax.set_ylabel("residual  (y_true − y_pred)", fontsize=16)
    ax.set_title(f"{tag}: systematic bias across target range", fontsize=18)
    ax.set_xticks(np.arange(LABEL_MIN, LABEL_MAX + 0.01, 0.5))
    ax.tick_params(labelsize=13)
    ax.legend(fontsize=14, loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(outpath, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mean-collapse diagnostic on held-out predictions.")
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

    y_true = inverse_transform(df["target"].to_numpy(dtype=np.float64))
    y_pred = inverse_transform(df["pred"].to_numpy(dtype=np.float64))
    if np.any(np.isnan(y_true)) or np.any(np.isnan(y_pred)):
        raise ValueError("NaN values in target or pred column")

    metrics = compute_metrics(y_true, y_pred)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary_dir = DOCS_ROOT / f"regression-diagnostics-{args.tag}"
    summary_dir.mkdir(parents=True, exist_ok=True)

    hist_path = FIG_DIR / f"{args.tag}_pampa_hist_overlay.png"
    resid_path = FIG_DIR / f"{args.tag}_residual_vs_target.png"
    summary_path = summary_dir / f"{args.tag}_summary.json"

    plot_hist_overlay(y_true, y_pred,
                      metrics["var_ratio_pred_over_true"],
                      hist_path, args.tag)
    plot_residual_vs_target(y_true, y_pred, metrics, resid_path, args.tag)

    summary = {"tag": args.tag,
               "predictions_csv": str(args.predictions),
               **metrics}
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"n = {metrics['n']}")
    print(f"Var(y_true) = {metrics['var_true']:.3f}   "
          f"Var(y_pred) = {metrics['var_pred']:.3f}   "
          f"ratio = {metrics['var_ratio_pred_over_true']:.3f}")
    print(f"MAE  = {metrics['mae_raw_pampa']:.3f}   "
          f"RMSE = {metrics['rmse_raw_pampa']:.3f}   "
          f"R²   = {metrics['r_squared']:.3f}   "
          f"ρ    = {metrics['spearman_rho']:.3f}")
    print(f"residual-vs-target OLS slope = "
          f"{metrics['residual_slope_vs_target']:+.3f}")
    print(f"wrote {hist_path}")
    print(f"wrote {resid_path}")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
