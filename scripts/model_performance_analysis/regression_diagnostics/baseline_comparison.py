"""Baseline comparison: do trivial predictors match the model on MAE / R² / ρ?

Answers the framing question: MAE = 0.36, R² = 0.50, ρ = 0.74 sounds fine —
but what do predict-mean, predict-median, and a two-descriptor (cLogP + MW)
linear regression get on the same splits? If the gap is small, MAE/R² alone
aren't discriminating useful models.

Inputs
------
Model predictions CSV with columns CycPeptMPDB_ID, target, pred, split
(`target` and `pred` in the MolLoader-scaled range [-1, 1]).
Dataset CSV (data/CycPeptMPDB-4D.csv) with PAMPA, SMILES, and split_0 …
split_9 membership (train/val/test) — used to reconstruct baselines under
the same 10-fold CV the model was trained on.

Outputs
-------
figures/<tag>_baseline_comparison.png                                              Grouped bar chart over metrics × baselines.
docs/experiments/regression-diagnostics-<tag>/<tag>_baseline_comparison.json       Numerical summary.

Example
-------
    python scripts/regression_diagnostics/baseline_comparison.py \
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
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import stats
from sklearn.linear_model import LinearRegression


REPO_ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = REPO_ROOT / "figures"
DOCS_ROOT = REPO_ROOT / "docs" / "experiments"
DATASET_CSV = REPO_ROOT / "data" / "CycPeptMPDB-4D.csv"

WONG_BLUE = "#0072B2"
WONG_VERMILLION = "#D55E00"
WONG_GREY = "#999999"
WONG_SKY = "#56B4E9"

LABEL_MIN = -8.0
LABEL_MAX = -4.0
N_SPLITS = 10
K_FOR_PRECISION = [10, 50, 100]

BASELINE_COLORS = {
    "model":          WONG_BLUE,
    "predict-mean":   WONG_GREY,
    "predict-median": "#666666",
    "cLogP + MW":     WONG_VERMILLION,
}


def inverse_transform(scaled: np.ndarray) -> np.ndarray:
    mid = (LABEL_MAX + LABEL_MIN) / 2.0
    half = (LABEL_MAX - LABEL_MIN) / 2.0
    return scaled * half + mid


def clip_pampa(raw: np.ndarray) -> np.ndarray:
    return np.clip(raw, LABEL_MIN, LABEL_MAX)


def precision_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    top_true = np.argsort(y_true)[::-1][:k]
    top_pred = np.argsort(y_pred)[::-1][:k]
    return len(set(top_true) & set(top_pred)) / k


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    residual = y_true - y_pred
    var_true = float(y_true.var(ddof=1))
    var_pred = float(y_pred.var(ddof=1))
    pearson_r, _ = stats.pearsonr(y_true, y_pred) if var_pred > 0 else (0.0, 1.0)
    spearman_rho, _ = stats.spearmanr(y_true, y_pred) if var_pred > 0 else (0.0, 1.0)
    kendall_tau, _ = stats.kendalltau(y_true, y_pred) if var_pred > 0 else (0.0, 1.0)
    metrics = {
        "n": int(len(y_true)),
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "r_squared": float(pearson_r) ** 2,
        "pearson_r": float(pearson_r),
        "spearman_rho": float(spearman_rho),
        "kendall_tau": float(kendall_tau),
        "var_ratio_pred_over_true": var_pred / var_true if var_true > 0 else 0.0,
    }
    for k in K_FOR_PRECISION:
        if k < len(y_true):
            metrics[f"precision_at_{k}"] = float(precision_at_k(y_true, y_pred, k))
    return metrics


def aggregate_per_peptide(rows: pd.DataFrame) -> pd.DataFrame:
    """Collapse (peptide × fold) rows to one row per peptide by averaging."""
    return rows.groupby("CycPeptMPDB_ID", as_index=False).agg(
        target=("target", "first"),
        pred=("pred", "mean"),
        n_folds=("CycPeptMPDB_ID", "size"),
    )


def run_model(predictions_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(predictions_csv)
    df["target"] = inverse_transform(df["target"].to_numpy(dtype=np.float64))
    df["pred"] = inverse_transform(df["pred"].to_numpy(dtype=np.float64))
    return aggregate_per_peptide(df)


def run_constant_baseline(dataset_df: pd.DataFrame, reducer) -> pd.DataFrame:
    """For each split, predict reducer(train PAMPA) for every test peptide.

    `reducer` is np.mean or np.median. Returned frame has one row per
    (peptide, split) — downstream aggregate_per_peptide averages across splits.
    """
    rows = []
    for split in range(N_SPLITS):
        col = f"split_{split}"
        train = clip_pampa(dataset_df.loc[dataset_df[col] == "train", "PAMPA"].to_numpy())
        test_df = dataset_df.loc[dataset_df[col] == "test", ["CycPeptMPDB_ID", "PAMPA"]]
        const = float(reducer(train))
        rows.append(pd.DataFrame({
            "CycPeptMPDB_ID": test_df["CycPeptMPDB_ID"].to_numpy(),
            "target": clip_pampa(test_df["PAMPA"].to_numpy()),
            "pred": np.full(len(test_df), const, dtype=np.float64),
        }))
    return aggregate_per_peptide(pd.concat(rows, ignore_index=True))


def compute_mol_descriptors(smiles_series: pd.Series) -> np.ndarray:
    """Return (N, 2) array of MolLogP and MolWt; raises on any invalid SMILES."""
    features = np.empty((len(smiles_series), 2), dtype=np.float64)
    for i, smi in enumerate(smiles_series):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"RDKit failed to parse SMILES at row {i}: {smi!r}")
        features[i, 0] = Descriptors.MolLogP(mol)
        features[i, 1] = Descriptors.MolWt(mol)
    return features


def run_clogp_mw_linreg(dataset_df: pd.DataFrame) -> pd.DataFrame:
    X_all = compute_mol_descriptors(dataset_df["SMILES"])
    y_all = clip_pampa(dataset_df["PAMPA"].to_numpy())

    rows = []
    for split in range(N_SPLITS):
        col = f"split_{split}"
        train_mask = (dataset_df[col] == "train").to_numpy()
        test_mask = (dataset_df[col] == "test").to_numpy()
        reg = LinearRegression().fit(X_all[train_mask], y_all[train_mask])
        y_pred = reg.predict(X_all[test_mask])
        test_ids = dataset_df.loc[test_mask, "CycPeptMPDB_ID"].to_numpy()
        rows.append(pd.DataFrame({
            "CycPeptMPDB_ID": test_ids,
            "target": y_all[test_mask],
            "pred": y_pred,
        }))
    return aggregate_per_peptide(pd.concat(rows, ignore_index=True))


def restrict_to_shared_peptides(baselines: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Keep only peptides predicted by every baseline, aligned in same order."""
    shared = set.intersection(*(set(df["CycPeptMPDB_ID"]) for df in baselines.values()))
    shared_sorted = sorted(shared)
    out = {}
    for name, df in baselines.items():
        df = df.set_index("CycPeptMPDB_ID").loc[shared_sorted].reset_index()
        out[name] = df
    return out


def plot_metric_bars(summary: dict[str, dict], outpath: Path, tag: str) -> None:
    """Side-by-side: magnitude metrics (lower=better) and rank metrics (higher=better)."""
    mag_metrics = ["mae", "rmse"]
    rank_metrics = ["r_squared", "spearman_rho", "kendall_tau"]
    mag_labels = ["MAE", "RMSE"]
    rank_labels = ["R²", "Spearman ρ", "Kendall τ"]

    baselines = list(summary.keys())
    colors = [BASELINE_COLORS.get(b, WONG_SKY) for b in baselines]

    fig, (ax_mag, ax_rank) = plt.subplots(1, 2, figsize=(14, 6))

    for ax, metrics, labels, title in (
        (ax_mag, mag_metrics, mag_labels,
         f"{tag}: magnitude metrics (lower is better)"),
        (ax_rank, rank_metrics, rank_labels,
         f"{tag}: rank metrics (higher is better)"),
    ):
        n_metrics = len(metrics)
        n_baselines = len(baselines)
        bar_w = 0.8 / n_baselines
        x_base = np.arange(n_metrics)
        for i, (baseline, color) in enumerate(zip(baselines, colors)):
            vals = [summary[baseline][m] for m in metrics]
            offsets = x_base + (i - (n_baselines - 1) / 2) * bar_w
            bars = ax.bar(offsets, vals, bar_w, color=color,
                          edgecolor="white", linewidth=0.8, label=baseline)
            for rect, val in zip(bars, vals):
                ax.text(rect.get_x() + rect.get_width() / 2,
                        rect.get_height(),
                        f"{val:.2f}", ha="center", va="bottom",
                        fontsize=11)
        ax.set_xticks(x_base)
        ax.set_xticklabels(labels, fontsize=14)
        ax.tick_params(axis="y", labelsize=13)
        ax.set_title(title, fontsize=16)
        ax.legend(fontsize=12, loc="best", frameon=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        if ax is ax_rank:
            ax.axhline(0, color="black", lw=0.7, alpha=0.5)

    fig.suptitle(f"{tag}: trivial baselines vs model", fontsize=18, y=1.02)
    fig.tight_layout()
    fig.savefig(outpath, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare model predictions against trivial baselines.")
    parser.add_argument("--predictions", type=Path, required=True,
                        help="CSV with columns CycPeptMPDB_ID, target, pred, split")
    parser.add_argument("--tag", type=str, required=True,
                        help="short identifier used in output filenames + titles")
    args = parser.parse_args()

    dataset_df = pd.read_csv(DATASET_CSV)
    required_dataset_cols = ({"CycPeptMPDB_ID", "SMILES", "PAMPA"}
                             | {f"split_{i}" for i in range(N_SPLITS)})
    missing = required_dataset_cols - set(dataset_df.columns)
    if missing:
        raise ValueError(
            f"dataset CSV missing columns: {sorted(missing)}; "
            f"found: {sorted(dataset_df.columns)}")

    print("running baselines…")
    baselines = {
        "model":          run_model(args.predictions),
        "predict-mean":   run_constant_baseline(dataset_df, np.mean),
        "predict-median": run_constant_baseline(dataset_df, np.median),
        "cLogP + MW":     run_clogp_mw_linreg(dataset_df),
    }
    baselines = restrict_to_shared_peptides(baselines)

    n_shared = len(next(iter(baselines.values())))
    print(f"evaluating on {n_shared} peptides shared across all baselines")

    summary = {}
    for name, df in baselines.items():
        y_true = df["target"].to_numpy(dtype=np.float64)
        y_pred = df["pred"].to_numpy(dtype=np.float64)
        if np.any(np.isnan(y_true)) or np.any(np.isnan(y_pred)):
            raise ValueError(f"NaN in baseline '{name}'")
        summary[name] = compute_metrics(y_true, y_pred)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary_dir = DOCS_ROOT / f"regression-diagnostics-{args.tag}"
    summary_dir.mkdir(parents=True, exist_ok=True)

    fig_path = FIG_DIR / f"{args.tag}_baseline_comparison.png"
    summary_path = summary_dir / f"{args.tag}_baseline_comparison.json"

    plot_metric_bars(summary, fig_path, args.tag)

    with summary_path.open("w") as f:
        json.dump({"tag": args.tag,
                   "predictions_csv": str(args.predictions),
                   "dataset_csv": str(DATASET_CSV),
                   "n_peptides": n_shared,
                   "baselines": summary}, f, indent=2)

    header = f"{'baseline':<18s}  {'MAE':>6s}  {'RMSE':>6s}  {'R²':>6s}  {'ρ':>6s}  {'τ':>6s}  {'Var(ŷ)/Var(y)':>13s}"
    print(header)
    print("-" * len(header))
    for name, m in summary.items():
        print(f"{name:<18s}  {m['mae']:6.3f}  {m['rmse']:6.3f}  "
              f"{m['r_squared']:6.3f}  {m['spearman_rho']:6.3f}  "
              f"{m['kendall_tau']:6.3f}  {m['var_ratio_pred_over_true']:13.3f}")
    print(f"wrote {fig_path}")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
