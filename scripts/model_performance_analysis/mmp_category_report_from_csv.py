"""MMP category-level diagnostic report computed from a predictions CSV.

Companion to ``mmp_category_report.py`` (which loads a checkpoint and forwards
through one split). This variant takes a predictions CSV that already covers
every peptide as a test prediction in some split (see
``experiments/dmpnn/dmpnn_chemprop_splits_predictions.csv`` produced by
``train_chemprop_all_splits.sh``), so the report uses every curated MMP pair
without restricting to a single split.

Inputs:
    Predictions CSV with columns CycPeptMPDB_ID, target, pred. ``target`` and
    ``pred`` are MolLoader-scaled to [-1, 1]; both are inverse-transformed to
    raw PAMPA (LABEL_MIN = -8, LABEL_MAX = -4) before computing pair deltas.
    The same convention used in ``mean_collapse.py``.

    Pair files: ``<pair_dir>/<source>_pairs.pkl`` for the 5 sources, each
    storing ``id_i``, ``id_j``, ``category``, ``n_changes``, ``pampa_diff``.

Per (source, category, n_changes) plus ALL-source rollup per (category, n_changes):
    n_pairs           how many curated pairs both endpoints have predictions for
    n_ties            pairs with |delta_pred| <= DECISIVE_THRESHOLD
    pair_mse          mean (delta_pred - delta_true)^2 on raw PAMPA scale
    sign_agreement    fraction of non-tie pairs with sign(delta_pred) == sign(delta_true)
    bce               -mean[ z log p + (1-z) log(1-p) ]
                       where p = Phi(delta_pred / 0.26), z = 1 if delta_true > 0

Edit the constants under ``if __name__ == "__main__":`` and rerun.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

LABEL_MIN = -8.0
LABEL_MAX = -4.0
CONFIDENCE_SIGMA_RAW = 0.26
_EPS = 1e-7

SOURCE_NAMES = ["Townsend", "Kelly", "Furukawa", "Wang", "Naylor"]
_SOURCE_TO_PAIR_FILE = {s: f"{s.lower()}_pairs.pkl" for s in SOURCE_NAMES}


def inverse_transform(scaled: np.ndarray) -> np.ndarray:
    mid = (LABEL_MAX + LABEL_MIN) / 2.0
    half = (LABEL_MAX - LABEL_MIN) / 2.0
    return scaled * half + mid


def build_per_pair_df(pred_raw_by_id: dict[str, float],
                      true_raw_by_id: dict[str, float],
                      pair_dir: Path,
                      decisive_threshold: float) -> pd.DataFrame:
    parts = []
    eval_ids = set(pred_raw_by_id)
    for source in SOURCE_NAMES:
        path = pair_dir / _SOURCE_TO_PAIR_FILE[source]
        if not path.exists():
            raise FileNotFoundError(f"Pair file missing for {source}: {path}")
        df = pd.read_pickle(path)
        df["id_i"] = df["id_i"].astype(str)
        df["id_j"] = df["id_j"].astype(str)
        keep = df[df["id_i"].isin(eval_ids) & df["id_j"].isin(eval_ids)].copy()
        if keep.empty:
            continue

        pred_i = keep["id_i"].map(pred_raw_by_id).to_numpy(dtype=np.float64)
        pred_j = keep["id_j"].map(pred_raw_by_id).to_numpy(dtype=np.float64)
        true_i = keep["id_i"].map(true_raw_by_id).to_numpy(dtype=np.float64)
        true_j = keep["id_j"].map(true_raw_by_id).to_numpy(dtype=np.float64)

        delta_pred = pred_i - pred_j
        delta_true_raw_clipped = true_i - true_j
        delta_true = keep["pampa_diff"].to_numpy(dtype=np.float64)

        if not np.allclose(delta_true, delta_true_raw_clipped, atol=1e-6, equal_nan=False):
            n_mismatch = int((np.abs(delta_true - delta_true_raw_clipped) > 1e-6).sum())
            print(f"  [{source}] note: {n_mismatch}/{len(keep)} pairs have raw "
                  f"PAMPA differences that disagree with stored pampa_diff "
                  f"(clipping to [-8,-4]); using stored pampa_diff for "
                  f"consistency with the curated pair files.")

        sq_error = (delta_pred - delta_true) ** 2
        sign_match = (np.sign(delta_pred) == np.sign(delta_true)).astype(np.float64)
        is_tie = (np.abs(delta_pred) <= decisive_threshold).astype(np.float64)

        p_improve = 0.5 * (1.0 + _erf_np(delta_pred / (CONFIDENCE_SIGMA_RAW * math.sqrt(2.0))))
        p_improve = np.clip(p_improve, _EPS, 1.0 - _EPS)
        z = (delta_true > 0).astype(np.float64)
        bce_elem = -(z * np.log(p_improve) + (1.0 - z) * np.log(1.0 - p_improve))

        parts.append(pd.DataFrame({
            "source":     source,
            "category":   keep["category"].values,
            "n_changes":  keep["n_changes"].astype(int).values,
            "delta_pred": delta_pred,
            "delta_true": delta_true,
            "sq_error":   sq_error,
            "sign_match": sign_match,
            "is_tie":     is_tie,
            "bce_elem":   bce_elem,
        }))
    if not parts:
        raise RuntimeError("No curated MMP pairs landed in the eval set.")
    return pd.concat(parts, ignore_index=True)


def aggregate(per_pair_df: pd.DataFrame) -> pd.DataFrame:
    def metrics(g: pd.DataFrame) -> pd.Series:
        decided = g[g["is_tie"] == 0.0]
        sign_agreement = float("nan") if decided.empty else decided["sign_match"].mean()
        return pd.Series({
            "n_pairs":        int(len(g)),
            "n_ties":         int(g["is_tie"].sum()),
            "pair_mse":       g["sq_error"].mean(),
            "sign_agreement": sign_agreement,
            "bce":            g["bce_elem"].mean(),
        })

    by_src = (per_pair_df
              .groupby(["source", "category", "n_changes"], observed=True)
              .apply(metrics, include_groups=False)
              .reset_index())
    by_cat = (per_pair_df
              .groupby(["category", "n_changes"], observed=True)
              .apply(metrics, include_groups=False)
              .reset_index())
    by_cat.insert(0, "source", "ALL")

    out = pd.concat([by_src, by_cat], ignore_index=True)
    out = out.sort_values(["category", "n_changes", "source"]).reset_index(drop=True)
    for col in ("n_pairs", "n_ties"):
        out[col] = out[col].astype(int)
    return out


def _erf_np(x: np.ndarray) -> np.ndarray:
    return np.vectorize(math.erf, otypes=[np.float64])(x)


def run(predictions_csv: Path, pair_dir: Path,
        out_csv: Path, decisive_threshold: float) -> None:
    df = pd.read_csv(predictions_csv)
    required = {"CycPeptMPDB_ID", "target", "pred"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"predictions CSV missing columns: {sorted(missing)}; "
                         f"found: {sorted(df.columns)}")

    n_rows = len(df)
    df = df.groupby("CycPeptMPDB_ID", as_index=False)[["target", "pred"]].mean()
    print(f"Fold-averaged {n_rows} rows -> {len(df)} unique peptides "
          f"({n_rows / len(df):.2f} folds/peptide on average).")

    ids = df["CycPeptMPDB_ID"].astype(str).to_numpy()
    pred_raw = inverse_transform(df["pred"].to_numpy(dtype=np.float64))
    true_raw = inverse_transform(df["target"].to_numpy(dtype=np.float64))
    pred_by_id = dict(zip(ids, pred_raw))
    true_by_id = dict(zip(ids, true_raw))

    per_pair = build_per_pair_df(pred_by_id, true_by_id, pair_dir, decisive_threshold)
    print(f"Curated MMP pairs evaluated: {len(per_pair)}")
    print(f"Decisive threshold: |delta_pred| > {decisive_threshold} raw PAMPA "
          f"counts towards sign_agreement; lower is a tie.")

    out = aggregate(per_pair)

    print("\n=== MMP category report ===")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False, float_format="%.6f")
    print(f"\nwrote {out_csv}")


if __name__ == "__main__":
    PREDICTIONS_CSV = REPO_ROOT / "experiments" / "dmpnn" / "dmpnn_chemprop_splits_predictions.csv"
    PAIR_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
    OUT_CSV = (REPO_ROOT / "docs" / "experiments"
               / "regression-diagnostics-dmpnn-baseline"
               / "dmpnn-baseline_mmp_categories.csv")
    DECISIVE_THRESHOLD = 0.43

    run(predictions_csv=PREDICTIONS_CSV, pair_dir=PAIR_DIR,
        out_csv=OUT_CSV, decisive_threshold=DECISIVE_THRESHOLD)
