"""Paired statistical test of two prediction CSVs on tail peptides.

Picks the test peptides for one strat split, defines "tail" by
percentile of |truth - mean(truth)|, and runs three paired tests
(t-test, Wilcoxon signed-rank, sign test) on:
  - signed error      pred - truth
  - absolute |err|    |pred - truth|
both in raw PAMPA units (= PAMPA_norm * 2 - 6).

Two prediction CSVs are compared (e.g. MAE-loss vs MMP-loss).
Each is described by a path, an ID column, and a prediction column.
The MAE chemprop CLI emits SMILES + PAMPA_norm; our MMP wrapper emits
CycPeptMPDB_ID + pred. Both are accommodated via the per-CSV flags.

Usage example (all positional flags required, no defaults):

  python scripts/tail_paired_test.py \\
      --canon-csv data/CycPeptMPDB-4D.csv \\
      --pred-a-csv  experiments/chemprop/baseline_repeat/split0/model_0/test_predictions.csv \\
      --pred-a-id   SMILES         --pred-a-pred PAMPA_norm  --pred-a-label MAE \\
      --pred-b-csv  experiments/mmp/run_mmp_chemprop_split0/test_predictions.csv \\
      --pred-b-id   CycPeptMPDB_ID --pred-b-pred pred         --pred-b-label MMP \\
      --split 0 --side L --percentile 90
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def main() -> None:
    args = parse_args()
    canon_csv = (REPO_ROOT / args.canon_csv).resolve() if not Path(args.canon_csv).is_absolute() else Path(args.canon_csv)
    a_csv = (REPO_ROOT / args.pred_a_csv).resolve() if not Path(args.pred_a_csv).is_absolute() else Path(args.pred_a_csv)
    b_csv = (REPO_ROOT / args.pred_b_csv).resolve() if not Path(args.pred_b_csv).is_absolute() else Path(args.pred_b_csv)

    print(f"canon  : {canon_csv}")
    print(f"pred A : {a_csv}     id={args.pred_a_id}  pred={args.pred_a_pred}  label={args.pred_a_label}")
    print(f"pred B : {b_csv}     id={args.pred_b_id}  pred={args.pred_b_pred}  label={args.pred_b_label}")
    print(f"split={args.split}  side={args.side}  percentile={args.percentile}\n")

    truth, a_pred, b_pred = load_aligned_predictions(
        canon_csv=canon_csv,
        a_csv=a_csv, a_id=args.pred_a_id, a_pred=args.pred_a_pred,
        b_csv=b_csv, b_id=args.pred_b_id, b_pred=args.pred_b_pred,
        split=args.split,
    )

    mask, threshold = tail_mask(truth, side=args.side, percentile=args.percentile)
    n = int(mask.sum())
    print(f"tail mask: side={args.side}, |tc| > {threshold:.3f} -> n = {n}")
    print(f"truth subset range: [{truth[mask].min():.2f}, {truth[mask].max():.2f}]\n")

    sgn_a = a_pred[mask] - truth[mask]
    sgn_b = b_pred[mask] - truth[mask]
    abs_a = np.abs(sgn_a)
    abs_b = np.abs(sgn_b)
    label_a, label_b = args.pred_a_label, args.pred_b_label

    paired_tests("signed error  (pred - truth)", sgn_a, sgn_b, label_a, label_b)
    paired_tests("absolute |err|             ", abs_a, abs_b, label_a, label_b)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--canon-csv", required=True,
                   help="Canonical CSV with PAMPA_norm + strat_split_{N} columns + SMILES + CycPeptMPDB_ID")
    p.add_argument("--pred-a-csv", required=True)
    p.add_argument("--pred-a-id",   required=True, help="ID column in pred-a CSV (e.g. SMILES or CycPeptMPDB_ID)")
    p.add_argument("--pred-a-pred", required=True, help="Prediction column in pred-a CSV (in PAMPA_norm units)")
    p.add_argument("--pred-a-label", required=True, help="Display label for pred-a (e.g. MAE)")
    p.add_argument("--pred-b-csv", required=True)
    p.add_argument("--pred-b-id",   required=True)
    p.add_argument("--pred-b-pred", required=True)
    p.add_argument("--pred-b-label", required=True)
    p.add_argument("--split", type=int, required=True, help="Split index (uses strat_split_{N})")
    p.add_argument("--side", choices=["L", "R", "both"], required=True,
                   help="L = below-mean tail, R = above-mean tail, both = top X% by |tc|")
    p.add_argument("--percentile", type=float, required=True,
                   help="Percentile threshold on |tc|, e.g. 90 keeps the top 10%%")
    return p.parse_args()


def load_aligned_predictions(
    canon_csv: Path, a_csv: Path, a_id: str, a_pred: str,
    b_csv: Path, b_id: str, b_pred: str, split: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (truth_raw, a_pred_raw, b_pred_raw), all in raw PAMPA, aligned to test rows."""
    canon = pd.read_csv(canon_csv)
    split_col = f"strat_split_{split}"
    if split_col not in canon.columns:
        raise KeyError(f"{split_col} not in {canon_csv}; available: {list(canon.columns)[:10]}")
    test = canon[canon[split_col] == "test"].reset_index(drop=True).copy()

    a_df = pd.read_csv(a_csv)
    b_df = pd.read_csv(b_csv)

    if len(a_df) != len(test):
        raise ValueError(f"pred A has {len(a_df)} rows, test has {len(test)} rows")
    if len(b_df) != len(test):
        raise ValueError(f"pred B has {len(b_df)} rows, test has {len(test)} rows")

    test["pred_a"] = align_pred_column(test, a_df, id_col=a_id, pred_col=a_pred)
    test["pred_b"] = align_pred_column(test, b_df, id_col=b_id, pred_col=b_pred)

    truth = test["PAMPA_norm"].to_numpy() * 2.0 - 6.0
    a_raw = test["pred_a"].to_numpy() * 2.0 - 6.0
    b_raw = test["pred_b"].to_numpy() * 2.0 - 6.0
    return truth, a_raw, b_raw


def align_pred_column(test_df: pd.DataFrame, pred_df: pd.DataFrame,
                      id_col: str, pred_col: str) -> np.ndarray:
    """Align pred_df rows to test_df rows. Two paths:
      * row-order match if id_col equals canon's column verbatim (chemprop CLI),
      * merge-by-ID if pred_df's order differs (our MMP wrapper).
    """
    if id_col not in pred_df.columns:
        raise KeyError(f"{id_col} not in pred CSV; columns: {list(pred_df.columns)}")
    if id_col not in test_df.columns:
        raise KeyError(f"{id_col} not in canon test rows; columns: {list(test_df.columns)}")
    if (test_df[id_col].to_numpy() == pred_df[id_col].to_numpy()).all():
        return pred_df[pred_col].to_numpy()
    merged = test_df[[id_col]].merge(
        pred_df[[id_col, pred_col]], on=id_col, how="left", validate="one_to_one",
    )
    if merged[pred_col].isna().any():
        n_missing = merged[pred_col].isna().sum()
        raise ValueError(f"{n_missing} test rows had no matching {id_col} in pred CSV")
    return merged[pred_col].to_numpy()


def tail_mask(truth: np.ndarray, side: str, percentile: float) -> tuple[np.ndarray, float]:
    """Return (boolean mask, threshold). 'tc' = truth - truth.mean()."""
    tc = truth - truth.mean()
    threshold = float(np.percentile(np.abs(tc), percentile))
    if side == "L":
        return tc < -threshold, threshold
    if side == "R":
        return tc >  threshold, threshold
    return np.abs(tc) > threshold, threshold


def paired_tests(label: str, a: np.ndarray, b: np.ndarray, label_a: str, label_b: str) -> None:
    """Print paired t-test, Wilcoxon, sign test on (a - b). All 2-sided."""
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"a and b must be 1-D paired: got {a.shape} vs {b.shape}")
    n = len(a)
    diff = a - b
    sd = float(diff.std(ddof=1))
    se = sd / np.sqrt(n)

    t_stat, t_p = stats.ttest_rel(a, b)
    w_stat, w_p = stats.wilcoxon(a, b)
    pos = int((diff > 0).sum())
    neg = int((diff < 0).sum())
    ties = int(n - pos - neg)
    sign_p = stats.binomtest(pos, pos + neg, 0.5, alternative="two-sided").pvalue

    print(f"=== {label}   ({label_a} vs {label_b}, paired) ===")
    print(f"  mean({label_a}) = {a.mean():+.4f}    mean({label_b}) = {b.mean():+.4f}")
    print(f"  paired diff: mean = {diff.mean():+.4f}, SD = {sd:.4f}, SE = {se:.4f}")
    print(f"  paired t-test       (2-sided): t = {t_stat:+.3f}, df = {n-1},   p = {t_p:.4f}")
    print(f"  Wilcoxon signed-rk  (2-sided): W = {w_stat:.1f},                p = {w_p:.4f}")
    print(f"  sign test  ({label_a} > {label_b} in {pos}/{pos+neg}, ties = {ties}) (2-sided):       p = {sign_p:.4f}")
    print()


if __name__ == "__main__":
    main()
