"""Compare chemprop DMPNN predictions to ground truth on D/L-flip pairs.

Loads `dl_flip_pair_predictions.pkl` (built by
`evaluate_dmpnn_dl_flip_pairs.py`), flips the sign convention to match
`docs/experiments/dl-flip-effect.md` (delta = L - D, i.e. positive means
D->L raises PAMPA), then bins both true and predicted deltas at
+/- TAU_NORM and reports the 3x3 confusion matrix overall and per source
/ residue family.

TAU_NORM = 0.15 (PAMPA_norm units). The ground-truth study uses
TAU_RAW = 0.3 in raw PAMPA. PAMPA_norm = (clip(PAMPA, -8, -4) + 6) / 2
has slope 0.5 in the unclipped range, so TAU_NORM = TAU_RAW / 2 = 0.15
keeps the bucket boundaries equivalent for unclipped pairs.

Inputs:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/dl_flip_pair_predictions.pkl
Outputs:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/dl_flip_prediction_vs_truth.log
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
IN_PATH = DATA_DIR / "dl_flip_pair_predictions.pkl"
LOG_PATH = DATA_DIR / "dl_flip_prediction_vs_truth.log"

TAU_NORM = 0.15
MIN_SUBSET_SIZE = 20


def main() -> None:
    logf = open(LOG_PATH, "w")
    def log(msg: str) -> None:
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    df = load_and_flip_signs()
    df["true_bucket"] = df["delta_DL_true"].apply(bucket_for)
    df["pred_bucket"] = df["delta_DL_pred"].apply(bucket_for)

    log(f"Loaded {len(df):,} (pair, split) observations from {IN_PATH}")
    log(f"  unique pairs: {df.groupby(['id_D', 'id_L']).ngroups:,}")
    log(f"  TAU_NORM = {TAU_NORM} (matches TAU_RAW = {2*TAU_NORM} via scale factor 0.5)\n")

    log("=== Distributions of delta_DL ===")
    for col, name in [("delta_DL_true", "true"), ("delta_DL_pred", "pred")]:
        d = df[col]
        log(f"  {name:>5s}: mean={d.mean():+.4f}  median={d.median():+.4f}  "
            f"std={d.std():.4f}  |mean|={d.abs().mean():.4f}")
    log("")

    log("=== Overall confusion matrix ===")
    print_confusion_and_metrics(df, log)

    log("\n=== By source ===")
    for src, sub in df.groupby("source"):
        log(f"\n[{src}]  n={len(sub)}, unique pairs="
            f"{sub.groupby(['id_D', 'id_L']).ngroups}")
        if len(sub) < MIN_SUBSET_SIZE:
            log(f"  (skipped: subset too small)")
            continue
        print_confusion_and_metrics(sub, log, indent="  ")

    log("\n=== By residue family ===")
    for (res, m), sub in df.groupby(["residue", "methylated"]):
        fam = ("NMe-" if m else "") + res
        if len(sub) < MIN_SUBSET_SIZE:
            continue
        log(f"\n[{fam}]  n={len(sub)}")
        print_confusion_and_metrics(sub, log, indent="  ")

    logf.close()


def load_and_flip_signs() -> pd.DataFrame:
    with open(IN_PATH, "rb") as f:
        df = pickle.load(f)
    df["delta_DL_true"] = -df["delta_norm_true"]
    df["delta_DL_pred"] = -df["delta_norm_pred"]
    return df


def bucket_for(delta: float) -> str:
    if delta > TAU_NORM:
        return "positive"
    if delta < -TAU_NORM:
        return "negative"
    return "hard"


def print_confusion_and_metrics(df: pd.DataFrame, log, indent: str = "") -> None:
    pivot = df.groupby(["true_bucket", "pred_bucket"]).size().unstack(fill_value=0)
    pivot = pivot.reindex(
        index=["positive", "hard", "negative"],
        columns=["positive", "hard", "negative"],
        fill_value=0,
    )
    n = len(df)
    log(f"{indent}                pred=pos  pred=hard  pred=neg  total")
    row_totals = pivot.sum(axis=1)
    for true_b in ["positive", "hard", "negative"]:
        row = pivot.loc[true_b]
        log(f"{indent}  true={true_b:>9s}  {row['positive']:>7d}  "
            f"{row['hard']:>9d}  {row['negative']:>7d}  {row_totals[true_b]:>5d}")
    col_totals = pivot.sum(axis=0)
    log(f"{indent}          total  {col_totals['positive']:>7d}  "
        f"{col_totals['hard']:>9d}  {col_totals['negative']:>7d}  {n:>5d}")

    diag = (pivot.loc["positive", "positive"]
            + pivot.loc["hard", "hard"]
            + pivot.loc["negative", "negative"])
    overall_acc = diag / n if n > 0 else float("nan")

    pp = pivot.loc["positive", "positive"]
    nn = pivot.loc["negative", "negative"]
    pn = pivot.loc["positive", "negative"]
    np_ = pivot.loc["negative", "positive"]
    committed_both = pp + nn + pn + np_
    sign_acc = (pp + nn) / committed_both if committed_both > 0 else float("nan")

    if n > 1:
        r = float(np.corrcoef(df["delta_DL_true"], df["delta_DL_pred"])[0, 1])
    else:
        r = float("nan")
    mae = float((df["delta_DL_pred"] - df["delta_DL_true"]).abs().mean())

    log(f"{indent}  3-way acc = {overall_acc:.3f}  ({diag}/{n})")
    sign_str = (f"sign acc (both committed) = {sign_acc:.3f}  "
                f"({pp+nn}/{committed_both})"
                if committed_both > 0 else "sign acc: undefined (no committed pairs)")
    log(f"{indent}  {sign_str}")
    log(f"{indent}  Pearson r = {r:+.3f}, MAE = {mae:.4f}, "
        f"mean(true)={df['delta_DL_true'].mean():+.4f}, "
        f"mean(pred)={df['delta_DL_pred'].mean():+.4f}")


if __name__ == "__main__":
    main()
