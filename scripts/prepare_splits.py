"""Generate source × PAMPA-quartile stratified splits and LOSO folds for 4D.csv.

Adds columns to `/home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv`:

- `strat_split_0` .. `strat_split_9`:
    80/10/10 train/val/test stratified jointly by (Source × within-source PAMPA
    quartile). Each (source, quartile) cell is split 80/10/10 using the seed.
    10 seeds = 10 independent splits.

- `loso_Furukawa`, `loso_Wang`, `loso_Naylor`:
    Leave-one-source-out folds. Held-out source's rows are labeled `test`.
    Remaining 4 sources are split 90/10 train/val, stratified per
    (Source × within-source PAMPA quartile).

Townsend and Kelly are not LOSO'd (see `docs/design/source-aware-training-and-eval.md`
§7: training-data loss confounds generalization signal).

Preserves existing `split_0..9` columns from the paper's random splits.
Backs up the original CSV on first run. Idempotent on re-run.
"""
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
CSV_PATH = DATA_DIR / "CycPeptMPDB-4D.csv"
BACKUP_PATH = DATA_DIR / "CycPeptMPDB-4D.csv.bak"

N_SEEDS = 10
FRAC_TEST = 0.10
FRAC_VAL = 0.10
FRAC_VAL_IN_LOSO = 0.10
LOSO_SOURCES = ("2016_Furukawa", "2015_Wang", "2018_Naylor")


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found at {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns from {CSV_PATH}")

    if not BACKUP_PATH.exists():
        df.to_csv(BACKUP_PATH, index=False)
        print(f"Backed up original to {BACKUP_PATH}")

    # Idempotent: drop any prior split columns (paper's random, stratified, LOSO).
    to_drop = [
        c for c in df.columns
        if c.startswith("split_") or c.startswith("strat_split_") or c.startswith("loso_")
    ]
    if to_drop:
        df = df.drop(columns=to_drop)
        print(f"Dropped existing split columns: {to_drop}")

    # 10 source × quartile stratified 80/10/10 splits.
    for seed in range(N_SEEDS):
        col = f"strat_split_{seed}"
        df[col] = source_quartile_stratified_split(df, seed, FRAC_TEST, FRAC_VAL)

    # 3 LOSO folds.
    for source in LOSO_SOURCES:
        short = source.split("_")[1]
        col = f"loso_{short}"
        df[col] = loso_split(df, source, seed=0, frac_val=FRAC_VAL_IN_LOSO)

    print("\n=== strat_split_0 per-source × per-set ===")
    print_split_summary(df, "strat_split_0")

    print("\n=== LOSO folds per-source × per-set ===")
    for source in LOSO_SOURCES:
        short = source.split("_")[1]
        print_split_summary(df, f"loso_{short}")

    df.to_csv(CSV_PATH, index=False)
    print(f"\nWrote {len(df.columns)} columns to {CSV_PATH}")


def source_quartile_stratified_split(
    df: pd.DataFrame,
    seed: int,
    frac_test: float,
    frac_val: float,
) -> np.ndarray:
    """Split into train/val/test stratified by (Source × within-source PAMPA quartile).

    Each (source, quartile) cell is split independently using the provided seed.
    """
    labels = np.empty(len(df), dtype=object)
    rng = np.random.default_rng(seed)

    for source, src_df in df.groupby("Source", sort=False):
        q_idx = within_source_quartile(src_df["PAMPA"].values)
        for q in range(4):
            cell_idx = src_df.index.values[q_idx == q]
            n = len(cell_idx)
            if n == 0:
                raise ValueError(
                    f"Source {source} has an empty quartile (q={q}); "
                    f"cannot stratify."
                )
            n_test = max(1, int(round(n * frac_test)))
            n_val = max(1, int(round(n * frac_val)))
            if n_test + n_val >= n:
                raise ValueError(
                    f"Source {source}, quartile {q}: n={n} too small for "
                    f"80/10/10 split (n_val={n_val}, n_test={n_test})."
                )
            n_train = n - n_val - n_test
            shuffled = rng.permutation(cell_idx)
            labels[shuffled[:n_train]] = "train"
            labels[shuffled[n_train:n_train + n_val]] = "val"
            labels[shuffled[n_train + n_val:]] = "test"

    missing = pd.isna(pd.Series(labels)).sum()
    if missing > 0:
        raise RuntimeError(f"{missing} rows not assigned a split label.")
    return labels


def loso_split(
    df: pd.DataFrame,
    held_out_source: str,
    seed: int,
    frac_val: float,
) -> np.ndarray:
    """Leave-one-source-out split.

    Held-out source = test. Remaining 4 sources: 90/10 train/val, stratified
    by (Source × within-source PAMPA quartile).
    """
    labels = np.empty(len(df), dtype=object)
    rng = np.random.default_rng(seed)
    test_mask = (df["Source"] == held_out_source).values
    if not test_mask.any():
        raise ValueError(f"No rows with Source == {held_out_source}.")
    labels[test_mask] = "test"

    remaining = df[~test_mask]
    for source, src_df in remaining.groupby("Source", sort=False):
        q_idx = within_source_quartile(src_df["PAMPA"].values)
        for q in range(4):
            cell_idx = src_df.index.values[q_idx == q]
            n = len(cell_idx)
            if n == 0:
                raise ValueError(
                    f"LOSO-{held_out_source}: source {source} has an empty "
                    f"quartile (q={q})."
                )
            n_val = max(1, int(round(n * frac_val)))
            if n_val >= n:
                raise ValueError(
                    f"LOSO-{held_out_source}: source {source}, quartile {q}: "
                    f"n={n} too small for 90/10 split (n_val={n_val})."
                )
            n_train = n - n_val
            shuffled = rng.permutation(cell_idx)
            labels[shuffled[:n_train]] = "train"
            labels[shuffled[n_train:]] = "val"

    missing = pd.isna(pd.Series(labels)).sum()
    if missing > 0:
        raise RuntimeError(f"{missing} rows not assigned a split label.")
    return labels


def within_source_quartile(pampa_values: np.ndarray) -> np.ndarray:
    """Assign each PAMPA value to a within-source quartile index (0..3)."""
    edges = np.quantile(pampa_values, [0.25, 0.5, 0.75])
    return np.searchsorted(edges, pampa_values, side="right").clip(0, 3)


def print_split_summary(df: pd.DataFrame, col: str) -> None:
    ct = pd.crosstab(df["Source"], df[col])
    print(f"  {col}:")
    print("    " + ct.to_string().replace("\n", "\n    "))


if __name__ == "__main__":
    main()
