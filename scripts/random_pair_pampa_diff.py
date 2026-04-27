"""Random-pair and one-step pair |PAMPA diff| baselines per source.

Two complementary baselines:

1. **Random-pair**: for each source, draw N_PAIRS random (i, j) index
   pairs and report mean / std of |PAMPA_i - PAMPA_j|. This is the null
   distribution that modification-pair effects and model errors should
   be benchmarked against.
2. **One-step**: from `<source>_pairs.pkl`, take all pairs with
   `n_changes == 1` (single-position single-aspect Hamming-1 mods:
   pure D/L flip, pure methylation, pure residue substitution) and
   report the same stats overall and by category. This isolates the
   per-step modification effect size.

PAMPA values are clipped to [-8, -4] before differencing, matching the
PAMPA_norm convention. Values like -10 are 'below detection' censored
floors, not real measurements; without clipping they inflate |diff| for
sources that contain them (Wang, Furukawa, Townsend, Kelly).

Random-pair sampling is with replacement; self-pairs (i == j) are
filtered out. With N_PAIRS = 10,000, even the smallest source (Naylor,
n = 54) gets ~9,800 distinct draws — enough to estimate the mean to
~0.01.

Inputs:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/<source>_pairs.pkl
Outputs:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/random_pair_pampa_diff.log
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
CSV_PATH = DATA_DIR / "CycPeptMPDB-4D.csv"
LOG_PATH = DATA_DIR / "random_pair_pampa_diff.log"

SOURCES_FULL = ["2015_Wang", "2018_Naylor", "2016_Furukawa",
                "2021_Kelly", "2020_Townsend"]
SOURCES_SHORT = ["wang", "naylor", "furukawa", "kelly", "townsend"]

N_PAIRS = 10_000
SEED = 0
PAMPA_FLOOR = -8.0
PAMPA_CEIL = -4.0
MIN_CATEGORY_SIZE = 5


def main() -> None:
    logf = open(LOG_PATH, "w")
    def log(msg: str) -> None:
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    df = load_pampa_table()

    log(f"PAMPA clipped to [{PAMPA_FLOOR:+.1f}, {PAMPA_CEIL:+.1f}] before "
        f"computing diffs (matches PAMPA_norm convention).\n")

    log(f"=== Random-pair baseline (N_PAIRS = {N_PAIRS:,}, seed = {SEED}) ===")
    print_random_pair_table(df, np.random.default_rng(SEED), log, clip=True)
    log("\n=== Random-pair baseline (raw PAMPA, same index pairs) ===")
    print_random_pair_table(df, np.random.default_rng(SEED), log, clip=False)

    log("\n=== One-step pair |diff| (n_changes == 1, clipped) ===")
    print_one_step_overall(log)

    log("\n=== One-step pair |diff| by category (clipped) ===")
    print_one_step_by_category(log)

    logf.close()


def load_pampa_table() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df = df[df["PAMPA"].notna()].copy()
    return df


def print_random_pair_table(df: pd.DataFrame, rng: np.random.Generator,
                            log, clip: bool) -> None:
    log(f"  {'source':>14s} {'n_pep':>6s} {'min':>6s} {'max':>6s}  "
        f"{'std(PAMPA)':>11s}  {'|diff| mean':>11s} {'|diff| std':>10s}")
    for src in SOURCES_FULL:
        sub = df[df["Source"] == src]
        vals = sub["PAMPA"].to_numpy()
        if clip:
            vals = np.clip(vals, PAMPA_FLOOR, PAMPA_CEIL)
        i = rng.integers(0, len(vals), N_PAIRS)
        j = rng.integers(0, len(vals), N_PAIRS)
        mask = i != j
        i, j = i[mask], j[mask]
        abs_diff = np.abs(vals[i] - vals[j])
        log(f"  {src:>14s} {len(vals):>6d} "
            f"{vals.min():>+6.2f} {vals.max():>+6.2f}  "
            f"{vals.std():>11.4f}  "
            f"{abs_diff.mean():>11.4f} {abs_diff.std():>10.4f}")


def print_one_step_overall(log) -> None:
    log(f"  {'source':>10s} {'n_pairs':>8s}  "
        f"{'|diff| mean':>11s} {'|diff| std':>10s}")
    for src in SOURCES_SHORT:
        df = load_pair_pkl(src)
        one = df[df["n_changes"] == 1]
        m, s, n = clipped_abs_diff_stats(one)
        log(f"  {src:>10s} {n:>8d}  {m:>11.4f} {s:>10.4f}")


def print_one_step_by_category(log) -> None:
    log(f"  {'source':>10s} {'category':>22s} {'n':>6s}  "
        f"{'|diff| mean':>11s} {'|diff| std':>10s}")
    for src in SOURCES_SHORT:
        df = load_pair_pkl(src)
        one = df[df["n_changes"] == 1]
        for cat, sub in one.groupby("category"):
            if len(sub) < MIN_CATEGORY_SIZE:
                continue
            m, s, n = clipped_abs_diff_stats(sub)
            log(f"  {src:>10s} {cat:>22s} {n:>6d}  "
                f"{m:>11.4f} {s:>10.4f}")


def load_pair_pkl(src_short: str) -> pd.DataFrame:
    with open(DATA_DIR / f"{src_short}_pairs.pkl", "rb") as f:
        return pickle.load(f)


def clipped_abs_diff_stats(df: pd.DataFrame) -> tuple[float, float, int]:
    pi = np.clip(df["pampa_i"].to_numpy(), PAMPA_FLOOR, PAMPA_CEIL)
    pj = np.clip(df["pampa_j"].to_numpy(), PAMPA_FLOOR, PAMPA_CEIL)
    d = np.abs(pi - pj)
    return float(d.mean()), float(d.std()), len(d)


if __name__ == "__main__":
    main()
