"""Random-pair |PAMPA diff| baseline per source.

For each source in CycPeptMPDB-4D, draw N_PAIRS random (i, j) index pairs
from peptides with non-null PAMPA, compute |PAMPA_i - PAMPA_j|, and
report mean and std. This is the null distribution that modification-
pair effects (D/L flip, methylation, residue substitution) and model
errors should be compared against.

PAMPA values are clipped to [-8, -4] before differencing, matching the
PAMPA_norm convention. Values like -10 are 'below detection' censored
floors, not real measurements; without clipping they inflate |diff| for
sources that contain them (Wang, Furukawa, Townsend, Kelly).

Sampling is with replacement; self-pairs (i == j) are filtered out. With
N_PAIRS = 10,000, even the smallest source (Naylor, n = 54) gets
~9,800 distinct draws — enough to estimate the mean to ~0.01.

Inputs:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv
Outputs:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/random_pair_pampa_diff.log
"""
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
CSV_PATH = DATA_DIR / "CycPeptMPDB-4D.csv"
LOG_PATH = DATA_DIR / "random_pair_pampa_diff.log"

SOURCES = ["2015_Wang", "2018_Naylor", "2016_Furukawa", "2021_Kelly", "2020_Townsend"]
N_PAIRS = 10_000
SEED = 0
PAMPA_FLOOR = -8.0
PAMPA_CEIL = -4.0


def main() -> None:
    logf = open(LOG_PATH, "w")
    def log(msg: str) -> None:
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    df = load_pampa_table()

    log(f"N_PAIRS = {N_PAIRS:,} per source, seed = {SEED}")
    log(f"PAMPA clipped to [{PAMPA_FLOOR:+.1f}, {PAMPA_CEIL:+.1f}] before "
        f"computing diffs (matches PAMPA_norm convention).\n")

    log("=== With clipping (canonical) ===")
    print_table(df, np.random.default_rng(SEED), log, clip=True)
    log("\n=== Without clipping (raw PAMPA, for reference; same index pairs) ===")
    print_table(df, np.random.default_rng(SEED), log, clip=False)

    logf.close()


def load_pampa_table() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df = df[df["PAMPA"].notna()].copy()
    return df


def print_table(df: pd.DataFrame, rng: np.random.Generator, log,
                clip: bool) -> None:
    log(f"  {'source':>14s} {'n_pep':>6s} {'min':>6s} {'max':>6s}  "
        f"{'std(PAMPA)':>11s}  {'|diff| mean':>11s} {'|diff| std':>10s}")
    for src in SOURCES:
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


if __name__ == "__main__":
    main()
