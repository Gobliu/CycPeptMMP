"""scripts/prepare_interlab_shifts.py — Generate clean inter-laboratory assay shift CSVs.

Applies systematic assay offset Delta in [-1.00, +1.00] to target subsets:
- Peptides already out-of-range (clamped at floor <= -1.0 or ceiling >= +1.0) in baseline
  are left UNCHANGED.
- Peptides originally in-range (-1.0 < PAMPA_norm < +1.0) are shifted by Delta:
  PAMPA_new = clip(PAMPA_orig + Delta, -8.0, -4.0)
  PAMPA_norm_new = clip(0.5 * PAMPA_new + 3.0, -1.0, 1.0)
  (i.e. if shifting causes an in-range peptide to become out-of-range, it clamps).
- All non-target sources remain 100% bitwise identical to pristine 7sources baseline.
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_BASELINE = pathlib.Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D_7sources.csv")
DEFAULT_OUT_DIR = pathlib.Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D/interlab_shifts")

SOURCE_MAP = {
    "Taechalertpaisarn": "2022_Taechalertpaisarn",
    "Naylor": "2018_Naylor",
    "Wang": "2015_Wang",
    "Faris": "2024_Faris",
    "Furukawa": "2016_Furukawa",
    "Townsend": "2020_Townsend",
    "Kelly": "2021_Kelly",
}

DELTAS = [-1.00, -0.75, -0.50, -0.25, 0.25, 0.50, 0.75, 1.00]


def delta_to_tag(d: float) -> str:
    sign = "p" if d > 0 else "m"
    return f"{sign}{abs(d):.2f}"


def generate_single_shift_csv(
    orig_df: pd.DataFrame,
    source_full_name: str,
    delta: float,
) -> pd.DataFrame:
    df = orig_df.copy()
    mask_target_source = df["Source"] == source_full_name

    # In-range peptides in the target source: strictly inside (-1.0, 1.0)
    mask_in_range = (
        mask_target_source
        & (df["PAMPA_norm"] > -1.0)
        & (df["PAMPA_norm"] < 1.0)
    )

    # Shift only in-range peptides
    new_pampa = np.clip(df.loc[mask_in_range, "PAMPA"] + delta, -8.0, -4.0)
    new_pampa_norm = np.clip(0.5 * new_pampa + 3.0, -1.0, 1.0)

    df.loc[mask_in_range, "PAMPA"] = new_pampa
    df.loc[mask_in_range, "PAMPA_norm"] = new_pampa_norm

    # -------------------------------------------------------------------------
    # Verification Assertions
    # -------------------------------------------------------------------------
    # 1. Total shape and columns match
    assert len(df) == len(orig_df), "Row count mismatch"
    assert list(df.columns) == list(orig_df.columns), "Column mismatch"

    # 2. Non-target sources are completely unchanged
    mask_other = ~mask_target_source
    pd.testing.assert_frame_equal(df[mask_other], orig_df[mask_other])

    # 3. Already out-range peptides in target source are completely unchanged
    mask_already_out = mask_target_source & ~mask_in_range
    pd.testing.assert_frame_equal(df[mask_already_out], orig_df[mask_already_out])

    # 4. All PAMPA_norm values across the entire dataset are strictly within [-1.0, 1.0]
    assert df["PAMPA_norm"].min() >= -1.0 - 1e-9, f"PAMPA_norm floor violated: {df['PAMPA_norm'].min()}"
    assert df["PAMPA_norm"].max() <= 1.0 + 1e-9, f"PAMPA_norm ceiling violated: {df['PAMPA_norm'].max()}"

    return df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="Generate clean interlab shifted CSVs.")
    parser.add_argument("--baseline", type=pathlib.Path, default=DEFAULT_BASELINE, help="Path to 7sources baseline CSV")
    parser.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR, help="Output directory for shift CSVs")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    orig_df = pd.read_csv(args.baseline)

    logging.info("Loaded baseline from %s with %d rows", args.baseline, len(orig_df))

    total_files = 0
    for subset_key, source_full_name in SOURCE_MAP.items():
        if source_full_name not in orig_df["Source"].values:
            logging.warning("Source %s not in baseline, skipping", source_full_name)
            continue

        n_subset = (orig_df["Source"] == source_full_name).sum()
        logging.info("Processing subset %s (%s, N=%d)...", subset_key, source_full_name, n_subset)

        for delta in DELTAS:
            tag = delta_to_tag(delta)
            out_csv = args.out_dir / f"CycPeptMPDB-4D_shift_{subset_key}_{tag}.csv"

            shifted_df = generate_single_shift_csv(orig_df, source_full_name, delta)
            shifted_df.to_csv(out_csv, index=False)
            total_files += 1

            # Log details
            target_norm = shifted_df[shifted_df["Source"] == source_full_name]["PAMPA_norm"]
            n_floor = (target_norm <= -1.0 + 1e-9).sum()
            n_ceil = (target_norm >= 1.0 - 1e-9).sum()
            n_in = len(target_norm) - n_floor - n_ceil
            logging.info(
                "  -> %s (delta=%+.2f): in_range=%d, floor_clamped=%d, ceil_clamped=%d, mean_norm=%.3f",
                out_csv.name, delta, n_in, n_floor, n_ceil, target_norm.mean()
            )

    logging.info("Successfully generated and validated %d shift CSV files in %s", total_files, args.out_dir)


if __name__ == "__main__":
    main()
