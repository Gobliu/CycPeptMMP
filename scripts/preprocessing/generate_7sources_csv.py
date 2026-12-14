"""Generate 7-source cyclic peptide CSV with pristine PAMPA and stratified splits.

Builds directly from master data/CycPeptMPDB_Peptide_All.csv without external
dependencies:
1. 2020_Townsend (3,086 peptides: 1,063 hexamers + 2,023 heptamers)
2. 2021_Kelly (1,518 peptides after merging 1 within-source twin pair)
3. 2016_Furukawa (670 peptides after merging 18 within-source twin pairs)
4. 2018_Naylor (54 peptides, length 6)
5. 2015_Wang (62 peptides, length 6)
6. 2024_Faris (234 peptides, length 9)
7. 2022_Taechalertpaisarn (50 peptides after merging 2 within-source twin pairs)

Total: 5,674 peptides.

Stratification:
- Grouped by Structurally_Unique_ID (SUI) to guarantee zero structural leakage.
- Cross-source duplicate SUIs (Naylor <-> Wang: 10, 25) are pinned to 'train' across all splits.
- Stratified 80/10/10 (train/val/test) by (Source, PAMPA_norm Quartile) across 10 random seeds (strat_split_0..9).
- The ratio is rounded inside each stratum, and SPLIT_RULE below decides which partition
  absorbs the rounding error. Set it and rerun; each rule writes its own output file.

Pristine PAMPA:
- All raw PAMPA values taken directly from master CycPeptMPDB_Peptide_All.csv without manual edits.
- PAMPA_norm = clip(0.5 * PAMPA + 3.0, -1.0, 1.0).

Output: the file _OUTPUT_BY_RULE names for the active SPLIT_RULE (repo copy read
by every consumer)
"""

import math
from pathlib import Path
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MASTER_CSV = _REPO_ROOT / "data" / "CycPeptMPDB_Peptide_All.csv"

N_SPLITS = 10
TRAIN_FRAC = 0.8
VAL_FRAC = 0.1
TEST_FRAC = 0.1

# Which partition absorbs the rounding error inside each (Source, quartile) stratum.
#   "train_val_rounded": train and val each round to nearest and test takes the
#       remainder, so test pays for both round-ups. On a 16-peptide stratum,
#       round(12.8) = 13 and round(1.6) = 2 leave test 1, i.e. 6.2% not 10%.
#   "val_test_ceiled": val and test each round up and train takes the remainder,
#       so no source's test set falls below 10% and train absorbs the shortfall.
#   "val_test_balanced": train keeps the count "train_val_rounded" gives it, so
#       the training set is identical peptide for peptide, and each source then
#       divides its holdout as evenly as the strata allow. A source is touched
#       when its rounded val and test differ by two or more, or when val exceeds
#       test at all, so val never ends up larger than test: Taechalertpaisarn
#       4/6 -> 5/5, Wang 7/5 -> 6/6 and Townsend 309/308 -> 308/309, three
#       peptides in the whole table.
SPLIT_RULE = "val_test_balanced"

# The active rule writes the canonical CSV that src.data_paths.SPLIT_CSV names and
# every consumer reads; the retired rules keep their own filenames so switching
# SPLIT_RULE to one of them cannot overwrite the published split.
_OUTPUT_BY_RULE = {
    "train_val_rounded": "CycPeptMPDB-4D_7sources_train_val_rounded.csv",
    "val_test_ceiled": "CycPeptMPDB-4D_7sources_val_test_ceiled.csv",
    "val_test_balanced": "CycPeptMPDB-4D_7sources.csv",
}
OUTPUT_CSV = _REPO_ROOT / "data" / _OUTPUT_BY_RULE[SPLIT_RULE]


def to_norm(p: float) -> float:
    """Canonical clip([-8, -4]) -> [-1, 1] normalization."""
    return float(np.clip(0.5 * p + 3.0, -1.0, 1.0))


def merge_within_source_duplicates(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    """Merge duplicate rows with the same Structurally_Unique_ID within source_name."""
    src_mask = df["Source"] == source_name
    src_df = df[src_mask]
    dup_suis = src_df.groupby("Structurally_Unique_ID").filter(lambda g: len(g) > 1)["Structurally_Unique_ID"].unique()

    drop_ids = []
    for sui in dup_suis:
        group = df[src_mask & (df["Structurally_Unique_ID"] == sui)]
        canon_id = group["CycPeptMPDB_ID"].min()
        other_ids = [pid for pid in group["CycPeptMPDB_ID"] if pid != canon_id]
        mean_pampa = group["PAMPA"].mean()

        canon_idx = df[df["CycPeptMPDB_ID"] == canon_id].index[0]
        df.loc[canon_idx, "PAMPA"] = mean_pampa
        df.loc[canon_idx, "PAMPA_norm"] = to_norm(mean_pampa)
        df.loc[canon_idx, "dedup_note"] = f"merged_with={other_ids}; pampa_mean_of_{len(group)}"
        drop_ids.extend(other_ids)

    df = df[~df["CycPeptMPDB_ID"].isin(drop_ids)].reset_index(drop=True)
    if drop_ids:
        print(f"  {source_name}: merged {len(dup_suis)} twin groups (dropped {len(drop_ids)} rows)")
    return df


def build_7sources_from_master() -> pd.DataFrame:
    """Extract and curate all 7 literature sources directly from master database."""
    master = pd.read_csv(MASTER_CSV, low_memory=False)

    source_specs = [
        ("2020_Townsend", [6, 7]),
        ("2021_Kelly", [10]),
        ("2016_Furukawa", [6]),
        ("2018_Naylor", [6]),
        ("2015_Wang", [6]),
        ("2024_Faris", [9]),
        ("2022_Taechalertpaisarn", [6]),
    ]

    parts = []
    for source_name, lengths in source_specs:
        mask = (
            (master["Source"] == source_name)
            & master["PAMPA"].notna()
            & master["Monomer_Length"].isin(lengths)
        )
        sub = master[mask].copy()
        sub = sub.rename(columns={"ID": "CycPeptMPDB_ID"})
        sub["PAMPA_norm"] = sub["PAMPA"].map(to_norm)
        sub["dedup_note"] = ""
        parts.append(sub)

    cols = [
        "CycPeptMPDB_ID", "Source", "SMILES", "Original_Name_in_Source_Literature",
        "HELM", "Sequence", "Structurally_Unique_ID", "PAMPA", "PAMPA_norm",
        "Monomer_Length", "dedup_note",
    ]
    df = pd.concat([p[cols] for p in parts], ignore_index=True)

    # 1. Merge within-source duplicates
    for src in ["2016_Furukawa", "2022_Taechalertpaisarn", "2021_Kelly"]:
        df = merge_within_source_duplicates(df, src)

    # 2. Tag cross-source duplicates (Naylor <-> Wang: SUIs 10 and 25)
    for sui in [10, 25]:
        group = df[df["Structurally_Unique_ID"] == sui]
        for pid in group["CycPeptMPDB_ID"]:
            other_ids = [o for o in group["CycPeptMPDB_ID"] if o != pid]
            idx = df[df["CycPeptMPDB_ID"] == pid].index[0]
            df.loc[idx, "dedup_note"] = f"cross_source_dup_of={other_ids}; force_train"

    return df


def assign_quartiles(df: pd.DataFrame) -> pd.DataFrame:
    """Compute PAMPA_norm quartiles (0..3) within each of the 7 sources."""
    df = df.copy()
    df["_quartile"] = -1
    for src, group in df.groupby("Source"):
        q = pd.qcut(group["PAMPA_norm"], q=4, labels=False, duplicates="drop")
        df.loc[group.index, "_quartile"] = q.values
    return df


def stratum_sizes(n: int, stratum_key: tuple) -> tuple[int, int]:
    """Train and val counts for a stratum of n members; test takes what is left."""
    if SPLIT_RULE == "train_val_rounded":
        return int(round(TRAIN_FRAC * n)), int(round(VAL_FRAC * n))
    if SPLIT_RULE == "val_test_ceiled":
        n_val = math.ceil(VAL_FRAC * n)
        n_test = math.ceil(TEST_FRAC * n)
        n_train = n - n_val - n_test
        if n_train < 1:
            raise ValueError(
                f"stratum {stratum_key} has only {n} peptides; ceiling val ({n_val}) "
                f"and test ({n_test}) leaves {n_train} for train"
            )
        return n_train, n_val
    if SPLIT_RULE == "val_test_balanced":
        raise AssertionError(
            "val_test_balanced sizes come from balanced_stratum_sizes(); one stratum "
            "cannot see the rest of its source"
        )
    raise ValueError(f"unknown SPLIT_RULE {SPLIT_RULE!r}; expected one of {sorted(_OUTPUT_BY_RULE)}")


def balanced_stratum_sizes(by_strata: dict[tuple, list[int]]) -> dict[tuple, tuple[int, int]]:
    """Per-stratum (train, val) counts that even out val and test within each source.

    Train keeps the count "train_val_rounded" gives it, so the training set stays
    identical to data/CycPeptMPDB-4D_7sources.csv. Each source then divides its
    holdout as evenly as the strata allow: a source whose rounded val and test
    already differ by at most one peptide, with val the smaller side, is left
    exactly as "train_val_rounded" leaves it. A source off by two or more, or
    one whose val exceeds test at all, has peptides moved one at a time from its
    larger side to its smaller one. A stratum donates only when
    its own larger side exceeds its smaller one, so no stratum is skewed to
    balance the source.
    """
    strata_by_source: dict[str, list[tuple]] = {}
    for key in by_strata:
        strata_by_source.setdefault(key[0], []).append(key)

    sizes: dict[tuple, tuple[int, int]] = {}
    for source, keys in strata_by_source.items():
        keys = sorted(keys)  # quartile order, so the donor choice is deterministic
        n_train = {k: int(round(TRAIN_FRAC * len(by_strata[k]))) for k in keys}
        holdout = {k: len(by_strata[k]) - n_train[k] for k in keys}
        n_val = {k: int(round(VAL_FRAC * len(by_strata[k]))) for k in keys}

        while True:
            total_val = sum(n_val.values())
            total_test = sum(holdout[k] - n_val[k] for k in keys)
            if 0 <= total_test - total_val <= 1:
                break
            short_side_is_val = total_val < total_test
            donors = []
            for k in keys:
                val, test = n_val[k], holdout[k] - n_val[k]
                if (test > val) if short_side_is_val else (val > test):
                    donors.append(k)
            if not donors:
                raise ValueError(
                    f"{source}: val {total_val} and test {total_test} differ by more than "
                    f"one peptide and no stratum can donate without skewing itself"
                )
            n_val[donors[0]] += 1 if short_side_is_val else -1

        for k in keys:
            sizes[k] = (n_train[k], n_val[k])
    return sizes


def stratified_assign(suis: list[int], key_fn, seed: int) -> dict[int, str]:
    """Stratified 80/10/10 assignment over list of SUIs, rounded per SPLIT_RULE."""
    rng = np.random.default_rng(seed)
    by_strata: dict[tuple, list[int]] = {}
    for sui in suis:
        k = key_fn(sui)
        by_strata.setdefault(k, []).append(sui)

    balanced = balanced_stratum_sizes(by_strata) if SPLIT_RULE == "val_test_balanced" else None

    out = {}
    for k, members in by_strata.items():
        members = members.copy()
        rng.shuffle(members)
        n = len(members)
        n_train, n_val = balanced[k] if balanced else stratum_sizes(n, k)
        for sui in members[:n_train]:
            out[sui] = "train"
        for sui in members[n_train:n_train + n_val]:
            out[sui] = "val"
        for sui in members[n_train + n_val:]:
            out[sui] = "test"
    return out


def make_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Generate strat_split_0..9 columns."""
    df = assign_quartiles(df)

    forced_train_suis = set(
        df.loc[df["dedup_note"].fillna("").str.startswith("cross_source_dup_of"), "Structurally_Unique_ID"]
    )
    print(f"Cross-source duplicate SUIs forced to train: {len(forced_train_suis)}")

    sui_key = {}
    for sui, group in df.groupby("Structurally_Unique_ID"):
        canonical = group.loc[group["CycPeptMPDB_ID"].idxmin()]
        sui_key[sui] = (canonical["Source"], int(canonical["_quartile"]))

    non_forced_suis = [s for s in sui_key if s not in forced_train_suis]
    print(f"Non-forced SUIs to stratify: {len(non_forced_suis)}")

    for split_idx in range(N_SPLITS):
        sui_label = stratified_assign(non_forced_suis, lambda s: sui_key[s], seed=split_idx)
        for sui in forced_train_suis:
            sui_label[sui] = "train"

        col = f"strat_split_{split_idx}"
        df[col] = df["Structurally_Unique_ID"].map(sui_label)

        # Verification asserts
        assert df[col].notna().all(), f"NaN found in {col}"
        assert (df.loc[df["Structurally_Unique_ID"].isin(forced_train_suis), col] == "train").all()

        if split_idx == 0:
            counts = df[col].value_counts()
            print(f"  split_0: train={counts.get('train', 0)} ({counts.get('train', 0)/len(df)*100:.1f}%) "
                  f"val={counts.get('val', 0)} ({counts.get('val', 0)/len(df)*100:.1f}%) "
                  f"test={counts.get('test', 0)} ({counts.get('test', 0)/len(df)*100:.1f}%)")

    df = df.drop(columns="_quartile")
    return df


def main() -> None:
    print("Building 7-source table directly from master CycPeptMPDB_Peptide_All.csv...")
    df = build_7sources_from_master()
    print(f"\nCombined 7-source table: {len(df)} total peptides")
    print("Source counts:\n", df["Source"].value_counts())

    print("\nGenerating 10 stratified 80/10/10 splits...")
    df = make_splits(df)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSuccessfully wrote {len(df)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
