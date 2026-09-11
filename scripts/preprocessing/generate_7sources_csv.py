"""Generate CycPeptMPDB-4D 7-source CSV with pristine PAMPA and stratified splits.

Includes 7 source datasets:
1. 2020_Townsend (2,960)
2. 2021_Kelly (1,396)
3. 2016_Furukawa (670, after merging 18 within-source twin pairs)
4. 2018_Naylor (54)
5. 2015_Wang (62)
6. 2024_Faris (234)
7. 2022_Taechalertpaisarn (50, after merging 2 within-source twin pairs)

Total: 5,426 peptides.

Stratification:
- Grouped by Structurally_Unique_ID (SUI) to guarantee zero structural leakage.
- Cross-source duplicate SUIs (Naylor <-> Wang) are pinned to 'train' across all splits.
- Stratified 80/10/10 (train/val/test) by (Source, PAMPA_norm Quartile) across 10 random seeds (strat_split_0..9).

Pristine PAMPA:
- All raw PAMPA values taken directly from master CycPeptMPDB_Peptide_All.csv without manual edits.
- PAMPA_norm = clip(0.5 * PAMPA + 3.0, -1.0, 1.0).

Output: data/CycPeptMPDB-4D_7sources.csv (repo copy read by every consumer)
"""

from pathlib import Path
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MASTER_CSV = _REPO_ROOT / "data" / "CycPeptMPDB_Peptide_All.csv"
DATA_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
BASE_4D_CSV = DATA_DIR / "CycPeptMPDB-4D.csv"
OUTPUT_CSV = _REPO_ROOT / "data" / "CycPeptMPDB-4D_7sources.csv"

N_SPLITS = 10
TRAIN_FRAC = 0.8
VAL_FRAC = 0.1
# TEST_FRAC = 0.1


def to_norm(p: float) -> float:
    """Canonical clip([-8, -4]) -> [-1, 1] normalization."""
    return float(np.clip(0.5 * p + 3.0, -1.0, 1.0))


def load_master_lookups() -> tuple[dict[int, float], dict[int, str]]:
    """Load pristine unedited raw PAMPA and HELM strings from master database."""
    master = pd.read_csv(MASTER_CSV, low_memory=False)
    pampa_sub = master.dropna(subset=["PAMPA"])
    pampa_map = dict(zip(pampa_sub["ID"].astype(int), pampa_sub["PAMPA"].astype(float)))
    helm_map = dict(zip(master["ID"].astype(int), master["HELM"].fillna("").astype(str)))
    return pampa_map, helm_map


def build_5sources_base(pampa_lookup: dict[int, float], helm_lookup: dict[int, str]) -> pd.DataFrame:
    """Build clean 5-source dataframe from CycPeptMPDB-4D.csv with within-source duplicate merges."""
    df = pd.read_csv(BASE_4D_CSV)
    df["PAMPA"] = df["CycPeptMPDB_ID"].map(pampa_lookup)
    df["PAMPA_norm"] = df["PAMPA"].map(to_norm)
    df["HELM"] = df["CycPeptMPDB_ID"].map(helm_lookup)
    df["dedup_note"] = ""

    # Drop legacy split columns if present
    drop_cols = [c for c in df.columns if c.startswith("strat_split_") or c.startswith("loso_")]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    # 1. Merge Furukawa within-source duplicates (18 SUIs / 36 rows)
    furu_mask = df["Source"] == "2016_Furukawa"
    furu_suis = df[furu_mask].groupby("Structurally_Unique_ID").filter(lambda g: len(g) > 1)
    dup_suis = furu_suis["Structurally_Unique_ID"].unique()

    drop_ids = []
    for sui in dup_suis:
        group = df[df["Structurally_Unique_ID"] == sui]
        canon_id = group["CycPeptMPDB_ID"].min()
        other_ids = [pid for pid in group["CycPeptMPDB_ID"] if pid != canon_id]
        mean_pampa = group["PAMPA"].mean()

        canon_idx = df[df["CycPeptMPDB_ID"] == canon_id].index[0]
        df.loc[canon_idx, "PAMPA"] = mean_pampa
        df.loc[canon_idx, "PAMPA_norm"] = to_norm(mean_pampa)
        df.loc[canon_idx, "dedup_note"] = f"merged_with={other_ids}; pampa_mean_of_{len(group)}"
        drop_ids.extend(other_ids)

    df = df[~df["CycPeptMPDB_ID"].isin(drop_ids)].reset_index(drop=True)
    print(f"5-sources base after Furukawa dedup: {len(df)} rows (dropped {len(drop_ids)} redundant rows)")

    # 2. Tag cross-source duplicates (Naylor <-> Wang: SUIs 10 and 25)
    cross_suis = [10, 25]
    for sui in cross_suis:
        group = df[df["Structurally_Unique_ID"] == sui]
        for pid in group["CycPeptMPDB_ID"]:
            other_ids = [o for o in group["CycPeptMPDB_ID"] if o != pid]
            idx = df[df["CycPeptMPDB_ID"] == pid].index[0]
            df.loc[idx, "dedup_note"] = f"cross_source_dup_of={other_ids}; force_train"

    return df


def build_faris_and_tae_rows(pampa_lookup: dict[int, float]) -> pd.DataFrame:
    """Extract Faris (234) and Taechalertpaisarn (50 after dedup) rows from master database."""
    master = pd.read_csv(MASTER_CSV, low_memory=False)

    # A. Faris
    faris = master[(master["Source"] == "2024_Faris") & master["PAMPA"].notna()].copy()
    faris = faris.rename(columns={"ID": "CycPeptMPDB_ID"})
    faris["PAMPA"] = faris["CycPeptMPDB_ID"].map(pampa_lookup)
    faris["PAMPA_norm"] = faris["PAMPA"].map(to_norm)
    faris["dedup_note"] = ""

    # B. Taechalertpaisarn
    tae = master[(master["Source"] == "2022_Taechalertpaisarn") & master["PAMPA"].notna()].copy()
    tae = tae.rename(columns={"ID": "CycPeptMPDB_ID"})
    tae["PAMPA"] = tae["CycPeptMPDB_ID"].map(pampa_lookup)
    tae["PAMPA_norm"] = tae["PAMPA"].map(to_norm)
    tae["dedup_note"] = ""

    # Merge Taechalertpaisarn within-source duplicates (SUIs 7401, 7402)
    tae_drop = []
    for sui in [7401, 7402]:
        group = tae[tae["Structurally_Unique_ID"] == sui]
        if len(group) > 1:
            canon_id = group["CycPeptMPDB_ID"].min()
            other_ids = [pid for pid in group["CycPeptMPDB_ID"] if pid != canon_id]
            mean_pampa = group["PAMPA"].mean()

            canon_idx = tae[tae["CycPeptMPDB_ID"] == canon_id].index[0]
            tae.loc[canon_idx, "PAMPA"] = mean_pampa
            tae.loc[canon_idx, "PAMPA_norm"] = to_norm(mean_pampa)
            tae.loc[canon_idx, "dedup_note"] = f"merged_with={other_ids}; pampa_mean_of_{len(group)}"
            tae_drop.extend(other_ids)

    tae = tae[~tae["CycPeptMPDB_ID"].isin(tae_drop)].reset_index(drop=True)
    print(f"Faris rows: {len(faris)}, Taechalertpaisarn rows: {len(tae)} (dropped {len(tae_drop)})")

    cols = [
        "CycPeptMPDB_ID", "Source", "SMILES", "Original_Name_in_Source_Literature",
        "HELM", "Sequence", "Structurally_Unique_ID", "PAMPA", "PAMPA_norm",
        "Monomer_Length", "dedup_note",
    ]
    return pd.concat([faris[cols], tae[cols]], ignore_index=True)


def assign_quartiles(df: pd.DataFrame) -> pd.DataFrame:
    """Compute PAMPA_norm quartiles (0..3) within each of the 7 sources."""
    df = df.copy()
    df["_quartile"] = -1
    for src, group in df.groupby("Source"):
        q = pd.qcut(group["PAMPA_norm"], q=4, labels=False, duplicates="drop")
        df.loc[group.index, "_quartile"] = q.values
    return df


def stratified_assign(suis: list[int], key_fn, seed: int) -> dict[int, str]:
    """Stratified 80/10/10 assignment over list of SUIs."""
    rng = np.random.default_rng(seed)
    by_strata: dict[tuple, list[int]] = {}
    for sui in suis:
        k = key_fn(sui)
        by_strata.setdefault(k, []).append(sui)

    out = {}
    for k, members in by_strata.items():
        members = members.copy()
        rng.shuffle(members)
        n = len(members)
        n_train = int(round(TRAIN_FRAC * n))
        n_val = int(round(VAL_FRAC * n))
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
    print("Loading pristine master lookups (PAMPA and HELM)...")
    pampa_lookup, helm_lookup = load_master_lookups()

    print("\nBuilding 5-source base table...")
    base_5src = build_5sources_base(pampa_lookup, helm_lookup)

    print("\nBuilding Faris & Taechalertpaisarn rows...")
    faris_tae = build_faris_and_tae_rows(pampa_lookup)

    # Align columns
    common_cols = [
        "CycPeptMPDB_ID", "Source", "SMILES", "Original_Name_in_Source_Literature",
        "HELM", "Sequence", "Structurally_Unique_ID", "PAMPA", "PAMPA_norm",
        "Monomer_Length", "dedup_note",
    ]
    df = pd.concat([base_5src[common_cols], faris_tae[common_cols]], ignore_index=True)
    print(f"\nCombined 7-source table: {len(df)} total peptides")
    print("Source counts:\n", df["Source"].value_counts())

    print("\nGenerating 10 stratified 80/10/10 splits...")
    df = make_splits(df)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSuccessfully wrote {len(df)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
