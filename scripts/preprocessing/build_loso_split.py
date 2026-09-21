"""Build a leave-one-source-out split CSV for the 7-source dataset.

One held-out library becomes the test set; validation is drawn from the
remaining libraries, stratified by (Source, PAMPA_norm quartile) over
Structurally_Unique_ID, exactly as `generate_7sources_csv.py` does for the ten
random splits. The assignment is written to `strat_split_0` of a copy of the
7-source CSV, so every existing consumer (`PeptideTable`, `load_edge_pools`,
the training and inference scripts) reads it unchanged with `split_k: 0`.

Pairs exist only within a source, so the held-out library has no pair to any
training peptide: its R2_test pool is empty by construction and its
within-library pairs land in R3_test. Anchors are revealed from that pool at
inference, which is why no anchor is marked `train` here.

Output: data/CycPeptMPDB-4D_7sources_loso_<library>.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SOURCE_CSV = _REPO_ROOT / "data" / "CycPeptMPDB-4D_7sources.csv"


def write_loso_split(held_out_source: str, val_fraction: float, seed: int) -> Path:
    """Write the split CSV for one held-out library and return its path."""
    peptides = pd.read_csv(SOURCE_CSV)
    if held_out_source not in set(peptides["Source"]):
        raise ValueError(
            f"{held_out_source!r} is not a Source in {SOURCE_CSV.name}; "
            f"known: {sorted(set(peptides['Source']))}"
        )

    roles = pd.Series("train", index=peptides.index, dtype=object)
    held_out = peptides["Source"] == held_out_source
    roles[held_out] = "test"

    val_suis = sample_val_suis(peptides[~held_out], val_fraction, seed)
    roles[peptides["Structurally_Unique_ID"].isin(val_suis) & ~held_out] = "val"

    peptides["strat_split_0"] = roles.values
    out_path = SOURCE_CSV.with_name(
        f"CycPeptMPDB-4D_7sources_loso_{held_out_source.split('_')[1].lower()}.csv"
    )
    peptides.to_csv(out_path, index=False)

    counts = peptides["strat_split_0"].value_counts()
    print(f"held out {held_out_source}: " + ", ".join(f"{r}={counts[r]}" for r in ("train", "val", "test")))
    print(f"wrote {out_path}")
    return out_path


def sample_val_suis(training_pool: pd.DataFrame, val_fraction: float, seed: int) -> set:
    """Pick validation SUIs, stratified by (Source, PAMPA_norm quartile).

    Cross-source duplicate SUIs (the Naylor/Wang pair) are pinned to train, as
    in the random splits, so one structure never spans two roles.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1); got {val_fraction}")

    forced_train = set(
        training_pool.loc[
            training_pool["dedup_note"].fillna("").str.startswith("cross_source_dup_of"),
            "Structurally_Unique_ID",
        ]
    )
    rng = np.random.default_rng(seed)
    val_suis: set = set()
    for _, group in training_pool.groupby("Source"):
        quartile = pd.qcut(group["PAMPA_norm"], q=4, labels=False, duplicates="drop")
        for _, stratum in group.groupby(quartile):
            suis = [s for s in stratum["Structurally_Unique_ID"].unique() if s not in forced_train]
            rng.shuffle(suis)
            n_val = int(round(val_fraction * len(suis)))
            val_suis.update(suis[:n_val])
    return val_suis


if __name__ == "__main__":
    HELD_OUT_SOURCE = "2024_Faris"
    VAL_FRACTION = 0.1
    SEED = 0

    write_loso_split(HELD_OUT_SOURCE, VAL_FRACTION, SEED)
