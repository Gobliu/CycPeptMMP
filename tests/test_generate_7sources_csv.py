"""Tests for ``scripts/preprocessing/generate_7sources_csv.py``.

Three layers, from the whole pipeline down to single rows:

  1. Regeneration. Running the script reproduces the committed
     ``data/CycPeptMPDB-4D_7sources.csv`` byte for byte. Marked ``slow``
     because it needs the external base table ``CycPeptMPDB-4D.csv``.
  2. Policy on the committed CSV. What the manuscript's Methods section
     states about duplicates, splits and normalisation must hold on the
     file every consumer reads: within-source twins averaged, cross-source
     twins kept and pinned to train, splits grouped by structure, 80/10/10.
  3. Values against the raw dump ``data/CycPeptMPDB_Peptide_All.csv``.
     PAMPA, HELM, structure id and source are verbatim for unmerged rows;
     merged rows carry the exact mean of their twins' raw PAMPA; nothing
     beyond the twins was dropped.

Run only the fast layers with ``pytest tests/test_generate_7sources_csv.py -m "not slow"``.
"""

import ast
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_paths import SPLIT_CSV

_PREPROCESSING_DIR = Path(__file__).resolve().parent.parent / "scripts" / "preprocessing"
sys.path.insert(0, str(_PREPROCESSING_DIR))
import generate_7sources_csv as gen  # noqa: E402

EXPECTED_ROWS_PER_SOURCE = {
    "2020_Townsend": 3086,
    "2021_Kelly": 1518,
    "2016_Furukawa": 670,
    "2018_Naylor": 54,
    "2015_Wang": 62,
    "2024_Faris": 234,
    "2022_Taechalertpaisarn": 50,
}
EXPECTED_MERGED_ROWS_PER_SOURCE = {
    "2016_Furukawa": 18,
    "2022_Taechalertpaisarn": 2,
    "2021_Kelly": 1,
}
CROSS_SOURCE_SUIS = {10, 25}
CROSS_SOURCE_SOURCES = {"2018_Naylor", "2015_Wang"}
SPLIT_COLUMNS = [f"strat_split_{k}" for k in range(gen.N_SPLITS)]
SPLIT_LABELS = {"train", "val", "test"}
TARGET_FRACTIONS = {"train": gen.TRAIN_FRAC, "val": gen.VAL_FRAC, "test": 1.0 - gen.TRAIN_FRAC - gen.VAL_FRAC}
OVERALL_FRACTION_TOL = 0.01   # 5426 rows: rounding per stratum moves the total by well under 1%
PER_SOURCE_FRACTION_TOL = 0.03  # the 50-peptide Taechalertpaisarn strata are ~12 rows each


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def seven_sources() -> pd.DataFrame:
    assert SPLIT_CSV.exists(), f"committed 7-source CSV missing: {SPLIT_CSV}"
    return pd.read_csv(SPLIT_CSV)


@pytest.fixture(scope="module")
def master() -> pd.DataFrame:
    """Raw CycPeptMPDB dump indexed by peptide id."""
    assert gen.MASTER_CSV.exists(), f"raw dump missing: {gen.MASTER_CSV}"
    return pd.read_csv(gen.MASTER_CSV, low_memory=False).set_index("ID")


def merged_twin_ids(dedup_note: str) -> list[int]:
    """Ids folded into a canonical row, parsed from ``merged_with=[...]; pampa_mean_of_n``."""
    assert dedup_note.startswith("merged_with="), dedup_note
    return [int(i) for i in ast.literal_eval(dedup_note.split("; ")[0].split("=", 1)[1])]


# ---------------------------------------------------------------------------
# 1. Regeneration: the script reproduces the committed file
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_generator_reproduces_committed_csv(tmp_path, monkeypatch):
    if not gen.MASTER_CSV.exists():
        pytest.skip(f"master table not available: {gen.MASTER_CSV}")
    monkeypatch.setattr(gen, "OUTPUT_CSV", tmp_path / "regenerated.csv")
    with contextlib.redirect_stdout(io.StringIO()):
        gen.main()
    assert gen.OUTPUT_CSV.read_bytes() == SPLIT_CSV.read_bytes(), (
        "regenerated CSV differs from the committed one; either the inputs changed or the "
        "script is no longer deterministic"
    )


def test_output_path_is_the_canonical_split_csv():
    assert gen.OUTPUT_CSV == SPLIT_CSV
    assert SPLIT_CSV.exists()


# ---------------------------------------------------------------------------
# 2. Policy on the committed CSV (manuscript Methods, "Dataset Curation")
# ---------------------------------------------------------------------------
def test_source_row_counts(seven_sources):
    assert seven_sources["Source"].value_counts().to_dict() == EXPECTED_ROWS_PER_SOURCE
    assert len(seven_sources) == sum(EXPECTED_ROWS_PER_SOURCE.values())


def test_no_structure_appears_twice_within_a_source(seven_sources):
    within = seven_sources.groupby(["Source", "Structurally_Unique_ID"]).size()
    assert (within == 1).all(), (
        f"within-source duplicates survived:\n{within[within > 1]}"
    )


def test_cross_source_duplicates_are_kept_tagged_and_forced_to_train(seven_sources):
    sources_per_sui = seven_sources.groupby("Structurally_Unique_ID")["Source"].nunique()
    shared = set(sources_per_sui[sources_per_sui > 1].index)
    assert shared == CROSS_SOURCE_SUIS

    rows = seven_sources[seven_sources["Structurally_Unique_ID"].isin(CROSS_SOURCE_SUIS)]
    assert set(rows["Source"]) == CROSS_SOURCE_SOURCES
    assert len(rows) == len(CROSS_SOURCE_SUIS) * len(CROSS_SOURCE_SOURCES), "each shared structure keeps one row per source"
    assert rows["dedup_note"].str.startswith("cross_source_dup_of=").all()
    assert rows["dedup_note"].str.endswith("; force_train").all()
    assert (rows[SPLIT_COLUMNS] == "train").all().all(), "cross-source twins must be in train in every split"


def test_merged_rows_are_within_source_twins(seven_sources):
    note = seven_sources["dedup_note"].fillna("")
    prefixes = {n.split("=", 1)[0] for n in note if n}
    assert prefixes == {"merged_with", "cross_source_dup_of"}

    merged = seven_sources[note.str.startswith("merged_with=")]
    assert merged["Source"].value_counts().to_dict() == EXPECTED_MERGED_ROWS_PER_SOURCE


def test_splits_assign_whole_structures_and_cover_every_row(seven_sources):
    for col in SPLIT_COLUMNS:
        assert seven_sources[col].notna().all(), f"{col} has unassigned rows"
        assert set(seven_sources[col]) <= SPLIT_LABELS, f"{col} has unexpected labels"
        labels_per_sui = seven_sources.groupby("Structurally_Unique_ID")[col].nunique()
        assert (labels_per_sui == 1).all(), (
            f"{col} splits a structure across folds:\n{labels_per_sui[labels_per_sui > 1]}"
        )


def test_split_fractions_are_80_10_10(seven_sources):
    for col in SPLIT_COLUMNS:
        overall = seven_sources[col].value_counts(normalize=True)
        for label, target in TARGET_FRACTIONS.items():
            assert abs(overall[label] - target) <= OVERALL_FRACTION_TOL, (col, label, overall[label])
        for source, group in seven_sources.groupby("Source"):
            per_source = group[col].value_counts(normalize=True)
            for label, target in TARGET_FRACTIONS.items():
                assert abs(per_source.get(label, 0.0) - target) <= PER_SOURCE_FRACTION_TOL, (
                    col, source, label, per_source.get(label, 0.0)
                )


def test_pampa_norm_is_clip_then_rescale(seven_sources):
    expected = np.clip(0.5 * seven_sources["PAMPA"].to_numpy() + 3.0, -1.0, 1.0)
    off = ~np.isclose(seven_sources["PAMPA_norm"].to_numpy(), expected, rtol=0, atol=1e-12)
    assert not off.any(), (
        f"PAMPA_norm is not clip(0.5 * PAMPA + 3) for ids {seven_sources.loc[off, 'CycPeptMPDB_ID'].tolist()[:10]}"
    )
    assert seven_sources["PAMPA_norm"].between(-1.0, 1.0).all()


# ---------------------------------------------------------------------------
# 3. Values against the raw dump
# ---------------------------------------------------------------------------
def test_unmerged_rows_carry_verbatim_master_values(seven_sources, master):
    unmerged = seven_sources[~seven_sources["dedup_note"].fillna("").str.startswith("merged_with=")]
    ref = master.loc[unmerged["CycPeptMPDB_ID"].to_numpy()]
    off = ~np.isclose(unmerged["PAMPA"].to_numpy(), ref["PAMPA"].to_numpy(), rtol=0, atol=1e-12)
    assert not off.any(), (
        f"PAMPA differs from the raw dump for ids {unmerged.loc[off, 'CycPeptMPDB_ID'].tolist()[:10]}"
    )
    for column in ("HELM", "Source", "Structurally_Unique_ID"):
        assert (unmerged[column].to_numpy() == ref[column].to_numpy()).all(), f"{column} edited relative to master"


def test_merged_rows_average_master_pampa_of_their_twins(seven_sources, master):
    kept_ids = set(seven_sources["CycPeptMPDB_ID"])
    merged = seven_sources[seven_sources["dedup_note"].fillna("").str.startswith("merged_with=")]
    for row in merged.itertuples(index=False):
        twins = merged_twin_ids(row.dedup_note)
        group_ids = [row.CycPeptMPDB_ID, *twins]
        assert row.CycPeptMPDB_ID == min(group_ids), "the lowest id must be the canonical row"
        assert not kept_ids.intersection(twins), f"folded twins {twins} still present as rows"

        twin_rows = master.loc[group_ids]
        assert twin_rows["Structurally_Unique_ID"].nunique() == 1, f"{group_ids} are not the same structure"
        assert twin_rows["Source"].nunique() == 1, f"{group_ids} span sources; only within-source twins are merged"
        assert row.dedup_note.endswith(f"pampa_mean_of_{len(group_ids)}")
        twin_mean = twin_rows["PAMPA"].mean()
        assert np.isclose(row.PAMPA, twin_mean, rtol=0, atol=1e-12), (
            f"id {row.CycPeptMPDB_ID}: PAMPA {row.PAMPA} is not the mean {twin_mean} of twins {group_ids}"
        )
        assert np.isclose(row.PAMPA_norm, gen.to_norm(twin_mean), rtol=0, atol=1e-12), (
            f"id {row.CycPeptMPDB_ID}: PAMPA_norm not recomputed from the twin mean"
        )


def test_faris_and_taechalertpaisarn_include_every_master_pampa_row(seven_sources, master):
    for source in ("2024_Faris", "2022_Taechalertpaisarn"):
        in_master = set(master.index[(master["Source"] == source) & master["PAMPA"].notna()])
        rows = seven_sources[seven_sources["Source"] == source]
        kept = set(rows["CycPeptMPDB_ID"])
        folded = {
            twin
            for note in rows["dedup_note"].fillna("")
            if note.startswith("merged_with=")
            for twin in merged_twin_ids(note)
        }
        assert kept.isdisjoint(folded)
        assert kept | folded == in_master, f"{source}: rows dropped or invented relative to master"


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [(-9.0, -1.0), (-8.0, -1.0), (-6.0, 0.0), (-4.0, 1.0), (-3.0, 1.0), (-7.0, -0.5)],
)
def test_to_norm_clamps_then_rescales(raw, expected):
    assert gen.to_norm(raw) == pytest.approx(expected)


def test_stratified_assign_is_seeded_and_rounds_per_stratum():
    suis = list(range(40))
    stratum_of = {sui: "A" if sui < 30 else "B" for sui in suis}

    first = gen.stratified_assign(suis, stratum_of.__getitem__, seed=3)
    again = gen.stratified_assign(suis, stratum_of.__getitem__, seed=3)
    assert first == again, "same seed must give the same assignment"
    assert set(first) == set(suis), "every structure is assigned"

    counts = pd.Series(first).groupby(pd.Series(stratum_of)).value_counts().to_dict()
    assert counts[("A", "train")] == 24 and counts[("A", "val")] == 3 and counts[("A", "test")] == 3
    assert counts[("B", "train")] == 8 and counts[("B", "val")] == 1 and counts[("B", "test")] == 1
