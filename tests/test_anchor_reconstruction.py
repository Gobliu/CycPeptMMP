"""Tests for src/metrics/anchor_reconstruction.py.

The three mistakes this module exists to prevent, one test each: reading only the
orientation an edge happens to be stored in, taking a fixed column as the query
regardless of role, and scoring a censored peptide against its bound.
"""

import numpy as np
import pandas as pd
import pytest

from src.metrics import reconstruct_from_anchors

# pid -> (PAMPA_norm, role). 1 and 2 are anchors, 3 is the query, 4 sits at the
# assay floor, 5 is a validation peptide that R2_test must never reconstruct.
PEPTIDES = {
    1: (0.10, "train"),
    2: (0.20, "train"),
    3: (0.40, "test"),
    4: (-1.00, "test"),
    5: (0.30, "val"),
}

# Both orientations of the same query: (3, 1) stores the query as id_i, (2, 3)
# stores it as id_j. A reader of one column alone sees one of the two.
EDGES = pd.DataFrame({
    "regime":       ["R2_test", "R2_test", "R2_test", "R2_val"],
    "id_i":         [3,          2,         4,         5],
    "id_j":         [1,          3,         1,         1],
    "delta_y_pred": [0.35,      -0.15,     -1.00,      0.25],
})


@pytest.fixture
def peptides() -> pd.DataFrame:
    return pd.DataFrame({
        "CycPeptMPDB_ID": list(PEPTIDES),
        "PAMPA_norm":     [v[0] for v in PEPTIDES.values()],
        "Source":         "toy",
        "strat_split_0":  [v[1] for v in PEPTIDES.values()],
    })


def test_both_stored_orientations_count_as_anchors(peptides):
    """Query 3 has one anchor on each side, so it must come back with two."""
    out = reconstruct_from_anchors(EDGES, peptides, 0).set_index("pid")
    assert out.loc[3, "n_anchors"] == 2
    # 0.10 + 0.35 = 0.45 from the (3, 1) row; 0.20 - (-0.15) = 0.35 from (2, 3).
    assert out.loc[3, "y_pred"] == pytest.approx(0.40)
    # sigma is the standard error of the mean over the two anchors.
    assert out.loc[3, "sigma"] == pytest.approx(np.std([0.45, 0.35], ddof=1) / np.sqrt(2))


def test_a_training_peptide_is_never_reconstructed_as_a_query(peptides):
    """Taking a fixed column as the query would make peptides 1 and 2 queries."""
    out = reconstruct_from_anchors(EDGES, peptides, 0)
    assert set(out["pid"]) == {3}, "only the in-range test peptide has a reconstruction"


def test_censored_peptides_are_excluded_by_default_and_optional(peptides):
    """Peptide 4 sits at the floor: its value is a bound, so it is not scored."""
    assert 4 not in set(reconstruct_from_anchors(EDGES, peptides, 0)["pid"])
    kept = reconstruct_from_anchors(EDGES, peptides, 0, in_range_only=False).set_index("pid")
    assert kept.loc[4, "n_anchors"] == 1
    assert kept.loc[4, "y_pred"] == pytest.approx(-0.90)   # 0.10 + (-1.00)


def test_the_validation_regime_uses_validation_queries(peptides):
    out = reconstruct_from_anchors(EDGES, peptides, 0, regime="R2_val").set_index("pid")
    assert list(out.index) == [5]
    assert out.loc[5, "y_pred"] == pytest.approx(0.35)     # 0.10 + 0.25


def test_an_unanchored_regime_is_refused(peptides):
    with pytest.raises(ValueError, match="R3 has no measured anchor"):
        reconstruct_from_anchors(EDGES, peptides, 0, regime="R3_test")


def test_an_endpoint_missing_from_the_peptide_table_raises(peptides):
    stray = pd.concat([EDGES, pd.DataFrame({
        "regime": ["R2_test"], "id_i": [99], "id_j": [1], "delta_y_pred": [0.0],
    })], ignore_index=True)
    with pytest.raises(KeyError, match="absent from the peptide table"):
        reconstruct_from_anchors(stray, peptides, 0)
