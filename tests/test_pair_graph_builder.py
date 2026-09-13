"""Tests for ``scripts/preprocessing/pair_graph_builder.py``.

Verifies:
  1. ``is_head_to_tail`` topology recognition.
  2. ``ring_pair_dis`` circular rotation alignment and tie-breaking.
  3. Lariats, capped peptides and bridge-anchored rings do not undergo rotation.
  4. Real Wang source edge recovery (4 rotated edges, 173 total edges).
  5. Schema consistency (``EDGE_COLUMNS`` includes ``rotation``).
  6. Faris's ``Mono115`` bridge (``anchors_ring=True``) blocks a rotation that
     would otherwise score a topology change as a two-residue edit.
"""

import sys
from pathlib import Path

_PREPROCESSING_DIR = Path(__file__).resolve().parent.parent / "scripts" / "preprocessing"
sys.path.insert(0, str(_PREPROCESSING_DIR))

import build_pair_graphs as bpg  # noqa: E402
from pair_graph_builder import (  # noqa: E402
    EDGE_COLUMNS,
    Residue,
    build_pair_graph,
    is_head_to_tail,
    load_source_peptides,
    ring_pair_dis,
)
from src.data_paths import SPLIT_CSV


# ---------------------------------------------------------------------------
# 1. Topology detection
# ---------------------------------------------------------------------------
def test_is_head_to_tail_plain_rings():
    std_aa = Residue("alpha_aa", "methyl", "L", False)
    # Plain head-to-tail rings
    assert is_head_to_tail("1:R1-6:R2", [std_aa] * 6) is True
    assert is_head_to_tail("1:R1-7:R2", [std_aa] * 7) is True
    assert is_head_to_tail("1:R1-9:R2", [std_aa] * 9) is True
    # Length mismatch
    assert is_head_to_tail("1:R1-6:R2", [std_aa] * 7) is False
    # Kelly lariats (HELM closure involves R3 sidechain)
    assert is_head_to_tail("2:R3-10:R2", [std_aa] * 10) is False
    assert is_head_to_tail("3:R3-10:R2", [std_aa] * 10) is False


def test_is_head_to_tail_rejects_anchoring_residues():
    std_aa = Residue("alpha_aa", "methyl", "L", False)
    capping = Residue("capping", "n_acetyl", None, None)
    bridge = Residue("alpha_aa", "cys_thioether_bridge", "L", True, anchors_ring=True)

    # Even if HELM says 1:R1-10:R2, a capping group anchors numbering -> False
    seq_capped = [capping] + [std_aa] * 9
    assert is_head_to_tail("1:R1-10:R2", seq_capped) is False

    # Even if HELM says 1:R1-9:R2 (like Faris in CycPeptMPDB), a bridge unit anchors numbering -> False
    seq_bridged = [std_aa] * 8 + [bridge]
    assert is_head_to_tail("1:R1-9:R2", seq_bridged) is False


# ---------------------------------------------------------------------------
# 2. Ring rotation distance
# ---------------------------------------------------------------------------
def test_ring_pair_dis_finds_optimal_rotation():
    gly = Residue("alpha_aa", "none", None, False)
    ala = Residue("alpha_aa", "methyl", "L", False)
    val = Residue("alpha_aa", "isopropyl", "L", False)
    leu = Residue("alpha_aa", "isobutyl", "L", False)

    tokens_A = ["G", "A", "V", "L"]
    seq_A = [gly, ala, val, leu]

    tokens_B = ["L", "G", "A", "V"]
    seq_B = [leu, gly, ala, val]

    total, rot, breakdown = ring_pair_dis(tokens_A, tokens_B, seq_A, seq_B, head_to_tail=True)
    assert total == 0
    assert rot == 1
    assert breakdown == []

    total_lariat, rot_lariat, breakdown_lariat = ring_pair_dis(
        tokens_A, tokens_B, seq_A, seq_B, head_to_tail=False
    )
    assert total_lariat == 4
    assert rot_lariat == 0
    assert len(breakdown_lariat) == 4


def test_ring_pair_dis_tie_breaks_to_smallest_rotation():
    gly = Residue("alpha_aa", "none", None, False)
    ala = Residue("alpha_aa", "methyl", "L", False)
    tokens = ["G", "A", "G", "A"]
    seq = [gly, ala, gly, ala]

    total, rot, breakdown = ring_pair_dis(tokens, tokens, seq, seq, head_to_tail=True)
    assert total == 0
    assert rot == 0
    assert breakdown == []


# ---------------------------------------------------------------------------
# 3. Real Wang source validation
# ---------------------------------------------------------------------------
def test_wang_pair_graph_rotation_edges():
    assert SPLIT_CSV.exists(), f"missing {SPLIT_CSV}"
    spec = bpg.SPECS["wang"]
    peptides, prov = load_source_peptides(SPLIT_CSV, spec.source_label)
    assert len(peptides) == 62

    df_edges, log = build_pair_graph(spec, peptides, prov)
    assert len(df_edges) == 173, "Wang must produce exactly 173 edges (169 unrotated + 4 rotated)"

    assert list(df_edges.columns) == list(EDGE_COLUMNS)
    assert "rotation" in df_edges.columns

    rotated = df_edges[df_edges["rotation"] != 0].copy()
    assert len(rotated) == 4

    expected_rotated = {
        (1096, 1099): (3, 4),
        (1096, 1097): (2, 3),
        (1066, 1068): (3, 1),
        (1046, 1066): (3, 5),
    }

    found = {}
    for _, r in rotated.iterrows():
        pair = (min(r.id_i, r.id_j), max(r.id_i, r.id_j))
        found[pair] = (r.dis, r.rotation)

    assert found == expected_rotated, f"rotated edges mismatch: {found} vs {expected_rotated}"

    clear_pair = rotated[(rotated["id_i"] == 1097) & (rotated["id_j"] == 1096)].iloc[0]
    assert clear_pair.dis == 2
    assert clear_pair.rotation == 3
    assert len(clear_pair.events) == 2
    assert clear_pair.events == [
        {"pos": 3, "axes": ["side_chain"], "from_token": "V", "to_token": "P"},
        {"pos": 4, "axes": ["side_chain"], "from_token": "I", "to_token": "F"},
    ]


# ---------------------------------------------------------------------------
# 4. Faris anchored thioether bridge validation
# ---------------------------------------------------------------------------
def test_faris_bridge_prevents_rotation():
    faris_spec = bpg.SPECS["faris"]
    table = faris_spec.monomer_table
    toks_A = ["L", "dL", "L", "dL", "L", "dL", "L", "meA", "Mono115"]
    toks_B = ["meA", "L", "dL", "L", "dL", "L", "dL", "L", "Mono115"]
    seq_A = [table[t] for t in toks_A]
    seq_B = [table[t] for t in toks_B]

    # Mono115's cys_thioether_bridge causes is_head_to_tail to return False
    assert is_head_to_tail("1:R1-9:R2", seq_A) is False

    # With rotation allowed, it would spuriously score dis=2 under rotation=1:
    dis_rot, rot, _ = ring_pair_dis(toks_A, toks_B, seq_A, seq_B, head_to_tail=True)
    assert dis_rot == 2 and rot == 1

    # With rotation disabled (honoring the bridge anchor), positional distance is 10:
    dis_fixed, rot_fixed, _ = ring_pair_dis(toks_A, toks_B, seq_A, seq_B, head_to_tail=False)
    assert dis_fixed == 10 and rot_fixed == 0

