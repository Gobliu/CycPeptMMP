"""Tests for the clipped-edge filter in ``src.loaders.pair_dataset.load_edge_pools``.

The rule, as stated in the manuscript's Methods: an edge with a clipped
endpoint (``|PAMPA_norm| == 1`` on either side) is kept only if its observed
difference exceeds the noise threshold. Edges with neither endpoint clipped
are always kept. The synthetic graph below has one edge of every kind.
"""

import pathlib

import pandas as pd
import pytest
import torch

from src.loss.censored import delta_bound_direction
from src.loaders import clipped_endpoint_mask, edge_bucket, load_edge_pools

NOISE_THRESHOLD = 0.21

# pid -> PAMPA_norm. 3 and 5 sit at the floor, 6 and 7 at the ceiling, 8 just above the floor.
PAMPA = {1: 0.20, 2: 0.25, 3: -1.0, 4: -0.30, 5: -1.0, 6: 1.0, 7: 1.0, 8: -0.90}

# (id_i, id_j, survives the filter, reason)
EDGES = [
    (1, 2, True,  "neither clipped, gap 0.05: always kept, even inside the noise"),
    (3, 8, False, "floor vs near-floor interior, gap 0.10: inside the noise"),
    (3, 4, True,  "floor vs interior, gap 0.70: direction certain"),
    (2, 7, True,  "interior vs ceiling, gap 0.75: direction certain"),
    (3, 5, False, "both at the floor, gap 0: direction unknown"),
    (6, 7, False, "both at the ceiling, gap 0: direction unknown"),
    (6, 3, True,  "ceiling vs floor, gap 2: direction certain"),
    (3, 6, True,  "floor vs ceiling, gap 2: direction certain"),
]


def _edge_frame() -> pd.DataFrame:
    return pd.DataFrame([
        {"id_i": i, "id_j": j, "dis": 1, "pampa_i": PAMPA[i], "pampa_j": PAMPA[j], "pampa_diff": PAMPA[i] - PAMPA[j]}
        for i, j, _, _ in EDGES
    ])


@pytest.fixture
def toy_graph(tmp_path: pathlib.Path) -> tuple[pathlib.Path, dict]:
    """A one-source pair graph whose peptides are all in train, so every kept edge lands in R1."""
    pkl = tmp_path / "toy_pair_graph.pkl"
    _edge_frame().to_pickle(pkl)
    split_csv = tmp_path / "toy_split.csv"
    pd.DataFrame({
        "CycPeptMPDB_ID": list(PAMPA),
        "PAMPA_norm": list(PAMPA.values()),
        "strat_split_0": "train",
    }).to_csv(split_csv, index=False)
    return split_csv, {"toy": {"graph_pkl": str(pkl), "pair_dist_cutoff": 3}}


def _kept_pairs(edge_pools: dict[str, pd.DataFrame]) -> set[tuple[int, int]]:
    return {(int(i), int(j)) for pool in edge_pools.values() for i, j in zip(pool["id_i"], pool["id_j"])}


def test_filter_keeps_clipped_edges_only_above_the_noise_threshold(toy_graph):
    split_csv, sources = toy_graph
    edge_pools, _ = load_edge_pools(split_csv, sources, split_k=0, clamp_min_absdiff=NOISE_THRESHOLD)
    assert _kept_pairs(edge_pools) == {(i, j) for i, j, keep, _ in EDGES if keep}


def test_no_threshold_keeps_every_edge(toy_graph):
    split_csv, sources = toy_graph
    edge_pools, _ = load_edge_pools(split_csv, sources, split_k=0, clamp_min_absdiff=None)
    assert _kept_pairs(edge_pools) == {(i, j) for i, j, _, _ in EDGES}


def test_filter_removes_exactly_what_the_loss_guard_rejects(toy_graph):
    """Training relies on the filter: the mask function must reject the raw set and accept every kept edge."""
    split_csv, sources = toy_graph
    raw = _edge_frame()
    with pytest.raises(ValueError, match="same end"):
        delta_bound_direction(torch.tensor(raw["pampa_i"].values), torch.tensor(raw["pampa_j"].values))

    edge_pools, _ = load_edge_pools(split_csv, sources, split_k=0, clamp_min_absdiff=NOISE_THRESHOLD)
    kept = pd.concat(edge_pools.values(), ignore_index=True)
    upper, lower = delta_bound_direction(torch.tensor(kept["pampa_i"].values), torch.tensor(kept["pampa_j"].values))
    clipped = (kept["pampa_i"].abs() >= 1.0 - 1e-5) | (kept["pampa_j"].abs() >= 1.0 - 1e-5)
    assert (upper | lower).numpy().tolist() == clipped.tolist(), "every kept clipped edge gets a one-sided mask"
    assert not (upper & lower).any()


def test_clipped_edge_tolerance_absorbs_float_roundoff(tmp_path: pathlib.Path):
    """Test that float representations like 0.9999999999999999 and 1.0000000000000002 are treated as clipped."""
    pkl = tmp_path / "imprecise_pair_graph.pkl"
    # (10, 20): both endpoints at floor with float roundoff noise (gap 0 -> inside noise, must be dropped)
    # (10, 30): floor with float roundoff vs interior (gap 1.5 -> significant, must be kept)
    df = pd.DataFrame([
        {
            "id_i": 10, "id_j": 20, "dis": 1,
            "pampa_i": -0.9999999999999999, "pampa_j": -1.0000000000000002,
            "pampa_diff": 0.0,
        },
        {
            "id_i": 10, "id_j": 30, "dis": 1,
            "pampa_i": -0.9999999999999999, "pampa_j": 0.5,
            "pampa_diff": -1.5,
        }
    ])
    df.to_pickle(pkl)
    split_csv = tmp_path / "imprecise_split.csv"
    pd.DataFrame({
        "CycPeptMPDB_ID": [10, 20, 30],
        # The same float literals as the edge frame: the loader reads the labels
        # from here, so this is where the round-off under test has to live.
        "PAMPA_norm": [-0.9999999999999999, -1.0000000000000002, 0.5],
        "strat_split_0": "train",
    }).to_csv(split_csv, index=False)
    sources = {"imp": {"graph_pkl": str(pkl), "pair_dist_cutoff": 3}}

    edge_pools, _ = load_edge_pools(split_csv, sources, split_k=0, clamp_min_absdiff=0.21)
    r1 = edge_pools["R1"]
    assert len(r1) == 1
    assert int(r1.iloc[0]["id_i"]) == 10 and int(r1.iloc[0]["id_j"]) == 30

    # delta_bound_direction should recognize the clamped floor and assign upper bound
    upper, lower = delta_bound_direction(torch.tensor(r1["pampa_i"].values), torch.tensor(r1["pampa_j"].values))
    assert bool(upper[0]) is True
    assert bool(lower[0]) is False


# ---------------------------------------------------------------------------
# The shared definition of "clipped", and the evaluation bucket built on it
# ---------------------------------------------------------------------------
def test_clipped_endpoint_mask_marks_floor_and_ceiling_only():
    pids = sorted(PAMPA)
    mask = clipped_endpoint_mask(pd.Series([PAMPA[p] for p in pids]))
    assert mask.tolist() == [abs(PAMPA[p]) == 1.0 for p in pids]
    assert not mask[pids.index(8)]                     # -0.90 is near the floor, not on it


def test_edge_bucket_is_out_range_whenever_an_endpoint_is_clipped():
    """in_range = both endpoints measured; out_range = the gap is a bound on one side."""
    edges = _edge_frame()
    expected = [
        "out_range" if abs(PAMPA[i]) == 1.0 or abs(PAMPA[j]) == 1.0 else "in_range"
        for i, j, _, _ in EDGES
    ]
    assert edge_bucket(edges).tolist() == expected
    assert expected[0] == "in_range" and expected.count("in_range") == 1


def test_filter_and_bucket_agree_on_what_a_clipped_endpoint_is(toy_graph):
    """Every edge the filter keeps with a clipped endpoint is out_range, and no in_range edge was filtered."""
    split_csv, sources = toy_graph
    kept, _ = load_edge_pools(split_csv, sources, split_k=0, clamp_min_absdiff=NOISE_THRESHOLD)
    kept_edges = pd.concat(kept.values(), ignore_index=True)
    bucket = edge_bucket(kept_edges)
    clipped = clipped_endpoint_mask(kept_edges["pampa_i"]) | clipped_endpoint_mask(kept_edges["pampa_j"])
    assert (bucket.to_numpy() == "out_range").tolist() == clipped.tolist()

