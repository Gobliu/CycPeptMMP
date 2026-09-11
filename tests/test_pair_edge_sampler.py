"""Tests for the clipped-edge filter in ``src.pair_edge_sampler.load_edge_pools``.

The rule, as stated in the manuscript's Methods: an edge with a clipped
endpoint (``|PAMPA_norm| == 1`` on either side) is kept only if its observed
difference exceeds the noise threshold. Edges with neither endpoint clipped
are always kept. The synthetic graph below has one edge of every kind.
"""

import pathlib

import pandas as pd
import pytest
import torch

from src.objectives.censored_mse import delta_bound_direction
from src.pair_edge_sampler import load_edge_pools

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
    pd.DataFrame({"CycPeptMPDB_ID": list(PAMPA), "strat_split_0": "train"}).to_csv(split_csv, index=False)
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
    clipped = (kept["pampa_i"].abs() == 1.0) | (kept["pampa_j"].abs() == 1.0)
    assert (upper | lower).numpy().tolist() == clipped.tolist(), "every kept clipped edge gets a one-sided mask"
    assert not (upper & lower).any()
