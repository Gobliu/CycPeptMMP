"""Tests for the training datasets in ``src/loaders/``.

Pins the invariants that the Pair training batch layout depends on and that
nothing else checks:

  1. Node-uniform exposure -- every anchor peptide contributes exactly one edge
     per epoch, regardless of its degree.
  2. A/B orientation -- ``collate`` reads A from ``id_i`` and B from ``id_j``
     as stored, and ``delta_y == pampa_i - pampa_j``. Re-orienting an edge onto
     its anchor would invert the label on roughly half the edges, which the
     antisymmetric head absorbs by learning a flipped sign rather than by
     failing (see docs/refactor-review.md).
  3. Seeding -- ``seed_everything`` is the single knob: the loaders read it back
     through ``torch.initial_seed()``, so a run replays from the seed alone and
     the ``seed + epoch`` collision that would correlate independent seeds is
     gone. No test passes a seed directly, because no caller can.
  4. ``drop_last`` -- no trailing one-graph batch, which GIN-VN's virtual-node
     ``BatchNorm1d`` cannot process in train mode.
  5. All-pairs sampler -- a partner always shares the anchor's source and ring
     closure, same-end clipped pairs never reach a batch, and ``delta_y`` is
     computed for the orientation actually drawn.
"""

import collections
import pathlib

import pandas as pd
import pytest
import torch

import yaml

from src.config_validation import validate_config
from src.loaders import (
    AllPairsDataset,
    PeptideLoader,
    PeptideTable,
    EdgeUniformPairDataset,
    PairEdgeDataset,
    SinglePeptideDataset,
    build_all_pairs_dataloader,
    build_pair_dataloader,
    build_single_dataloader,
)
from src.utils import seed_everything

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _identity_collate(pids):
    """Stand-in for ``loader.collate``; keeps the pid order the batch was built in."""
    return list(pids)


@pytest.fixture
def hub_edges() -> pd.DataFrame:
    """One hub peptide of degree 10 plus two isolated low-degree pairs.

    The degree imbalance is the point: an edge-indexed sampler would draw the
    hub in ~10/12 of its items, an anchor-indexed one in 1/15.
    """
    rows = [(1, j) for j in range(2, 12)] + [(20, 21), (22, 23)]
    return pd.DataFrame({
        "id_i":       [a for a, _ in rows],
        "id_j":       [b for _, b in rows],
        "pampa_i":    [0.5] * len(rows),
        "pampa_j":    [0.1] * len(rows),
        "pampa_diff": [0.4] * len(rows),
    })


@pytest.fixture
def dummy_split_csv(tmp_path: pathlib.Path) -> pathlib.Path:
    csv_path = tmp_path / "dummy_split.csv"
    pd.DataFrame({
        "CycPeptMPDB_ID": [101, 102, 103, 104, 105, 106],
        "SMILES":         ["C", "CC", "CCC", "CCCC", "CCCCC", "CCCCCC"],
        "PAMPA_norm":     [-1.0, 0.2, 0.8, 0.4, 1.0, 0.0],
        "strat_split_0":  ["train"] * 4 + ["val", "test"],
    }).to_csv(csv_path, index=False)
    return csv_path


class _DictLoader(PeptideLoader):
    """Minimal concrete loader: collation just echoes the pid order."""

    def collate(self, pids):
        return {"pids": list(pids)}

    def to_device(self, batch, device):
        return batch


# ---------------------------------------------------------------------------
# 1. Node-uniform exposure
# ---------------------------------------------------------------------------
def test_pair_dataset_is_indexed_by_anchor_not_edge(hub_edges):
    dataset = PairEdgeDataset(hub_edges, _identity_collate)
    # 12 edges but 15 distinct peptides: length follows anchors, not edges.
    assert len(dataset) == 15
    assert sorted(dataset.anchors) == [1, *range(2, 12), 20, 21, 22, 23]


def test_pair_epoch_uses_every_anchor_exactly_once(hub_edges):
    dataset = PairEdgeDataset(hub_edges, _identity_collate)
    loader = build_pair_dataloader(hub_edges, _identity_collate, batch_size=5)

    n_items = sum(delta_y.numel() for _, _, _, delta_y, _, _ in loader)
    assert n_items == len(dataset), "one epoch must be one pass over the anchors"


def test_hub_peptide_does_not_dominate_anchor_slots(hub_edges):
    """The degree-10 hub gets one anchor slot, same as a degree-1 peptide."""
    dataset = PairEdgeDataset(hub_edges, _identity_collate)
    assert dataset.anchors.count(1) == 1
    assert dataset.anchors.count(20) == 1


# ---------------------------------------------------------------------------
# 1b. Edge-uniform exposure -- the ablation arm
# ---------------------------------------------------------------------------
def test_edge_uniform_keeps_the_anchor_epoch_length(hub_edges):
    """Length must stay the anchor count, not the edge count.

    Indexing by edge would give 12 here against 15, and on the real R1 pool
    ~205k against ~4.3k: a 47x change in steps per epoch, which would move the
    cosine schedule and the epoch-counted early-stopping patience along with
    the draw distribution. Then the run would no longer isolate the sampler.
    """
    node_uniform = PairEdgeDataset(hub_edges, _identity_collate)
    edge_uniform = EdgeUniformPairDataset(hub_edges, _identity_collate)
    assert len(edge_uniform) == len(node_uniform) == 15
    assert len(edge_uniform) != len(hub_edges)


def test_edge_uniform_draws_every_row_about_equally(hub_edges):
    """Draws are uniform over rows, so exposure follows degree."""
    torch.manual_seed(0)
    dataset = EdgeUniformPairDataset(hub_edges, _identity_collate)
    counts = collections.Counter(dataset[0] for _ in range(12_000))

    assert set(counts) == set(range(len(hub_edges))), "every edge must be reachable"
    # 12 rows, 12,000 draws -> 1,000 each; a wide band keeps this seed-robust.
    assert min(counts.values()) > 700 and max(counts.values()) < 1_300


def test_edge_uniform_ignores_the_anchor_index(hub_edges):
    """``i`` sets how many draws an epoch makes, not which edge each returns.

    Anchor 20 has exactly one incident edge, so node-uniform can only ever
    return that row for it; edge-uniform returns rows from the whole pool.
    """
    torch.manual_seed(0)
    node_uniform = PairEdgeDataset(hub_edges, _identity_collate)
    edge_uniform = EdgeUniformPairDataset(hub_edges, _identity_collate)
    i = node_uniform.anchors.index(20)

    assert {node_uniform[i] for _ in range(50)} == {10}
    assert len({edge_uniform[i] for _ in range(50)}) > 1


# ---------------------------------------------------------------------------
# 2. A/B orientation -- the silent-failure guard
# ---------------------------------------------------------------------------
def test_collate_preserves_stored_edge_orientation(hub_edges):
    dataset = PairEdgeDataset(hub_edges, _identity_collate)
    picked = [0, 1, 11]

    batch, idx_A, idx_B, _, _, _ = dataset.collate(picked)
    n = len(picked)
    # A peptides occupy [0, n); B peptides [n, 2n).
    assert batch[:n] == [int(hub_edges.id_i[k]) for k in picked]
    assert batch[n:] == [int(hub_edges.id_j[k]) for k in picked]
    assert idx_A.tolist() == [0, 1, 2]
    assert idx_B.tolist() == [3, 4, 5]


def test_delta_y_matches_the_stored_pampa_difference(hub_edges):
    dataset = PairEdgeDataset(hub_edges, _identity_collate)
    _, _, _, delta_y, pampa_i, pampa_j = dataset.collate([0, 1, 11])
    assert torch.allclose(delta_y, pampa_i - pampa_j)


def test_getitem_returns_an_edge_row_index_not_a_peptide_pair(hub_edges):
    """A pair would let the anchor define A, inverting delta_y half the time."""
    dataset = PairEdgeDataset(hub_edges, _identity_collate)
    for i in range(len(dataset)):
        row = dataset[i]
        assert isinstance(row, int)
        assert 0 <= row < len(hub_edges)
        # the anchor is an endpoint of the edge it selected, either side
        anchor = dataset.anchors[i]
        assert anchor in (int(hub_edges.id_i[row]), int(hub_edges.id_j[row]))


# ---------------------------------------------------------------------------
# 3. Seeding -- reproducible over a whole run, reshuffled between epochs
# ---------------------------------------------------------------------------
def _run(edges, seed, n_epochs=3):
    """Batch layout of ``n_epochs`` consecutive epochs, as one run would see them.

    ``seed_everything`` is the only place a seed is set, exactly as the training
    scripts do it -- the loader picks it up via ``torch.initial_seed()``. These
    tests would silently stop distinguishing seeds if that link ever broke.
    """
    seed_everything(seed)
    loader = build_pair_dataloader(edges, _identity_collate, batch_size=5)
    return [[tuple(batch) for batch, *_ in loader] for _ in range(n_epochs)]


def test_same_seed_replays_the_whole_run(hub_edges):
    assert _run(hub_edges, 0) == _run(hub_edges, 0)


def test_different_seeds_diverge(hub_edges):
    assert _run(hub_edges, 0) != _run(hub_edges, 1)


def test_consecutive_epochs_reshuffle(hub_edges):
    epochs = _run(hub_edges, 0, n_epochs=3)
    assert epochs[0] != epochs[1] != epochs[2]


def test_seeds_do_not_collide_by_one_epoch_offset(hub_edges):
    """A ``seed + epoch`` scheme would make seed=0 epoch=1 == seed=1 epoch=0."""
    assert _run(hub_edges, 0, n_epochs=2)[1] != _run(hub_edges, 1, n_epochs=2)[0]


def test_single_mode_run_is_reproducible(dummy_split_csv):
    loader = _DictLoader(PeptideTable(dummy_split_csv, split_k=0, target_col="PAMPA_norm"))

    def run(seed):
        seed_everything(seed)
        dl = build_single_dataloader(loader, loader.train_pids, batch_size=2)
        return [[tuple(b["pids"]) for b, _ in dl] for _ in range(3)]

    assert run(0) == run(0)
    assert run(0) != run(1)


# ---------------------------------------------------------------------------
# 4. drop_last -- no trailing one-graph batch
# ---------------------------------------------------------------------------
def test_pair_loader_drops_the_partial_batch(hub_edges):
    # 15 anchors at batch_size 4 -> 3 full batches, remainder of 3 dropped.
    loader = build_pair_dataloader(hub_edges, _identity_collate, batch_size=4)
    sizes = [delta_y.numel() for *_, delta_y, _, _ in loader]
    assert sizes == [4, 4, 4]


def test_single_loader_never_yields_a_one_item_batch(dummy_split_csv):
    """A lone peptide is one graph, which GIN-VN's virtual-node BatchNorm rejects."""
    loader = _DictLoader(PeptideTable(dummy_split_csv, split_k=0, target_col="PAMPA_norm"))
    # 4 train peptides at batch_size 3 would leave a remainder of exactly 1.
    dl = build_single_dataloader(loader, loader.train_pids, batch_size=3)
    sizes = [len(batch["pids"]) for batch, _ in dl]
    assert sizes == [3]
    assert 1 not in sizes


# ---------------------------------------------------------------------------
# 5. Single mode targets stay aligned with the shuffled ids
# ---------------------------------------------------------------------------
def test_single_dataset_targets_follow_the_shuffled_pids(dummy_split_csv):
    loader = _DictLoader(PeptideTable(dummy_split_csv, split_k=0, target_col="PAMPA_norm"))
    dl = build_single_dataloader(loader, loader.train_pids, batch_size=2)
    for batch, y in dl:
        assert torch.allclose(y, loader.y_tensor(batch["pids"]))


def test_single_dataset_rejects_an_empty_pool(dummy_split_csv):
    loader = _DictLoader(PeptideTable(dummy_split_csv, split_k=0, target_col="PAMPA_norm"))
    with pytest.raises(ValueError, match="empty pids"):
        SinglePeptideDataset(loader, [])


def test_pair_dataset_rejects_an_empty_pool():
    empty = pd.DataFrame(columns=["id_i", "id_j", "pampa_i", "pampa_j", "pampa_diff"])
    with pytest.raises(ValueError, match="empty training-pool"):
        PairEdgeDataset(empty, _identity_collate)


# ---------------------------------------------------------------------------
# 6. All-pairs sampler
# ---------------------------------------------------------------------------
def _helm(closure: str) -> str:
    return f"PEPTIDE1{{A.A.A.A.A.A}}$PEPTIDE1,PEPTIDE1,{closure}$$$"


@pytest.fixture
def all_pairs_peptides() -> pd.DataFrame:
    """Four groups that each exercise one partner rule.

    kelly / 6-ring   1, 2, 3, 4 -- 3 and 4 are both clipped at +1, so that
                                   pair has no direction and is dropped
    kelly / 7-ring   5, 6       -- 5 is clipped and |5 - 6| = 0.1 <= 0.21,
                                   so neither has a partner
    wang  / 6-ring   7, 8       -- same closure as group 1, other source
    """
    rows = [
        (1, "kelly", "1:R1-6:R2", 0.0),
        (2, "kelly", "1:R1-6:R2", 0.3),
        (3, "kelly", "1:R1-6:R2", 1.0),
        (4, "kelly", "1:R1-6:R2", 1.0),
        (5, "kelly", "1:R1-7:R2", -1.0),
        (6, "kelly", "1:R1-7:R2", -0.9),
        (7, "wang",  "1:R1-6:R2", 0.1),
        (8, "wang",  "1:R1-6:R2", 0.15),
    ]
    return pd.DataFrame({
        "CycPeptMPDB_ID": [r[0] for r in rows],
        "Source":         [r[1] for r in rows],
        "HELM":           [_helm(r[2]) for r in rows],
        "PAMPA_norm":     [r[3] for r in rows],
    })


_EXPECTED_PARTNERS = {
    1: {2, 3, 4},
    2: {1, 3, 4},
    3: {1, 2},
    4: {1, 2},
    7: {8},
    8: {7},
}


def _anchor_pids(dataset):
    return [int(dataset.pids[pos]) for pos in dataset.anchors]


def test_all_pairs_partners_follow_source_closure_and_clip_rules(all_pairs_peptides):
    dataset = AllPairsDataset(all_pairs_peptides, _identity_collate, clamp_min_absdiff=0.21)
    seen = {pid: set() for pid in _anchor_pids(dataset)}
    for _ in range(200):
        for i in range(len(dataset)):
            anchor, partner = dataset[i]
            seen[int(dataset.pids[anchor])].add(int(dataset.pids[partner]))
    assert seen == _EXPECTED_PARTNERS


def test_all_pairs_peptide_without_a_partner_is_not_an_anchor(all_pairs_peptides):
    dataset = AllPairsDataset(all_pairs_peptides, _identity_collate, clamp_min_absdiff=0.21)
    assert sorted(_anchor_pids(dataset)) == sorted(_EXPECTED_PARTNERS)


def test_all_pairs_epoch_uses_every_anchor_exactly_once(all_pairs_peptides):
    loader = build_all_pairs_dataloader(
        all_pairs_peptides, _identity_collate, batch_size=2, clamp_min_absdiff=0.21,
    )
    anchors_seen = []
    for pids, idx_A, *_ in loader:
        anchors_seen += [pids[k] for k in idx_A.tolist()]
    assert sorted(anchors_seen) == sorted(_EXPECTED_PARTNERS)


def test_all_pairs_delta_y_matches_the_drawn_orientation(all_pairs_peptides):
    pampa = dict(zip(all_pairs_peptides["CycPeptMPDB_ID"], all_pairs_peptides["PAMPA_norm"]))
    loader = build_all_pairs_dataloader(
        all_pairs_peptides, _identity_collate, batch_size=2, clamp_min_absdiff=0.21,
    )
    for pids, idx_A, idx_B, delta_y, pampa_i, pampa_j in loader:
        y_A = torch.tensor([pampa[pids[k]] for k in idx_A.tolist()], dtype=torch.float32)
        y_B = torch.tensor([pampa[pids[k]] for k in idx_B.tolist()], dtype=torch.float32)
        assert torch.equal(pampa_i, y_A)
        assert torch.equal(pampa_j, y_B)
        assert torch.allclose(delta_y, y_A - y_B)


def test_all_pairs_same_seed_replays_and_different_seeds_diverge(all_pairs_peptides):
    def run(seed):
        seed_everything(seed)
        loader = build_all_pairs_dataloader(
            all_pairs_peptides, _identity_collate, batch_size=2, clamp_min_absdiff=0.21,
        )
        return [[tuple(pids) for pids, *_ in loader] for _ in range(3)]

    assert run(0) == run(0)
    assert run(0) != run(1)


def test_all_pairs_rejects_a_pool_with_no_valid_pair(all_pairs_peptides):
    lone_group = all_pairs_peptides[all_pairs_peptides["CycPeptMPDB_ID"].isin([5, 6])]
    with pytest.raises(ValueError, match="no training peptide has a valid partner"):
        AllPairsDataset(lone_group, _identity_collate, clamp_min_absdiff=0.21)


def test_config_accepts_known_pair_samplings_only():
    cfg = yaml.safe_load((_REPO_ROOT / "config" / "train.yaml").read_text())
    for sampling in ("graph_edges", "all_pairs", None):
        cfg["data"]["pair_sampling"] = sampling
        validate_config(cfg)
    cfg["data"]["pair_sampling"] = "all_pair"
    with pytest.raises(ValueError, match="pair_sampling"):
        validate_config(cfg)
