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
"""

import pathlib

import pandas as pd
import pytest
import torch

from src.loaders import (
    PeptideLoader,
    PeptideTable,
    PairEdgeDataset,
    SinglePeptideDataset,
    build_pair_dataloader,
    build_single_dataloader,
)
from src.utils import seed_everything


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
