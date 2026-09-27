"""Pair edge pools + the Pair-mode training dataset.

Featurization-agnostic — works with either ``src.loaders.chemprop_loader``
or ``src.loaders.pyg_loader`` because the dataset takes a
``collate_fn(pids) -> batch`` callable rather than knowing about the
underlying featurization.

Public surface
--------------
* ``REGIMES`` — tuple of the 5 regime labels.
* ``load_edge_pools(split_csv, sources, split_k)`` — read pair-graph
  PKLs, bucket edges by regime, return ``(edge_pools, peptide_source)``.
* ``clipped_endpoint_mask(pampa)`` / ``edge_bucket(edges)`` — the one
  definition of a clipped endpoint (``|PAMPA_norm| >= 1 - 1e-5``) and the
  ``in_range`` / ``out_range`` edge label built on it, shared by the edge
  filter in ``load_edge_pools`` and by the evaluation scripts.
* ``collate_edges(loader, rows)`` — featurize a slice of edges into one
  combined batch + A/B index tensors (the eval-side counterpart of the
  training batch layout).
* ``PairEdgeDataset(edges, collate_fn)`` — map-style over *anchor
  peptides*; each item is one edge drawn uniformly from that anchor's
  neighbours.
* ``EdgeUniformPairDataset(edges, collate_fn)`` — same length, but each
  item is one edge drawn uniformly from the whole pool, so exposure
  follows degree. The ablation arm for ``data.pair_sampling:
  edge_uniform``.
* ``build_pair_dataloader(...)`` / ``build_edge_uniform_dataloader(...)``
  — either dataset wired to a ``DataLoader``.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Callable, List, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Regime classification
# ---------------------------------------------------------------------------
# (role_i, role_j) -> regime label, or None for dropped (val<->test cross).
_REGIME = {
    ("train", "train"): "R1",
    ("train", "val"):   "R2_val",
    ("val",   "train"): "R2_val",
    ("train", "test"):  "R2_test",
    ("test",  "train"): "R2_test",
    ("val",   "val"):   "R3_val",
    ("test",  "test"):  "R3_test",
    ("val",   "test"):  None,
    ("test",  "val"):   None,
}

REGIMES = ("R1", "R2_val", "R2_test", "R3_val", "R3_test")

# A normalized PAMPA value at the assay floor or ceiling. The tolerance absorbs
# float round-off in the stored value (see test_clipped_edge_tolerance_absorbs_
# float_roundoff). src/loss/censored.py carries the same two numbers for the
# torch side of the censored loss.
CLAMP_VAL = 1.0
CLAMP_ATOL = 1e-5
BUCKETS = ("in_range", "out_range")


# ---------------------------------------------------------------------------
# Source validation + per-source filtering (shared by both featurizations)
# ---------------------------------------------------------------------------
# Largest pair distance a graph can hold: the longest peptide in the benchmark
# is 10 residues, so every position can differ at most 10 times.
MUTATION_DISTANCES = range(1, 11)


def _validate_sources(sources: dict[str, dict]) -> None:
    if not sources:
        raise ValueError(
            "`sources` must be a non-empty dict of "
            "{source_name: {graph_pkl, pair_dist_cutoff}}"
        )
    for name, cfg in sources.items():
        if not isinstance(cfg, dict):
            raise ValueError(
                f"sources[{name!r}] must be a dict, got {type(cfg).__name__}"
            )
        for key in ("graph_pkl", "pair_dist_cutoff"):
            if key not in cfg:
                raise ValueError(f"sources[{name!r}] missing required key {key!r}")
        cutoff = cfg["pair_dist_cutoff"]
        if cutoff not in MUTATION_DISTANCES:
            raise ValueError(
                f"sources[{name!r}].pair_dist_cutoff must be in "
                f"{min(MUTATION_DISTANCES)}..{max(MUTATION_DISTANCES)}; got {cutoff}"
            )


def _load_and_filter_source(
    src_name: str, graph_pkl: Path, pair_dist_cutoff: int,
) -> pd.DataFrame:
    """Read one source's pair-graph PKL, filter to ``dis <= cutoff``, tag
    with ``source`` column."""
    edges = pd.read_pickle(graph_pkl)
    if "dis" not in edges.columns:
        raise KeyError(
            f"source {src_name}: pair_graph PKL missing 'dis' column "
            f"(has {list(edges.columns)})"
        )
    n_before = len(edges)
    edges = edges[edges["dis"] <= pair_dist_cutoff].reset_index(drop=True)
    edges["source"] = src_name
    logging.info(
        "  source %s: pair_dist_cutoff=%d -> %d edges (dropped %d with dis > %d)",
        src_name, pair_dist_cutoff, len(edges), n_before - len(edges), pair_dist_cutoff,
    )
    return edges


# ---------------------------------------------------------------------------
# Pair-graph peptide-id union — used by Single loaders to filter the training
# peptide pool to those that participate in some Pair pair, so Single and
# Pair see the same peptide universe.
# ---------------------------------------------------------------------------
def load_pair_graph_pids(
    sources: dict[str, dict],
    repo_root: Path,
) -> set[int]:
    """Union of peptide IDs across the configured pair-graph PKLs.

    Ignores ``pair_dist_cutoff`` — every peptide that appears in any edge
    (at any distance) counts. The returned set is intended as a filter
    over a per-peptide DataFrame (Single-side) or as ``featurized_pids`` (Pair-side).
    """
    pids: set[int] = set()
    for name, cfg in sources.items():
        graph_pkl = Path(cfg["graph_pkl"])
        if not graph_pkl.is_absolute():
            graph_pkl = repo_root / graph_pkl
        edges = pd.read_pickle(graph_pkl)
        pids.update(int(p) for p in edges["id_i"])
        pids.update(int(p) for p in edges["id_j"])
    logging.info(
        "load_pair_graph_pids: %d unique peptide IDs across %d sources",
        len(pids), len(sources),
    )
    return pids


# ---------------------------------------------------------------------------
# Edge-pool loader — read PKLs + bucket by regime
# ---------------------------------------------------------------------------
def load_edge_pools(
    split_csv: Path,
    sources: dict[str, dict],
    split_k: int,
    featurized_pids: set[int] | None = None,
    clamp_min_absdiff: float | None = None,
    held_out_source: str | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[int, str]]:
    """Load multi-source pair-graph PKLs + bucket edges by regime.

    Args:
        split_csv: per-peptide table with ``CycPeptMPDB_ID``, ``PAMPA_norm``
                   and ``strat_split_<k>`` columns. It is the authority for
                   the labels: ``pampa_i`` / ``pampa_j`` / ``pampa_diff`` are
                   recomputed from it, overwriting the graph pickle's copy.
        sources:   {source_name: {graph_pkl, pair_dist_cutoff}}.
        split_k:   which ``strat_split_<k>`` column to use, k in 0..9.
        featurized_pids: optional set of pids present in the loader's peptide
                    table. Edges incident to a pid NOT in this set are dropped
                    before regime bucketing.
        clamp_min_absdiff: optional clipped-edge filter. ``None`` = no filter.
                    When set, an edge with a clipped endpoint (``|PAMPA_norm| == 1``
                    on either side) is kept only if ``|pampa_diff| > clamp_min_absdiff``;
                    edges with neither endpoint clipped are always kept. This drops
                    same-end pairs (observed difference 0, direction unknown) and
                    clipped pairs whose difference sits inside measurement noise,
                    and keeps opposite-end pairs (difference 2, direction certain).
        held_out_source: optional library to hold out. When set, roles are
                    remapped by ``held_out_roles``: that library becomes test
                    and every other peptide is train or val.

    Returns:
        edge_pools     : {regime -> edge DataFrame} for the 5 usable regimes.
        peptide_source : {pid -> source name} populated from edge endpoints.
    """
    if not 0 <= split_k <= 9:
        raise ValueError(f"split_k must be in 0..9, got {split_k}")
    _validate_sources(sources)

    peptides = pd.read_csv(split_csv)
    role_col = f"strat_split_{split_k}"
    if role_col not in peptides.columns:
        raise KeyError(f"split csv missing column {role_col!r}")
    if held_out_source is not None:
        from src.loaders.peptide_table import held_out_roles
        peptides[role_col] = held_out_roles(peptides, role_col, held_out_source)
    roles: dict[int, str] = dict(
        zip(peptides["CycPeptMPDB_ID"].astype(int), peptides[role_col])
    )
    bad_roles = set(roles.values()) - {"train", "val", "test"}
    if bad_roles:
        raise ValueError(f"unexpected role values in {role_col}: {bad_roles}")

    logging.info("load_edge_pools: loading %d source(s)...", len(sources))
    edge_frames = [
        _load_and_filter_source(name, Path(cfg["graph_pkl"]), cfg["pair_dist_cutoff"])
        for name, cfg in sources.items()
    ]
    edges = pd.concat(edge_frames, ignore_index=True, sort=False)
    logging.info("  combined edges across sources: %d", len(edges))

    # Drop edges incident to a peptide missing from the featurizer.
    if featurized_pids is not None:
        n_before = len(edges)
        keep = edges["id_i"].astype(int).isin(featurized_pids) & edges["id_j"].astype(int).isin(featurized_pids)
        edges = edges[keep].reset_index(drop=True)
        n_dropped_missing = n_before - len(edges)
        if n_dropped_missing:
            logging.info(
                "load_edge_pools: dropped %d edges incident to missing pids",
                n_dropped_missing,
            )

    # Labels come from the peptide table, never from the graph pickle. The
    # builder stores pampa_i / pampa_j / pampa_diff beside the topology, so the
    # same measurement lives in two files and they can silently disagree: a
    # recurated or deliberately offset CSV leaves the pickle's copy stale, and
    # pair mode would then train, early-stop and be scored on the old numbers
    # while single mode used the new ones. Refreshing here makes the CSV the one
    # source of truth for every consumer of ``edge_pools`` -- training,
    # validation, inference and main_perf.py -- and it runs BEFORE the clipped
    # edge filter below, which reads these same columns.
    edges = _refresh_pampa_from_table(edges, peptides)

    # Clipped-edge filter (opt-in; see clamp_min_absdiff in the docstring).
    # An edge touching a clipped endpoint is kept only when its observed
    # difference clears the noise threshold. Requires pampa_i / pampa_j /
    # pampa_diff columns (present in every pair-graph pkl).
    if clamp_min_absdiff is not None:
        clipped = pd.Series(
            clipped_endpoint_mask(edges["pampa_i"]) | clipped_endpoint_mask(edges["pampa_j"]),
            index=edges.index,
        )
        significant = edges["pampa_diff"].astype(float).abs() > clamp_min_absdiff
        keep = ~clipped | significant
        logging.info(
            "load_edge_pools: clamp_min_absdiff=%.3f -> keep %d/%d edges "
            "(drop %d clipped edges with |pampa_diff| <= threshold; keep %d clipped edges above it)",
            clamp_min_absdiff, int(keep.sum()), len(edges),
            int((clipped & ~significant).sum()), int((clipped & significant).sum()),
        )
        edges = edges[keep].reset_index(drop=True)

    regimes_per_edge: list[str | None] = []
    for u, v in zip(edges["id_i"], edges["id_j"]):
        u_int, v_int = int(u), int(v)
        if u_int not in roles or v_int not in roles:
            raise KeyError(f"edge ({u}, {v}) has endpoint not in peptide table")
        regimes_per_edge.append(_REGIME[(roles[u_int], roles[v_int])])
    edges = edges.assign(regime=regimes_per_edge)

    edge_pools: dict[str, pd.DataFrame] = {
        r: edges[edges.regime == r].reset_index(drop=True) for r in REGIMES
    }
    n_dropped = edges.regime.isna().sum()

    # Per-peptide source membership (each peptide belongs to exactly one
    # source since pair edges are built within-source).
    peptide_source: dict[int, str] = {}
    for src_name, id_i, id_j in zip(edges["source"], edges["id_i"], edges["id_j"]):
        peptide_source.setdefault(int(id_i), src_name)
        peptide_source.setdefault(int(id_j), src_name)

    logging.info(
        "load_edge_pools split=%d: %s; dropped (val<->test): %d",
        split_k,
        {r: len(p) for r, p in edge_pools.items()},
        int(n_dropped),
    )
    return edge_pools, peptide_source


def _refresh_pampa_from_table(edges: pd.DataFrame, peptides: pd.DataFrame) -> pd.DataFrame:
    """Recompute ``pampa_i`` / ``pampa_j`` / ``pampa_diff`` from the peptide table.

    The pair-graph pickle carries whatever values its build saw. Those are right
    only while the CSV has not moved since, so they are overwritten rather than
    trusted. The count of endpoints that changed is logged: 0 for the canonical
    table, non-zero for a deliberately altered one, which is the case this
    exists for. Not an error either way -- an offset table is a legitimate
    experiment, and the log is what records that the override happened.

    Raises:
        KeyError: ``PAMPA_norm`` is missing from the table, or an edge endpoint
            is absent from it, which would otherwise become a NaN label.
    """
    if "PAMPA_norm" not in peptides.columns:
        raise KeyError(
            "split csv missing column 'PAMPA_norm'; pair edge labels are read from it"
        )
    y = dict(zip(
        peptides["CycPeptMPDB_ID"].astype(int),
        peptides["PAMPA_norm"].astype(float),
    ))

    ids_i = edges["id_i"].astype(int)
    ids_j = edges["id_j"].astype(int)
    missing = sorted((set(ids_i) | set(ids_j)) - set(y))
    if missing:
        raise KeyError(
            f"{len(missing)} edge endpoint(s) have no PAMPA_norm in the peptide "
            f"table, e.g. {missing[:5]}"
        )

    pampa_i = ids_i.map(y).to_numpy(dtype=float)
    pampa_j = ids_j.map(y).to_numpy(dtype=float)
    n_moved = int(
        (pampa_i != edges["pampa_i"].to_numpy(dtype=float)).sum()
        + (pampa_j != edges["pampa_j"].to_numpy(dtype=float)).sum()
    )
    logging.info(
        "load_edge_pools: PAMPA labels taken from the peptide table; "
        "%d of %d edge endpoints differ from the graph pickle's stored copy",
        n_moved, 2 * len(edges),
    )
    return edges.assign(pampa_i=pampa_i, pampa_j=pampa_j, pampa_diff=pampa_i - pampa_j)


# ---------------------------------------------------------------------------
# Clipped endpoints: one definition for the filter above and for evaluation
# ---------------------------------------------------------------------------
def clipped_endpoint_mask(pampa) -> np.ndarray:
    """True where a normalized PAMPA value sits at the assay floor or ceiling.

    ``|PAMPA_norm| >= CLAMP_VAL - CLAMP_ATOL``. Accepts a Series or array and
    returns a plain boolean array of the same length.
    """
    return np.abs(np.asarray(pampa, dtype=float)) >= (CLAMP_VAL - CLAMP_ATOL)


def edge_bucket(edges: pd.DataFrame) -> pd.Series:
    """Label each edge ``in_range`` or ``out_range`` by its endpoints.

    ``in_range``: neither endpoint clipped, so ``pampa_diff`` is a measured
    gap and every metric applies. ``out_range``: at least one endpoint
    clipped, so ``pampa_diff`` is a one-sided bound on the true gap; only
    direction and bound-consistent metrics apply. Same-end both-clipped edges
    have no direction at all and are removed by ``clamp_min_absdiff`` before
    any consumer of this label sees them; opposite-end both-clipped edges are
    ``out_range`` like any other bounded edge.
    """
    clipped = clipped_endpoint_mask(edges["pampa_i"]) | clipped_endpoint_mask(edges["pampa_j"])
    return pd.Series(np.where(clipped, "out_range", "in_range"), index=edges.index, name="bucket")


# ---------------------------------------------------------------------------
# Eval-side edge collation (the training batch layout, without the sampling)
# ---------------------------------------------------------------------------
def collate_edges(loader, rows) -> tuple[object, torch.Tensor, torch.Tensor]:
    """Featurize a slice of edges into one combined batch + A/B index tensors.

    ``rows`` is a DataFrame slice with ``id_i`` / ``id_j``. A peptides are
    packed at positions ``[0, n)`` and B peptides at ``[n, 2n)`` so the
    backbone runs once over all 2n peptides and the head picks A vs B via
    the returned index tensors — the same layout ``PairEdgeDataset.collate``
    builds, minus the sampling. Used by every eval and inference path.
    """
    pids = [int(p) for p in rows["id_i"]] + [int(p) for p in rows["id_j"]]
    n = len(rows)
    return (
        loader.collate(pids),
        torch.arange(0, n, dtype=torch.long),
        torch.arange(n, 2 * n, dtype=torch.long),
    )


# ---------------------------------------------------------------------------
# Pair training dataset (anchor-indexed; node-uniform exposure)
# ---------------------------------------------------------------------------
class PairEdgeDataset(Dataset):
    """One item = one *anchor peptide*, mapped to one of its incident edges.

    Indexing by anchor rather than by edge is what balances peptide exposure.
    A peptide with 200 neighbours and one with 2 each contribute exactly one
    edge per epoch, so the backbone sees them equally often despite the degree
    imbalance across sources. An epoch is therefore one pass over the R1-pool
    peptides, matching the Single-mode convention. Each peptide is visited
    once as an anchor and ~1 more time as the partner of someone else's
    anchor, giving ~2 backbone exposures per epoch.

    ``__getitem__`` returns the edge's **row index**, never an
    ``(anchor, partner)`` pair. ``collate`` reads A from ``id_i`` and B from
    ``id_j``, and ``delta_y`` is ``pampa_diff = pampa_i - pampa_j``.
    Re-orienting an edge so the anchor always landed in A would invert
    ``delta_y``'s sign on every edge whose anchor is ``id_j`` — and because
    the head is antisymmetric, training would absorb that by learning a
    flipped sign rather than by failing.

    The featurization step is fully decoupled: ``collate_fn`` is any callable
    taking a list of pids and returning a batch (chemprop ``BatchMolGraph`` or
    PyG ``Batch``), so the same class serves both backends.

    Reproducibility holds over a whole run: ``seed`` fixes this dataset's edge
    draws and the ``DataLoader``'s generator fixes the anchor order, so a run
    started from the same seed replays batch for batch. Both streams advance
    continuously rather than being indexed by epoch, which is enough because
    training always starts at epoch 0 -- ``load_checkpoint`` is only used by the
    inference scripts. Adding mid-training resume would mean reseeding *both*
    this RNG and the ``DataLoader`` generator per epoch; reseeding one alone
    silently produces a third, untested ordering.
    """

    def __init__(
        self,
        edges: pd.DataFrame,
        collate_fn: Callable[[List[int]], object],
    ) -> None:
        if len(edges) == 0:
            raise ValueError("PairEdgeDataset: empty training-pool edges")

        self.edges = edges.reset_index(drop=True)
        self._collate_fn = collate_fn
        # Seeded from whatever seed_everything installed, so the run has a
        # single seed knob; an own Random instance rather than the module-level
        # one keeps the draws independent of anything else using ``random``.
        self._rng = random.Random(torch.initial_seed())

        # anchor peptide -> row indices of its incident edges. Built off numpy
        # columns rather than iterrows(), which is minutes-slow at Townsend's
        # ~150k edges.
        ids_i = self.edges["id_i"].astype(int).to_numpy()
        ids_j = self.edges["id_j"].astype(int).to_numpy()
        pep_to_edges: dict[int, list[int]] = {}
        for row_idx in range(len(self.edges)):
            for pid in (ids_i[row_idx], ids_j[row_idx]):
                pep_to_edges.setdefault(int(pid), []).append(row_idx)
        self._pep_to_edges = pep_to_edges
        self.anchors = list(pep_to_edges)

    def __len__(self) -> int:
        return len(self.anchors)

    def __getitem__(self, i: int) -> int:
        """Row index of one edge drawn uniformly from anchor ``i``'s neighbours.

        Deliberately *not* a pure function of ``i``: the draw resamples, so the
        same anchor contributes a different neighbour on each epoch, which is
        the point of edge-level sampling with replacement. Do not "fix" this by
        caching, and do not raise ``num_workers`` without a ``worker_init_fn``
        -- forked workers would each hold a copy of ``self._rng`` and redraw
        the same edges.
        """
        return self._rng.choice(self._pep_to_edges[self.anchors[i]])

    def collate(self, edge_idx: Sequence[int]) -> tuple:
        """Pack sampled edges into ``(batch, idx_A, idx_B, delta_y, pampa_i, pampa_j)``.

        ``batch`` holds 2n peptides — A at positions ``[0, n)`` and B at
        ``[n, 2n)`` — so the backbone runs once over all of them and the head
        picks A vs B through the index tensors. ``pampa_i`` / ``pampa_j`` let a
        censored loss tell which endpoint is clamped and on which side; plain
        MSE consumers ignore them.
        """
        rows = self.edges.iloc[list(edge_idx)]
        n = len(rows)
        pids = [int(p) for p in rows["id_i"]] + [int(p) for p in rows["id_j"]]
        return (
            self._collate_fn(pids),
            torch.arange(0, n, dtype=torch.long),
            torch.arange(n, 2 * n, dtype=torch.long),
            torch.tensor(rows["pampa_diff"].values, dtype=torch.float32),
            torch.tensor(rows["pampa_i"].values, dtype=torch.float32),
            torch.tensor(rows["pampa_j"].values, dtype=torch.float32),
        )


class EdgeUniformPairDataset(PairEdgeDataset):
    """One item = one edge drawn uniformly from the whole R1 pool.

    The counterfactual to ``PairEdgeDataset``, which exists to test the draw
    rule that class is built to avoid. Indexing by anchor gives every peptide
    the same expected exposure; drawing uniformly over edges exposes a peptide
    in proportion to its degree, so a source contributes in proportion to its
    edge count rather than its peptide count. Over the seven sources that is a
    21x swing against Wang (1.14% of peptides, 0.05% of edges) and a 2.7x gain
    for Furukawa.

    ``__len__`` is inherited, so it stays the anchor count and an epoch keeps
    the same number of batches as node-uniform. That is the point: setting it to
    ``len(self.edges)`` would multiply steps per epoch by ~47 and move the
    cosine schedule, the early-stopping patience (counted in epochs) and the
    total update count together, so the run would no longer isolate the draw
    distribution. Do not "fix" it.

    ``collate`` and the RNG discipline come from the parent unchanged.
    """

    def __getitem__(self, i: int) -> int:
        """Row index of one edge drawn uniformly from the whole pool.

        ``i`` is ignored: the anchor index sets only how many draws an epoch
        makes, not which edge a draw returns.
        """
        return self._rng.randrange(len(self.edges))


def build_pair_dataloader(
    edges: pd.DataFrame,
    collate_fn: Callable[[List[int]], object],
    batch_size: int,
) -> DataLoader:
    """Shuffled, reproducible epoch iterator over the R1 edge pool.

    There is no seed argument by design: both the anchor shuffle and the edge
    draws are seeded from ``torch.initial_seed()``, i.e. whatever
    ``seed_everything`` installed, so ``training.seed`` is the single knob
    governing the run. To vary the stream, call ``seed_everything`` first.

    The anchor shuffle runs off a dedicated ``generator`` rather than the global
    RNG: without one, ``DataLoader`` reseeds from torch's global stream at every
    ``__iter__``, so batch order would shift whenever anything upstream consumed
    a different number of draws, and a run would stop replaying after an
    unrelated edit.

    ``drop_last`` matches Single mode. A one-edge batch is two graphs, so Pair
    mode does not hit the ``BatchNorm1d`` failure that motivates it there, but
    keeping both modes on one rule is easier to reason about and stays safe if
    a norm layer ever lands in the head, where features are per edge.

    ``num_workers`` stays 0: peptides are already featurized in memory, and a
    forked worker would carry a copy of ``PairEdgeDataset._rng`` and redraw the
    same edges without a ``worker_init_fn``.
    """
    return _epoch_dataloader(PairEdgeDataset(edges, collate_fn), batch_size)


def build_edge_uniform_dataloader(
    edges: pd.DataFrame,
    collate_fn: Callable[[List[int]], object],
    batch_size: int,
) -> DataLoader:
    """``build_pair_dataloader`` with the edge-uniform draw rule.

    Same batch count, seeding and ``DataLoader`` settings, so a run differs
    from the node-uniform one only in which edges the draws return.
    """
    return _epoch_dataloader(EdgeUniformPairDataset(edges, collate_fn), batch_size)


def _epoch_dataloader(dataset: PairEdgeDataset, batch_size: int) -> DataLoader:
    """The shared epoch iterator; see ``build_pair_dataloader`` for the why."""
    generator = torch.Generator()
    generator.manual_seed(torch.initial_seed())
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=dataset.collate,
        generator=generator,
        num_workers=0,
        drop_last=True,
    )
