"""Pair edge pool loader + edge sampler.

Featurization-agnostic — works with any of ``src.chemprop_loader``,
``src.pyg_loader``, ``src.three_d_loader`` because the sampler takes a
``collate_fn(pids) -> batch`` callable rather than knowing about the
underlying featurization.

Public surface
--------------
* ``REGIMES`` — tuple of the 5 regime labels.
* ``load_edge_pools(split_csv, sources, split_k)`` — read pair-graph
  PKLs, bucket edges by regime, return ``(edge_pools, peptide_source)``.
* ``collate_edges(loader, rows)`` — featurize a slice of edges into one
  combined batch + A/B index tensors (the eval-side counterpart of the
  sampler's batch layout).
* ``PairEdgeSampler(edges, collate_fn, batch_size, seed)`` — iterates
  R1 training-pool edges in node-uniform mode (each batch slot rotates
  through peptides in shuffled order; an incident edge is then sampled
  uniformly from that peptide's neighbours).
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Callable, Iterator

import pandas as pd
import torch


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


# ---------------------------------------------------------------------------
# Source validation + per-source filtering (shared by all 3 featurizations)
# ---------------------------------------------------------------------------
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
        if cutoff not in (1, 2, 3):
            raise ValueError(
                f"sources[{name!r}].pair_dist_cutoff must be 1, 2, or 3; got {cutoff}"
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
# peptide pool to those that participate in some Pair pair. Toggling clip
# vs noclip on ``data.sources.*.graph_pkl`` automatically changes which
# peptides Single sees.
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
) -> tuple[dict[str, pd.DataFrame], dict[int, str]]:
    """Load multi-source pair-graph PKLs + bucket edges by regime.

    Args:
        split_csv: per-peptide table with ``CycPeptMPDB_ID`` and
                   ``strat_split_<k>`` columns.
        sources:   {source_name: {graph_pkl, pair_dist_cutoff}}.
        split_k:   which ``strat_split_<k>`` column to use, k in 0..9.
        featurized_pids: optional set of pids that have a usable featurization.
                    Edges incident to a pid NOT in this set are dropped
                    before regime bucketing. Used by the 3D pipeline where
                    some peptides are excluded from the trajectory cache.
        clamp_min_absdiff: optional out-range edge filter (used with CLIP graphs
                    to keep censored edges). ``None`` (default) = no filter.
                    When set, keep in-range edges (neither endpoint clipped) plus
                    *significant* clamp-vs-interior edges (exactly one endpoint at
                    ``|PAMPA_norm| == 1`` and ``|pampa_diff| > clamp_min_absdiff``);
                    drop both-clamped (direction undetermined) and near-floor
                    one-clamped (direction within noise). No-op on noclip graphs.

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

    # Out-range edge filter (opt-in; see clamp_min_absdiff in the docstring).
    # Keep in-range + significant clamp-vs-interior edges; drop both-clamped and
    # near-floor one-clamped. Requires pampa_i / pampa_j / pampa_diff columns
    # (present in every pair-graph pkl). No-op on noclip graphs (no clamped edges).
    if clamp_min_absdiff is not None:
        ci = edges["pampa_i"].astype(float).abs() == 1.0
        cj = edges["pampa_j"].astype(float).abs() == 1.0
        one_clamped  = ci ^ cj
        both_clamped = ci & cj
        significant  = edges["pampa_diff"].astype(float).abs() > clamp_min_absdiff
        keep = (~ci & ~cj) | (one_clamped & significant)
        logging.info(
            "load_edge_pools: clamp_min_absdiff=%.3f -> keep %d/%d edges "
            "(drop %d both-clamped, %d near-floor one-clamped; %d sig clamp-vs-interior kept)",
            clamp_min_absdiff, int(keep.sum()), len(edges),
            int(both_clamped.sum()), int((one_clamped & ~significant).sum()),
            int((one_clamped & significant).sum()),
        )
        edges = edges[keep].reset_index(drop=True)

    regimes_per_edge: list[str | None] = []
    for u, v in zip(edges["id_i"], edges["id_j"]):
        if u not in roles or v not in roles:
            raise KeyError(f"edge ({u}, {v}) has endpoint not in peptide table")
        regimes_per_edge.append(_REGIME[(roles[int(u)], roles[int(v)])])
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


# ---------------------------------------------------------------------------
# Eval-side edge collation (the sampler's batch layout, without the sampling)
# ---------------------------------------------------------------------------
def collate_edges(loader, rows) -> tuple[object, torch.Tensor, torch.Tensor]:
    """Featurize a slice of edges into one combined batch + A/B index tensors.

    ``rows`` is a DataFrame slice with ``id_i`` / ``id_j``. A peptides are
    packed at positions ``[0, n)`` and B peptides at ``[n, 2n)`` so the
    backbone runs once over all 2n peptides and the head picks A vs B via
    the returned index tensors — the same layout ``PairEdgeSampler`` yields,
    minus the sampling. Used by every eval and inference path.
    """
    pids = [int(p) for p in rows["id_i"]] + [int(p) for p in rows["id_j"]]
    n = len(rows)
    return loader.collate(pids), torch.arange(0, n), torch.arange(n, 2 * n)


# ---------------------------------------------------------------------------
# Pair edge sampler (node-uniform; single sampling strategy)
# ---------------------------------------------------------------------------
class PairEdgeSampler:
    """Iterate R1 training-pool edges in batches; yields pair-style batches.

    Per yielded batch:
        (batch, idx_A, idx_B, delta_y, pampa_i, pampa_j)

    where ``batch`` is the result of ``collate_fn(pids)`` over the 2*B
    peptides in this batch — A peptides at positions ``[0, B)`` and B
    peptides at ``[B, 2*B)``. ``idx_A`` / ``idx_B`` index into the
    per-peptide feature tensor produced by the backbone over those 2*B
    peptides. ``delta_y`` is a 1-d float tensor of ``pampa_diff`` values.
    ``pampa_i`` / ``pampa_j`` are the two endpoints' ``PAMPA_norm`` values
    (so an out-range/censored loss can tell which endpoint is clamped and
    on which side); plain MSE consumers just ignore them.

    Sampling: **node-uniform**. Each batch slot deterministically cycles
    through R1-pool peptides in shuffled order (no replacement at peptide
    level — the cycler reshuffles when the list is exhausted), then draws
    one edge uniformly from that peptide's incident edges (with replacement
    at edge level). Effect: every peptide gets equal per-epoch backbone
    exposure regardless of degree, which corrects for multi-source degree
    imbalance.

    Epoch length: ``ceil(n_peptides / batch_size)`` — one pass through the
    peptide list per epoch. Each peptide is therefore visited by the cycler
    exactly once per epoch (as the batch's "anchor"), and ~1 additional
    time as the partner of someone else's anchor (varies with degree),
    giving ~2 backbone exposures per peptide per epoch. This matches the
    Single-mode convention where one epoch = one pass through train peptides.

    The featurization step is fully decoupled: ``collate_fn`` is any
    callable that takes a list of pids and returns a batch (chemprop
    BatchMolGraph, PyG Batch, 3D dict, etc.). Same sampler class works
    for all 3 backends.
    """

    def __init__(
        self,
        edges: pd.DataFrame,
        collate_fn: Callable[[list[int]], object],
        batch_size: int,
        seed: int,
    ) -> None:
        if len(edges) == 0:
            raise ValueError("PairEdgeSampler: empty training-pool edges")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        self._edges = edges.reset_index(drop=True)
        self._collate_fn = collate_fn
        self._batch_size = batch_size
        self._seed = seed
        self._rng = random.Random(seed)

        # peptide -> list of incident edge row indices
        pep_to_edges: dict[int, list[int]] = {}
        for idx, row in self._edges.iterrows():
            for pid in (int(row["id_i"]), int(row["id_j"])):
                pep_to_edges.setdefault(pid, []).append(idx)
        self._pep_to_edges = pep_to_edges
        self._peptides = list(pep_to_edges.keys())
        # One pass through the peptide list per epoch (matches Single convention
        # where one epoch = one pass through train peptides). Each peptide
        # gets ~1 anchor visit + ~1 partner visit = ~2 backbone exposures.
        self._n_batches = (len(self._peptides) + batch_size - 1) // batch_size

    def __iter__(self) -> Iterator:
        pep_cycle = self._cycle(self._peptides)
        for _ in range(self._n_batches):
            batch_idx: list[int] = []
            for _ in range(self._batch_size):
                p = next(pep_cycle)
                e = self._rng.choice(self._pep_to_edges[p])
                batch_idx.append(e)
            yield self._build_batch(batch_idx)

    def __len__(self) -> int:
        return self._n_batches

    def _cycle(self, idx_list: list[int]) -> Iterator[int]:
        """Infinite stream over ``idx_list``, reshuffled each cycle."""
        local_rng = random.Random(self._rng.random())
        while True:
            order = list(idx_list)
            local_rng.shuffle(order)
            yield from order

    def _build_batch(self, batch_idx: list[int]):
        rows = self._edges.loc[batch_idx]
        # A peptides at positions [0, n); B peptides at [n, 2n).
        pids = (
            [int(p) for p in rows["id_i"]]
            + [int(p) for p in rows["id_j"]]
        )
        batch = self._collate_fn(pids)
        n = len(rows)
        idx_A = torch.arange(0, n,     dtype=torch.long)
        idx_B = torch.arange(n, 2 * n, dtype=torch.long)
        delta_y = torch.tensor(rows["pampa_diff"].values, dtype=torch.float32)
        pampa_i = torch.tensor(rows["pampa_i"].values, dtype=torch.float32)
        pampa_j = torch.tensor(rows["pampa_j"].values, dtype=torch.float32)
        return batch, idx_A, idx_B, delta_y, pampa_i, pampa_j
