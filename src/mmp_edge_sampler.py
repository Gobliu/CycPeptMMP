"""Matched-molecular-pair edge pool loader + edge sampler.

Featurization-agnostic — works with any of ``src.chemprop_loader``,
``src.pyg_loader``, ``src.3d_loader`` because the sampler takes a
``collate_fn(pids) -> batch`` callable rather than knowing about the
underlying featurization.

Public surface
--------------
* ``REGIMES`` — tuple of the 5 regime labels.
* ``load_edge_pools(split_csv, sources, split_k)`` — read pair-graph
  PKLs, bucket edges by regime, return ``(edge_pools, peptide_source)``.
* ``MMPEdgeSampler(edges, collate_fn, batch_size, ...)`` — iterates
  R1 training-pool edges; supports uniform / balance_by_zone /
  node_uniform / node_balanced_uniform scheduling.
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
# Edge-pool loader — read PKLs + bucket by regime
# ---------------------------------------------------------------------------
def load_edge_pools(
    split_csv: Path,
    sources: dict[str, dict],
    split_k: int,
    featurized_pids: set[int] | None = None,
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
    n_dropped_missing = 0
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
# MMP edge sampler (single class, featurization-agnostic)
# ---------------------------------------------------------------------------
class MMPEdgeSampler:
    """Iterate R1 training-pool edges in batches; yields pair-style batches.

    Per yielded batch:
        (batch, idx_A, idx_B, delta_y)

    where ``batch`` is the result of ``collate_fn(pids)`` over the 2*B
    peptides in this batch — A peptides at positions ``[0, B)`` and B
    peptides at ``[B, 2*B)``. ``idx_A`` / ``idx_B`` index into the
    per-peptide feature tensor produced by the backbone over those 2*B
    peptides. ``delta_y`` is a 1-d float tensor of ``pampa_diff`` values.

    Scheduling modes:
      * default (uniform):        one __iter__ is one full uniform pass over
                                  the R1 pool.
      * ``balance_by_zone=True``: each batch contains ``batch_size//2`` edges
                                  from each of {directional = NEG∪POS, HARD}.
      * ``sampler="node_uniform"``: each batch slot rotates through peptides
                                    in shuffled order (no replacement at
                                    peptide level), then samples an incident
                                    edge uniformly. Equalises per-peptide
                                    backbone exposure regardless of degree.
      * ``sampler="node_balanced_uniform"``: half of each batch slot is from
                                              target-source peptides, the
                                              other half from non-target.
                                              Requires ``peptide_source`` +
                                              ``target_source``.

    The featurization step is fully decoupled: ``collate_fn`` is any callable
    that takes a list of pids and returns a batch (chemprop BatchMolGraph,
    PyG Batch, 3D dict, etc.). Same sampler class works for all 3 backends.
    """

    def __init__(
        self,
        edges: pd.DataFrame,
        collate_fn: Callable[[list[int]], object],
        batch_size: int,
        balance_by_zone: bool,
        seed: int,
        sampler: str | None = None,
        peptide_source: dict[int, str] | None = None,
        target_source: str | None = None,
    ) -> None:
        if len(edges) == 0:
            raise ValueError("MMPEdgeSampler: empty training-pool edges")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if sampler not in (None, "node_uniform", "node_balanced_uniform"):
            raise ValueError(
                f"MMPEdgeSampler: unknown sampler={sampler!r}; "
                f"supported: None, 'node_uniform', 'node_balanced_uniform'"
            )
        if sampler == "node_balanced_uniform":
            if target_source is None:
                raise ValueError(
                    "sampler='node_balanced_uniform' requires target_source"
                )
            if peptide_source is None:
                raise ValueError(
                    "sampler='node_balanced_uniform' requires peptide_source"
                )
            if batch_size % 2 != 0:
                raise ValueError(
                    f"batch_size must be divisible by 2 for "
                    f"node_balanced_uniform; got {batch_size}"
                )

        self._edges = edges.reset_index(drop=True)
        self._collate_fn = collate_fn
        self._batch_size = batch_size
        self._balance_by_zone = balance_by_zone
        self._sampler = sampler
        self._seed = seed
        self._rng = random.Random(seed)
        self._peptide_source = peptide_source
        self._target_source = target_source

        if sampler in ("node_uniform", "node_balanced_uniform"):
            pep_to_edges: dict[int, list[int]] = {}
            for idx, row in self._edges.iterrows():
                for pid in (int(row["id_i"]), int(row["id_j"])):
                    pep_to_edges.setdefault(pid, []).append(idx)
            self._pep_to_edges = pep_to_edges
            self._peptides = list(pep_to_edges.keys())
            self._n_batches = len(self._edges) // batch_size
            if sampler == "node_balanced_uniform":
                target_pep = [
                    p for p in self._peptides if peptide_source.get(p) == target_source
                ]
                other_pep = [
                    p for p in self._peptides if peptide_source.get(p) != target_source
                ]
                if not target_pep:
                    raise ValueError(
                        f"node_balanced_uniform: no R1-pool peptides for "
                        f"target_source={target_source!r}"
                    )
                if not other_pep:
                    raise ValueError(
                        f"node_balanced_uniform: no R1-pool peptides outside "
                        f"target_source={target_source!r}"
                    )
                self._target_pep = target_pep
                self._other_pep = other_pep
                self._per_half = batch_size // 2
                # Cap n_batches so each target peptide sees the same expected
                # per-epoch visit count as it would under node_uniform on the
                # full pool. Without this cap a small target source over-
                # saturates and overfits in epoch 1.
                avg_visits_per_peptide = (
                    batch_size * (len(self._edges) // batch_size) // len(self._peptides)
                )
                self._n_batches = max(
                    1, avg_visits_per_peptide * len(target_pep) // self._per_half,
                )
        elif balance_by_zone:
            if batch_size % 2 != 0:
                raise ValueError(
                    f"batch_size must be divisible by 2 for balanced sampling; "
                    f"got {batch_size}"
                )
            self._per_bucket = batch_size // 2
            directional_mask = self._edges.zone.isin(("NEG", "POS"))
            self._bucket_indices: dict[str, list[int]] = {
                "directional": list(self._edges.index[directional_mask]),
                "HARD":        list(self._edges.index[self._edges.zone == "HARD"]),
            }
            for bucket, idx_list in self._bucket_indices.items():
                if not idx_list:
                    raise ValueError(
                        f"R1 pool has no {bucket!r} edges; cannot use "
                        f"balanced sampling"
                    )
            self._n_batches = len(self._edges) // batch_size

    def __iter__(self) -> Iterator:
        if self._sampler == "node_uniform":
            yield from self._iter_node_uniform()
        elif self._sampler == "node_balanced_uniform":
            yield from self._iter_node_balanced_uniform()
        elif self._balance_by_zone:
            yield from self._iter_balanced()
        else:
            yield from self._iter_uniform()

    def __len__(self) -> int:
        if self._sampler in ("node_uniform", "node_balanced_uniform"):
            return self._n_batches
        if self._balance_by_zone:
            return self._n_batches
        return (len(self._edges) + self._batch_size - 1) // self._batch_size

    # ---- iter strategies ----
    def _iter_uniform(self):
        order = list(self._edges.index)
        self._rng.shuffle(order)
        for start in range(0, len(order), self._batch_size):
            yield self._build_batch(order[start:start + self._batch_size])

    def _iter_balanced(self):
        cycled = {b: self._cycle(idx) for b, idx in self._bucket_indices.items()}
        for _ in range(self._n_batches):
            batch_idx: list[int] = []
            for bucket in ("directional", "HARD"):
                for _ in range(self._per_bucket):
                    batch_idx.append(next(cycled[bucket]))
            self._rng.shuffle(batch_idx)
            yield self._build_batch(batch_idx)

    def _iter_node_uniform(self):
        pep_cycle = self._cycle(self._peptides)
        for _ in range(self._n_batches):
            batch_idx: list[int] = []
            for _ in range(self._batch_size):
                p = next(pep_cycle)
                e = self._rng.choice(self._pep_to_edges[p])
                batch_idx.append(e)
            yield self._build_batch(batch_idx)

    def _iter_node_balanced_uniform(self):
        target_cycle = self._cycle(self._target_pep)
        other_cycle = self._cycle(self._other_pep)
        for _ in range(self._n_batches):
            batch_idx: list[int] = []
            for _ in range(self._per_half):
                p = next(target_cycle)
                batch_idx.append(self._rng.choice(self._pep_to_edges[p]))
            for _ in range(self._per_half):
                p = next(other_cycle)
                batch_idx.append(self._rng.choice(self._pep_to_edges[p]))
            self._rng.shuffle(batch_idx)
            yield self._build_batch(batch_idx)

    def _cycle(self, idx_list: list[int]) -> Iterator[int]:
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
        return batch, idx_A, idx_B, delta_y
