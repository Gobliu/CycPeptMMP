"""Loader for the matched-molecular-pair graph pipeline using PyG-native
peptide featurization (OGB ``smiles2graph`` 9-d atom feats incl. chirality
+ 3-d bond feats incl. E/Z stereo).

Parallel to ``matched_molecular_pair_graph_loader.py`` (chemprop-bound)
and ``matched_molecular_pair_graph_3d_loader.py`` (painn3d). All three
files share the same regime-bucketing rules and per-source pair-graph
filtering; only the per-peptide featurization + per-batch collate differ.

Runs in the ``ensemformer`` conda env (PyG + ogb installed; no chemprop).

Public surface
--------------
* ``PeptidePairGraphPyGLoader``     — featurizes + buckets edges by regime.
* ``EdgeBatchSamplerPyG``           — R1-training-pool sampler that yields
                                      ``(pyg_batch, idx_A, idx_B, delta_y)``.
* ``collate_peptides_pyg(lookup, pids)`` — pack a list of peptide IDs into
                                      one ``torch_geometric.data.Batch``.
* ``REGIMES``                       — regime tuple (re-declared locally so the
                                      PyG path is import-self-contained).
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Iterator

import pandas as pd
import torch
from ogb.utils.mol import smiles2graph
from torch_geometric.data import Batch, Data


# ---------------------------------------------------------------------------
# Regime classification (duplicated from chemprop loader so this file is
# self-contained and importable without chemprop).
# ---------------------------------------------------------------------------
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
# SMILES -> PyG Data via OGB smiles2graph
# ---------------------------------------------------------------------------
def smiles_to_pyg_data(smi: str) -> Data:
    """Featurize one SMILES via OGB ``smiles2graph`` and wrap as PyG Data.

    Atom feats: (N, 9) long  — atomic_num, chirality, degree, num_h,
                               formal_charge, num_radical_e, hybridization,
                               is_aromatic, is_in_ring.
    Bond feats: (E, 3) long  — bond_type, bond_stereo, is_conjugated.
    """
    g = smiles2graph(smi)
    return Data(
        x=torch.from_numpy(g["node_feat"]).long(),
        edge_index=torch.from_numpy(g["edge_index"]).long(),
        edge_attr=torch.from_numpy(g["edge_feat"]).long(),
        num_nodes=int(g["num_nodes"]),
    )


def _build_pyg_cache(
    peptides: pd.DataFrame,
    rwse_walk_length: int | None = None,
) -> dict[int, Data]:
    """Pre-featurize every peptide once. ``peptides`` needs
    ``CycPeptMPDB_ID`` and ``SMILES`` columns.

    When ``rwse_walk_length`` is set, each ``Data`` object also gets
    ``random_walk_pe`` of shape ``(num_nodes, rwse_walk_length)`` — the
    Random Walk Structural Encoding used by the GraphGPS backbone.
    Other PyG-loader consumers (attentivefp, gin_vn) pass ``None``.
    """
    rwse_transform = None
    if rwse_walk_length is not None:
        if rwse_walk_length <= 0:
            raise ValueError(
                f"rwse_walk_length must be > 0; got {rwse_walk_length}"
            )
        from torch_geometric.transforms import AddRandomWalkPE
        rwse_transform = AddRandomWalkPE(walk_length=rwse_walk_length)
    cache: dict[int, Data] = {}
    for pid, smi in zip(peptides["CycPeptMPDB_ID"], peptides["SMILES"]):
        try:
            data = smiles_to_pyg_data(smi)
            if rwse_transform is not None:
                data = rwse_transform(data)
            cache[int(pid)] = data
        except Exception as exc:
            raise ValueError(
                f"OGB smiles2graph failed for peptide {pid}: {smi!r}"
            ) from exc
    return cache


# ---------------------------------------------------------------------------
# Per-source pair-graph filtering (duplicated from chemprop loader)
# ---------------------------------------------------------------------------
def _load_and_filter_source(
    src_name: str, graph_pkl: Path, pair_dist_cutoff: int
) -> pd.DataFrame:
    edges = pd.read_pickle(graph_pkl)
    if "dis" not in edges.columns:
        raise KeyError(
            f"source {src_name}: pair_graph PKL missing 'dis' column "
            f"(has {list(edges.columns)})"
        )
    n_total = len(edges)
    edges = edges[edges["dis"] <= pair_dist_cutoff].reset_index(drop=True)
    edges["_source"] = src_name
    logging.info(
        "  source %s: pair_dist_cutoff=%d -> %d edges (dropped %d with dis > %d)",
        src_name, pair_dist_cutoff, len(edges), n_total - len(edges), pair_dist_cutoff,
    )
    return edges


def _validate_sources(sources: dict[str, dict]) -> None:
    if not sources:
        raise ValueError("sources must be a non-empty dict")
    for name, cfg in sources.items():
        if "graph_pkl" not in cfg:
            raise KeyError(f"source {name}: missing 'graph_pkl'")
        if "pair_dist_cutoff" not in cfg:
            raise KeyError(f"source {name}: missing 'pair_dist_cutoff'")
        if cfg["pair_dist_cutoff"] not in (1, 2, 3):
            raise ValueError(
                f"source {name}: pair_dist_cutoff must be 1, 2, or 3; "
                f"got {cfg['pair_dist_cutoff']!r}"
            )


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------
class PeptidePairGraphPyGLoader:
    """OGB/PyG-native pair-graph loader.

    Parameters
    ----------
    split_csv : Path
        Multi-source per-peptide CSV (e.g. CycPeptMPDB-4D_postWuXi.csv)
        with ``strat_split_<k>`` and ``SMILES``.
    sources : dict[str, dict]
        {source_name: {graph_pkl, pair_dist_cutoff}}.
    split_k : int  in 0..9.
    """

    def __init__(
        self,
        split_csv: Path,
        sources: dict[str, dict],
        split_k: int,
        rwse_walk_length: int | None = None,
    ):
        if not 0 <= split_k <= 9:
            raise ValueError(f"split_k must be in 0..9, got {split_k}")
        _validate_sources(sources)

        peptides = pd.read_csv(split_csv)
        if "SMILES" not in peptides.columns:
            raise KeyError("split csv missing 'SMILES' column")
        if "CycPeptMPDB_ID" not in peptides.columns:
            raise KeyError("split csv missing 'CycPeptMPDB_ID' column")

        logging.info(
            "PeptidePairGraphPyGLoader: loading %d source(s)...", len(sources)
        )
        edges = pd.concat(
            [
                _load_and_filter_source(name, Path(cfg["graph_pkl"]), cfg["pair_dist_cutoff"])
                for name, cfg in sources.items()
            ],
            ignore_index=True, sort=False,
        )
        logging.info("  combined edges across sources: %d", len(edges))

        self.smiles_lookup: dict[int, str] = dict(
            zip(peptides["CycPeptMPDB_ID"], peptides["SMILES"])
        )

        logging.info(
            "PeptidePairGraphPyGLoader: pre-featurising %d peptides via OGB...",
            len(peptides),
        )
        self.pyg_lookup: dict[int, Data] = _build_pyg_cache(
            peptides, rwse_walk_length=rwse_walk_length,
        )

        role_col = f"strat_split_{split_k}"
        if role_col not in peptides.columns:
            raise KeyError(f"split csv missing column {role_col!r}")
        roles: dict[int, str] = dict(
            zip(peptides["CycPeptMPDB_ID"], peptides[role_col])
        )
        bad_roles = set(roles.values()) - {"train", "val", "test"}
        if bad_roles:
            raise ValueError(f"unexpected role values in {role_col}: {bad_roles}")

        regimes_per_edge: list[str | None] = []
        for u, v in zip(edges["id_i"], edges["id_j"]):
            if u not in roles or v not in roles:
                raise KeyError(
                    f"edge ({u}, {v}) has endpoint not in peptide table"
                )
            regimes_per_edge.append(_REGIME[(roles[u], roles[v])])
        edges = edges.assign(regime=regimes_per_edge)

        self.edge_pools: dict[str, pd.DataFrame] = {
            r: edges[edges.regime == r].reset_index(drop=True) for r in REGIMES
        }
        n_dropped = edges.regime.isna().sum()
        self._split_k = split_k

        logging.info(
            "PeptidePairGraphPyGLoader split=%d: %s; dropped (val<->test): %d",
            split_k,
            {r: len(p) for r, p in self.edge_pools.items()},
            int(n_dropped),
        )


# ---------------------------------------------------------------------------
# Collate: list-of-pids -> PyG Batch (A peptides at [0,n), B at [n,2n))
# ---------------------------------------------------------------------------
def collate_peptides_pyg(
    pyg_lookup: dict[int, Data], pids: list[int]
) -> Batch:
    data_list = [pyg_lookup[int(p)] for p in pids]
    return Batch.from_data_list(data_list)


# ---------------------------------------------------------------------------
# Edge sampler (R1 training pool, balance-by-zone supported)
# ---------------------------------------------------------------------------
class EdgeBatchSamplerPyG:
    """R1 edge sampler that yields ``(pyg_batch, idx_A, idx_B, delta_y)``.

    Identical scheduling logic to ``EdgeBatchSampler`` (chemprop variant) —
    only the per-batch collate changes (Batch.from_data_list instead of
    BatchMolGraph).
    """

    def __init__(
        self,
        edges: pd.DataFrame,
        pyg_lookup: dict[int, Data],
        batch_size: int,
        balance_by_zone: bool,
        seed: int,
        sampler: str | None = None,
    ):
        # `sampler`, when set, takes precedence over `balance_by_zone`.
        # Mirrors the chemprop ``EdgeBatchSampler`` API (see
        # matched_molecular_pair_graph_loader.py). Supported value:
        # "node_uniform" — for each batch slot, draw a peptide from a
        # without-replacement cycle of all R1-touching peptides (so each
        # peptide gets equal exposure regardless of degree), then draw one
        # edge uniformly from its incident edges (with replacement at edge
        # level). Equalises per-peptide backbone exposure and corrects
        # multi-source degree imbalance.
        if len(edges) == 0:
            raise ValueError("EdgeBatchSamplerPyG: empty training-pool edges")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if sampler not in (None, "node_uniform"):
            raise ValueError(
                f"EdgeBatchSamplerPyG: unknown sampler={sampler!r}; "
                f"supported: None (uses balance_by_zone), 'node_uniform'"
            )

        self._edges = edges.reset_index(drop=True)
        self._pyg_lookup = pyg_lookup
        self._batch_size = batch_size
        self._balance_by_zone = balance_by_zone
        self._sampler = sampler
        self._seed = seed
        self._rng = random.Random(seed)

        if sampler == "node_uniform":
            pep_to_edges: dict[int, list[int]] = {}
            for idx, row in self._edges.iterrows():
                for pid in (int(row["id_i"]), int(row["id_j"])):
                    pep_to_edges.setdefault(pid, []).append(idx)
            self._pep_to_edges = pep_to_edges
            self._peptides = list(pep_to_edges.keys())
            self._n_batches = len(self._edges) // batch_size
        elif balance_by_zone:
            if batch_size % 2 != 0:
                raise ValueError(
                    f"batch_size must be divisible by 2 for balanced sampling; got {batch_size}"
                )
            self._per_bucket = batch_size // 2
            directional_mask = self._edges.zone.isin(("NEG", "POS"))
            self._bucket_indices: dict[str, list[int]] = {
                "directional": list(self._edges.index[directional_mask]),
                "HARD":        list(self._edges.index[self._edges.zone == "HARD"]),
            }
            for b, idx in self._bucket_indices.items():
                if not idx:
                    raise ValueError(
                        f"R1 pool has no '{b}' edges; cannot use balanced sampling"
                    )
            self._n_batches = len(self._edges) // batch_size

    def __iter__(self) -> Iterator:
        if self._sampler == "node_uniform":
            yield from self._iter_node_uniform()
        elif self._balance_by_zone:
            yield from self._iter_balanced()
        else:
            yield from self._iter_uniform()

    def __len__(self) -> int:
        if self._sampler == "node_uniform":
            return self._n_batches
        if self._balance_by_zone:
            return self._n_batches
        return (len(self._edges) + self._batch_size - 1) // self._batch_size

    def _iter_uniform(self):
        order = list(self._edges.index)
        self._rng.shuffle(order)
        for start in range(0, len(order), self._batch_size):
            yield self._build_batch(order[start:start + self._batch_size])

    def _iter_node_uniform(self):
        """Per batch slot: rotate through peptides in shuffled order (without
        replacement at peptide level), then sample one edge uniformly from
        that peptide's incident edges (with replacement at edge level)."""
        pep_cycle = self._cycle(self._peptides)
        for _ in range(self._n_batches):
            batch_idx: list[int] = []
            for _ in range(self._batch_size):
                p = next(pep_cycle)
                e = self._rng.choice(self._pep_to_edges[p])
                batch_idx.append(e)
            yield self._build_batch(batch_idx)

    def _iter_balanced(self):
        cycled = {b: self._cycle(idx) for b, idx in self._bucket_indices.items()}
        for _ in range(self._n_batches):
            batch_idx: list[int] = []
            for b in ("directional", "HARD"):
                for _ in range(self._per_bucket):
                    batch_idx.append(next(cycled[b]))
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
        pids = (
            [int(p) for p in rows["id_i"]]
            + [int(p) for p in rows["id_j"]]
        )
        batch = collate_peptides_pyg(self._pyg_lookup, pids)
        n = len(rows)
        idx_A = torch.arange(0, n,     dtype=torch.long)
        idx_B = torch.arange(n, 2 * n, dtype=torch.long)
        delta_y = torch.tensor(rows["pampa_diff"].values, dtype=torch.float32)
        return batch, idx_A, idx_B, delta_y
