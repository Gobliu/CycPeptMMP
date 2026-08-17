"""Chemprop featurizer for both Single and Pair training.

Pre-featurizes every peptide once on init, then exposes:
  * ``collate(pids)``           — pack a list of pids into a BatchMolGraph
  * ``y_tensor(pids)``          — per-pid target tensor (if ``target_col`` set)
  * ``iter_peptide_batches(...)`` — Single-style iteration (yields batch, y)
  * role-partitioned pid lists (``train_pids`` / ``val_pids`` / ``test_pids``)

Pair training uses ``collate`` from ``src.pair_edge_sampler.PairEdgeSampler``
(which builds 2*B-pid lists from pair-graph edges and calls
``loader.collate(pids)`` to featurize). Single training uses
``iter_peptide_batches`` directly. Both share the same featurization cache.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Iterator

import pandas as pd
import torch
from chemprop.data import BatchMolGraph
from chemprop.data.molgraph import MolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from rdkit import Chem


# Featurizer is state-free; share one module-level instance.
_FEATURIZER = SimpleMoleculeMolGraphFeaturizer()


def featurize_smiles_to_bmg(smiles_list: list[str]) -> BatchMolGraph:
    """Convert a list of SMILES strings into a single BatchMolGraph.

    Re-featurizes each SMILES on every call. For per-batch use prefer
    ``ChempropLoader.collate(pids)`` which uses a precomputed MolGraph
    cache.
    """
    mol_graphs = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"RDKit failed to parse SMILES: {smi!r}")
        mol_graphs.append(_FEATURIZER(mol))
    return BatchMolGraph(mol_graphs)


def _build_molgraph_cache(peptides: pd.DataFrame) -> dict[int, MolGraph]:
    """Pre-featurize every peptide's SMILES into a MolGraph once.

    ``peptides`` must have ``CycPeptMPDB_ID`` and ``SMILES``.
    """
    cache: dict[int, MolGraph] = {}
    for pid, smi in zip(peptides["CycPeptMPDB_ID"], peptides["SMILES"]):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"RDKit failed to parse SMILES for peptide {pid}: {smi!r}")
        cache[int(pid)] = _FEATURIZER(mol)
    return cache


class ChempropLoader:
    """Chemprop featurization + role partitioning + (optional) y lookup
    + (optional) Pair edge pools.

    Parameters
    ----------
    split_csv : Path
        Multi-source per-peptide CSV with ``CycPeptMPDB_ID``, ``SMILES``,
        and ``strat_split_<k>`` columns.
    split_k : int
        Index of ``strat_split_<k>`` column to use (0..9).
    target_col : str, optional
        Column name to use as the per-peptide regression target (e.g.
        ``"PAMPA_norm"``). Required for Single training; unused by Pair
        training (which gets Delta_y from edge ``pampa_diff`` directly).
    sources : dict, optional
        Pair-graph source spec ``{name: {graph_pkl, pair_dist_cutoff}}``.
        When provided, ``self.edge_pools`` and ``self.peptide_source``
        are populated via ``src.pair_edge_sampler.load_edge_pools`` —
        required for Pair training; omit for Single.
    """

    def __init__(
        self,
        split_csv: Path,
        split_k: int,
        target_col: str | None = None,
        sources: dict[str, dict] | None = None,
        allowed_pids: set[int] | None = None,
        clamp_min_absdiff: float | None = None,
    ) -> None:
        if not 0 <= split_k <= 9:
            raise ValueError(f"split_k must be in 0..9, got {split_k}")

        peptides = pd.read_csv(split_csv)
        if target_col is not None:
            peptides = peptides.dropna(subset=["SMILES", target_col]).reset_index(drop=True)
            if target_col not in peptides.columns:
                raise KeyError(f"split csv missing target column {target_col!r}")
        else:
            peptides = peptides.dropna(subset=["SMILES"]).reset_index(drop=True)

        if "SMILES" not in peptides.columns:
            raise KeyError("split csv missing 'SMILES' column")
        if "CycPeptMPDB_ID" not in peptides.columns:
            raise KeyError("split csv missing 'CycPeptMPDB_ID' column")

        if allowed_pids is not None:
            n_before = len(peptides)
            peptides = peptides[
                peptides["CycPeptMPDB_ID"].astype(int).isin(allowed_pids)
            ].reset_index(drop=True)
            logging.info(
                "ChempropLoader: allowed_pids filter %d -> %d peptides",
                n_before, len(peptides),
            )

        split_col = f"strat_split_{split_k}"
        if split_col not in peptides.columns:
            raise KeyError(f"split csv missing column {split_col!r}")

        bad_roles = set(peptides[split_col]) - {"train", "val", "test"}
        if bad_roles:
            raise ValueError(f"unexpected role values in {split_col}: {bad_roles}")

        logging.info(
            "ChempropLoader: pre-featurising %d peptides...", len(peptides),
        )
        self.molgraph_lookup: dict[int, MolGraph] = _build_molgraph_cache(peptides)
        self.smiles_lookup: dict[int, str] = dict(
            zip(peptides["CycPeptMPDB_ID"].astype(int), peptides["SMILES"])
        )

        # Always available: role partition + meta in CSV order
        self.meta: list[dict] = [
            {
                "CycPeptMPDB_ID": int(row["CycPeptMPDB_ID"]),
                "SMILES":         row["SMILES"],
                "role":           row[split_col],
                **({"y": float(row[target_col])} if target_col is not None else {}),
            }
            for _, row in peptides.iterrows()
        ]
        self.all_pids: list[int]   = [m["CycPeptMPDB_ID"] for m in self.meta]
        self.train_pids: list[int] = [m["CycPeptMPDB_ID"] for m in self.meta if m["role"] == "train"]
        self.val_pids: list[int]   = [m["CycPeptMPDB_ID"] for m in self.meta if m["role"] == "val"]
        self.test_pids: list[int]  = [m["CycPeptMPDB_ID"] for m in self.meta if m["role"] == "test"]

        self._target_col = target_col
        if target_col is not None:
            self._pid_to_y: dict[int, float] = {
                m["CycPeptMPDB_ID"]: m["y"] for m in self.meta
            }

        logging.info(
            "ChempropLoader split=%d: train=%d val=%d test=%d%s",
            split_k, len(self.train_pids), len(self.val_pids), len(self.test_pids),
            f" (target={target_col})" if target_col else "",
        )

        # Pair-side: load pair-graph + bucket edges by regime.
        if sources is not None:
            from src.pair_edge_sampler import load_edge_pools
            self.edge_pools, self.peptide_source = load_edge_pools(
                split_csv, sources, split_k,
                featurized_pids=set(self.all_pids),
                clamp_min_absdiff=clamp_min_absdiff,
            )

    # -----------------------------------------------------------------------
    # Collate / y lookup — primitives used by both Single iter and Pair sampler.
    # -----------------------------------------------------------------------
    def collate(self, pids: list[int]) -> BatchMolGraph:
        """Pack a list of pids into one BatchMolGraph (positions follow input order)."""
        return BatchMolGraph([self.molgraph_lookup[int(p)] for p in pids])

    def to_device(self, batch: BatchMolGraph, device) -> BatchMolGraph:
        """Move a collated batch to ``device``.

        ``BatchMolGraph.to()`` mutates in place and returns None, so the batch
        is returned explicitly to match the other loaders' signature.
        """
        batch.to(device)
        return batch

    def set_train_mode(self) -> None:
        """No-op: chemprop featurization is deterministic (no per-epoch resampling)."""

    def set_eval_mode(self) -> None:
        """No-op: chemprop featurization is deterministic (no per-epoch resampling)."""

    def y_tensor(self, pids: list[int]) -> torch.Tensor:
        """Per-pid target tensor (shape ``(len(pids),)``).

        Available only if ``target_col`` was provided at init.
        """
        if self._target_col is None:
            raise RuntimeError("ChempropLoader: target_col was not set; y_tensor unavailable")
        return torch.tensor(
            [self._pid_to_y[int(p)] for p in pids], dtype=torch.float32,
        )

    # -----------------------------------------------------------------------
    # Single iteration — yields (batch, y) per chunk of pids.
    # -----------------------------------------------------------------------
    def iter_peptide_batches(
        self,
        pids: list[int],
        batch_size: int,
        shuffle: bool,
        seed: int,
    ) -> Iterator[tuple[BatchMolGraph, torch.Tensor]]:
        """Single-style iterator over a list of pids."""
        if self._target_col is None:
            raise RuntimeError(
                "ChempropLoader.iter_peptide_batches requires target_col at init"
            )
        order = list(pids)
        if shuffle:
            random.Random(seed).shuffle(order)
        for start in range(0, len(order), batch_size):
            chunk = order[start:start + batch_size]
            yield self.collate(chunk), self.y_tensor(chunk)
