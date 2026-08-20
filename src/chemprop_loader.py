"""Chemprop featurizer for Single and Pair training."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd
import torch
from chemprop.data import BatchMolGraph
from chemprop.data.molgraph import MolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from rdkit import Chem

from src.base_loader import PeptideLoader
from src.peptide_table import PeptideTable

# Featurizer is state-free; share one module-level instance.
_FEATURIZER = SimpleMoleculeMolGraphFeaturizer()


def featurize_smiles_to_bmg(smiles_list: list[str]) -> BatchMolGraph:
    """Convert a list of SMILES strings into a single BatchMolGraph."""
    mol_graphs = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"RDKit failed to parse SMILES: {smi!r}")
        mol_graphs.append(_FEATURIZER(mol))
    return BatchMolGraph(mol_graphs)


def _build_molgraph_cache(peptides: pd.DataFrame) -> dict[int, MolGraph]:
    """Pre-featurize every peptide's SMILES into a MolGraph once."""
    cache: dict[int, MolGraph] = {}
    for pid, smi in zip(peptides["CycPeptMPDB_ID"], peptides["SMILES"]):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"RDKit failed to parse SMILES for peptide {pid}: {smi!r}")
        cache[int(pid)] = _FEATURIZER(mol)
    return cache


class ChempropLoader(PeptideLoader):
    """Chemprop molecular graph loader inheriting from PeptideLoader."""

    def __init__(
        self,
        split_csv: Path,
        split_k: int,
        target_col: str | None = None,
        sources: dict[str, dict] | None = None,
        allowed_pids: Set[int] | None = None,
        clamp_min_absdiff: float | None = None,
    ) -> None:
        table = PeptideTable(
            split_csv=split_csv,
            split_k=split_k,
            target_col=target_col,
            allowed_pids=allowed_pids,
        )
        logging.info("ChempropLoader: pre-featurising %d peptides...", len(table.peptides))
        self.molgraph_lookup: Dict[int, MolGraph] = _build_molgraph_cache(table.peptides)

        super().__init__(
            table=table,
            sources=sources,
            clamp_min_absdiff=clamp_min_absdiff,
        )

        logging.info(
            "ChempropLoader split=%d: train=%d val=%d test=%d%s",
            split_k, len(self.train_pids), len(self.val_pids), len(self.test_pids),
            f" (target={target_col})" if target_col else "",
        )

    def collate(self, pids: List[int]) -> BatchMolGraph:
        """Pack a list of pids into one BatchMolGraph."""
        return BatchMolGraph([self.molgraph_lookup[int(p)] for p in pids])

    def to_device(self, batch: BatchMolGraph, device: torch.device) -> BatchMolGraph:
        """Move a collated BatchMolGraph to target device."""
        batch.to(device)
        return batch

    def set_train_mode(self) -> None:
        """No-op: Chemprop 2D featurization is deterministic."""
        pass

    def set_eval_mode(self) -> None:
        """No-op: Chemprop 2D featurization is deterministic."""
        pass
