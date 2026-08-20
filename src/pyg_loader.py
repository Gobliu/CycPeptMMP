"""PyG / OGB featurizer for Single and Pair training."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd
import torch
from ogb.utils.mol import smiles2graph
from torch_geometric.data import Batch, Data

from src.base_loader import PeptideLoader
from src.peptide_table import PeptideTable


def smiles_to_pyg_data(smi: str) -> Data:
    """Featurize one SMILES via OGB ``smiles2graph`` into a PyG ``Data``."""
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
    """Pre-featurize every peptide once."""
    rwse_transform = None
    if rwse_walk_length is not None:
        if rwse_walk_length <= 0:
            raise ValueError(f"rwse_walk_length must be > 0; got {rwse_walk_length}")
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
            raise ValueError(f"OGB smiles2graph failed for peptide {pid}: {smi!r}") from exc
    return cache


class PyGLoader(PeptideLoader):
    """PyG molecular graph loader inheriting from PeptideLoader."""

    def __init__(
        self,
        split_csv: Path,
        split_k: int,
        target_col: str | None = None,
        rwse_walk_length: int | None = None,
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

        logging.info(
            "PyGLoader: pre-featurising %d peptides via OGB%s...",
            len(table.peptides),
            f" + RWSE(walk={rwse_walk_length})" if rwse_walk_length else "",
        )
        self.pyg_lookup: Dict[int, Data] = _build_pyg_cache(
            table.peptides, rwse_walk_length=rwse_walk_length,
        )

        super().__init__(
            table=table,
            sources=sources,
            clamp_min_absdiff=clamp_min_absdiff,
        )

        logging.info(
            "PyGLoader split=%d: train=%d val=%d test=%d%s",
            split_k, len(self.train_pids), len(self.val_pids), len(self.test_pids),
            f" (target={target_col})" if target_col else "",
        )

    def collate(self, pids: List[int]) -> Batch:
        """Pack a list of pids into one PyG Batch."""
        return Batch.from_data_list([self.pyg_lookup[int(p)] for p in pids])

    def to_device(self, batch: Batch, device: torch.device) -> Batch:
        """Move a collated PyG batch to target device."""
        return batch.to(device)

    def set_train_mode(self) -> None:
        """No-op: PyG 2D featurization is deterministic."""
        pass

    def set_eval_mode(self) -> None:
        """No-op: PyG 2D featurization is deterministic."""
        pass
