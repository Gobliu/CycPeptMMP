"""Single-peptide loader for PyG-based backbones (attentivefp / gin_vn /
graphgps).

Pre-featurizes every peptide once via OGB ``smiles2graph`` and yields
``(PyG Batch, y_tensor)`` batches per epoch. No pair sampling — each
peptide is a single training example.

Parallel to ``src.sp_chemprop_loader`` (chemprop ``BatchMolGraph``).
Mirrors the per-peptide featurization in
``src.mmp_pyg_loader.PeptidePairGraphPyGLoader`` but skips
pair-graph edge enumeration and regime bucketing.

For graphgps, pass ``rwse_walk_length`` to add a per-atom
random-walk positional encoding as ``data.pe`` (matches the contract
of ``src.sp_models.GraphGPSBaseline``).
"""

from __future__ import annotations

import logging
import pathlib
import random
from typing import Iterator

import pandas as pd
import torch
from ogb.utils.mol import smiles2graph
from torch_geometric.data import Batch, Data


# ---------------------------------------------------------------------------
# Per-peptide featurization
# ---------------------------------------------------------------------------
def _smiles_to_pyg_data(smi: str, y: float) -> Data:
    """OGB-featurize one SMILES into a PyG ``Data`` with target attached."""
    g = smiles2graph(smi)
    return Data(
        x=torch.from_numpy(g["node_feat"]).long(),
        edge_index=torch.from_numpy(g["edge_index"]).long(),
        edge_attr=torch.from_numpy(g["edge_feat"]).long(),
        num_nodes=int(g["num_nodes"]),
        y=torch.tensor([y], dtype=torch.float32),
    )


def _build_pyg_cache(
    peptides: pd.DataFrame,
    target_col: str,
    rwse_walk_length: int | None = None,
) -> dict[int, Data]:
    """Pre-featurize each peptide once. Optionally attach RWSE per atom
    as ``data.pe`` of shape ``(num_nodes, rwse_walk_length)`` for the
    graphgps backbone.
    """
    rwse_transform = None
    if rwse_walk_length is not None:
        if rwse_walk_length <= 0:
            raise ValueError(
                f"rwse_walk_length must be > 0; got {rwse_walk_length}"
            )
        from torch_geometric.transforms import AddRandomWalkPE
        # Default attr_name is `random_walk_pe`, matching the MMP loader so
        # both pipelines feed the same `_GraphGPSBackbone.forward`.
        rwse_transform = AddRandomWalkPE(walk_length=rwse_walk_length)
    cache: dict[int, Data] = {}
    for pid, smi, y in zip(
        peptides["CycPeptMPDB_ID"], peptides["SMILES"], peptides[target_col],
    ):
        try:
            data = _smiles_to_pyg_data(smi, float(y))
            if rwse_transform is not None:
                data = rwse_transform(data)
            cache[int(pid)] = data
        except Exception as exc:
            raise ValueError(
                f"OGB smiles2graph failed for peptide {pid}: {smi!r}"
            ) from exc
    return cache


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------
class SPPyGLoader:
    """Single-peptide PyG loader.

    Reads a peptide CSV, featurizes every SMILES once via OGB, and
    partitions by ``strat_split_<k>``. Public interface mirrors
    ``src.sp_chemprop_loader.SPChempropLoader`` so the train script can
    dispatch on backbone kind without branching on loader API.

    Public surface:
      ``meta``           list of per-peptide metadata dicts in CSV order
      ``train_pids``     list[int]
      ``val_pids``       list[int]
      ``test_pids``      list[int]
      ``all_pids``       list[int]
      ``pyg_lookup``     dict[int, Data]

    ``iter_batches(pids, batch_size, shuffle, seed)`` yields
    ``(PyG Batch, y_tensor)``.
    """

    def __init__(
        self,
        split_csv: pathlib.Path,
        target_col: str,
        split_k: int,
        rwse_walk_length: int | None = None,
    ) -> None:
        if not 0 <= split_k <= 9:
            raise ValueError(f"split_k must be in 0..9, got {split_k}")
        peptides = pd.read_csv(split_csv).dropna(subset=["SMILES", target_col])
        peptides = peptides.reset_index(drop=True)
        for col in ("SMILES", "CycPeptMPDB_ID", target_col):
            if col not in peptides.columns:
                raise KeyError(f"split csv missing {col!r}")
        split_col = f"strat_split_{split_k}"
        if split_col not in peptides.columns:
            raise KeyError(f"split csv missing {split_col!r}")

        bad_roles = set(peptides[split_col]) - {"train", "val", "test"}
        if bad_roles:
            raise ValueError(f"unexpected role values in {split_col}: {bad_roles}")

        logging.info(
            "SPPyGLoader: featurising %d peptides via OGB%s...",
            len(peptides),
            f" + RWSE(walk={rwse_walk_length})" if rwse_walk_length else "",
        )
        self.pyg_lookup: dict[int, Data] = _build_pyg_cache(
            peptides, target_col, rwse_walk_length=rwse_walk_length,
        )

        self.meta: list[dict] = [
            {
                "CycPeptMPDB_ID": int(row["CycPeptMPDB_ID"]),
                "SMILES":         row["SMILES"],
                "y":              float(row[target_col]),
                "role":           row[split_col],
            }
            for _, row in peptides.iterrows()
        ]

        self.all_pids: list[int]   = [m["CycPeptMPDB_ID"] for m in self.meta]
        self.train_pids: list[int] = [m["CycPeptMPDB_ID"] for m in self.meta if m["role"] == "train"]
        self.val_pids: list[int]   = [m["CycPeptMPDB_ID"] for m in self.meta if m["role"] == "val"]
        self.test_pids: list[int]  = [m["CycPeptMPDB_ID"] for m in self.meta if m["role"] == "test"]
        logging.info(
            "SPPyGLoader split=%d: train=%d val=%d test=%d",
            split_k, len(self.train_pids), len(self.val_pids), len(self.test_pids),
        )

    def iter_batches(
        self,
        pids: list[int],
        batch_size: int,
        shuffle: bool,
        seed: int,
    ) -> Iterator[tuple[Batch, torch.Tensor]]:
        """Yield ``(PyG Batch, y_tensor)`` batches over ``pids``.

        ``y_tensor`` is detached from the batch (``shape (B,)``); the
        train loop uses it directly for the MSE loss without touching
        ``batch.y``.
        """
        order = list(pids)
        if shuffle:
            random.Random(seed).shuffle(order)
        for start in range(0, len(order), batch_size):
            chunk = order[start:start + batch_size]
            data_list = [self.pyg_lookup[int(p)] for p in chunk]
            batch = Batch.from_data_list(data_list)
            y = batch.y.view(-1)
            yield batch, y
