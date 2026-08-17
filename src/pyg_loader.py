"""PyG / OGB featurizer for both Single and Pair training.

Per-peptide featurization via OGB ``smiles2graph`` (9-d atom feats incl.
chirality + 3-d bond feats incl. E/Z stereo), optionally attaching
Random Walk Structural Encoding (RWSE) per atom as ``data.random_walk_pe``
for the graphgps backbone.

Same role-as-``src.chemprop_loader``: this file is the featurizer; Pair
edge-sampling lives in ``src.pair_edge_sampler`` and is wired via
``loader.collate``.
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


def smiles_to_pyg_data(smi: str) -> Data:
    """Featurize one SMILES via OGB ``smiles2graph`` into a PyG ``Data``.

    Atom feats: (N, 9) long. Bond feats: (E, 3) long.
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
    """Pre-featurize every peptide once. Attaches ``random_walk_pe`` when
    ``rwse_walk_length`` is set (graphgps backbone)."""
    rwse_transform = None
    if rwse_walk_length is not None:
        if rwse_walk_length <= 0:
            raise ValueError(
                f"rwse_walk_length must be > 0; got {rwse_walk_length}"
            )
        from torch_geometric.transforms import AddRandomWalkPE
        # Default attr_name is 'random_walk_pe' — same as Pair-side, so the
        # graphgps backbone reads the same attribute regardless of pipeline.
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


class PyGLoader:
    """PyG featurization + role partitioning + (optional) y lookup
    + (optional) Pair edge pools.

    Parameters
    ----------
    split_csv : Path
        Multi-source per-peptide CSV.
    split_k : int  in 0..9.
    target_col : str, optional
        Per-peptide regression target column. Required for Single training.
    rwse_walk_length : int, optional
        When set, each peptide's ``Data`` gets a ``random_walk_pe`` field
        of shape ``(num_nodes, rwse_walk_length)`` for graphgps.
    sources : dict, optional
        Pair-graph source spec. When provided, ``self.edge_pools`` and
        ``self.peptide_source`` are populated for Pair training.
    """

    def __init__(
        self,
        split_csv: Path,
        split_k: int,
        target_col: str | None = None,
        rwse_walk_length: int | None = None,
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
                "PyGLoader: allowed_pids filter %d -> %d peptides",
                n_before, len(peptides),
            )

        split_col = f"strat_split_{split_k}"
        if split_col not in peptides.columns:
            raise KeyError(f"split csv missing column {split_col!r}")

        bad_roles = set(peptides[split_col]) - {"train", "val", "test"}
        if bad_roles:
            raise ValueError(f"unexpected role values in {split_col}: {bad_roles}")

        logging.info(
            "PyGLoader: pre-featurising %d peptides via OGB%s...",
            len(peptides),
            f" + RWSE(walk={rwse_walk_length})" if rwse_walk_length else "",
        )
        self.pyg_lookup: dict[int, Data] = _build_pyg_cache(
            peptides, rwse_walk_length=rwse_walk_length,
        )
        self.smiles_lookup: dict[int, str] = dict(
            zip(peptides["CycPeptMPDB_ID"].astype(int), peptides["SMILES"])
        )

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
            "PyGLoader split=%d: train=%d val=%d test=%d%s",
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
    # Collate / y lookup
    # -----------------------------------------------------------------------
    def collate(self, pids: list[int]) -> Batch:
        """Pack a list of pids into one PyG ``Batch`` (positions follow input order)."""
        return Batch.from_data_list([self.pyg_lookup[int(p)] for p in pids])

    def to_device(self, batch: Batch, device) -> Batch:
        """Move a collated batch to ``device``."""
        return batch.to(device)

    def set_train_mode(self) -> None:
        """No-op: PyG featurization is deterministic (no per-epoch resampling)."""

    def set_eval_mode(self) -> None:
        """No-op: PyG featurization is deterministic (no per-epoch resampling)."""

    def y_tensor(self, pids: list[int]) -> torch.Tensor:
        if self._target_col is None:
            raise RuntimeError("PyGLoader: target_col was not set; y_tensor unavailable")
        return torch.tensor(
            [self._pid_to_y[int(p)] for p in pids], dtype=torch.float32,
        )

    def iter_peptide_batches(
        self,
        pids: list[int],
        batch_size: int,
        shuffle: bool,
        seed: int,
    ) -> Iterator[tuple[Batch, torch.Tensor]]:
        """Single-style iterator over a list of pids."""
        if self._target_col is None:
            raise RuntimeError(
                "PyGLoader.iter_peptide_batches requires target_col at init"
            )
        order = list(pids)
        if shuffle:
            random.Random(seed).shuffle(order)
        for start in range(0, len(order), batch_size):
            chunk = order[start:start + batch_size]
            yield self.collate(chunk), self.y_tensor(chunk)
