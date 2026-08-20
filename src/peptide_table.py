"""Peptide table: single source of truth for peptide metadata, roles, and targets."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List, Set, Dict
import pandas as pd
import torch


class PeptideTable:
    """Loads and manages peptide split metadata, role partitions, and regression targets.

    Attributes:
        split_k: The split index (0..9).
        target_col: Target column name (e.g., 'PAMPA_norm') if provided.
        peptides: The filtered pandas DataFrame.
        meta: List of metadata dicts per peptide.
        all_pids: List of all peptide CycPeptMPDB_IDs in the table.
        train_pids: List of CycPeptMPDB_IDs in the 'train' role.
        val_pids: List of CycPeptMPDB_IDs in the 'val' role.
        test_pids: List of CycPeptMPDB_IDs in the 'test' role.
    """

    def __init__(
        self,
        split_csv: Path,
        split_k: int,
        target_col: str | None = None,
        allowed_pids: Set[int] | None = None,
    ) -> None:
        if not 0 <= split_k <= 9:
            raise ValueError(f"split_k must be in 0..9, got {split_k}")

        peptides = pd.read_csv(split_csv)
        if "SMILES" not in peptides.columns or "CycPeptMPDB_ID" not in peptides.columns:
            raise KeyError("split csv missing 'SMILES' or 'CycPeptMPDB_ID'")

        if target_col is not None:
            if target_col not in peptides.columns:
                raise KeyError(f"split csv missing target column {target_col!r}")
            peptides = peptides.dropna(subset=["SMILES", target_col]).reset_index(drop=True)
        else:
            peptides = peptides.dropna(subset=["SMILES"]).reset_index(drop=True)

        if allowed_pids is not None:
            n_before = len(peptides)
            peptides = peptides[
                peptides["CycPeptMPDB_ID"].astype(int).isin(allowed_pids)
            ].reset_index(drop=True)
            logging.info("PeptideTable: allowed_pids filter %d -> %d peptides", n_before, len(peptides))

        split_col = f"strat_split_{split_k}"
        if split_col not in peptides.columns:
            raise KeyError(f"split csv missing column {split_col!r}")

        bad_roles = set(peptides[split_col]) - {"train", "val", "test"}
        if bad_roles:
            raise ValueError(f"unexpected role values in {split_col}: {bad_roles}")

        self.split_k = split_k
        self.split_csv = split_csv
        self.target_col = target_col
        self.split_col = split_col
        self.peptides = peptides

        self.meta: List[Dict[str, Any]] = [
            {
                "CycPeptMPDB_ID": int(row["CycPeptMPDB_ID"]),
                "SMILES": row["SMILES"],
                "role": row[split_col],
                **({"y": float(row[target_col])} if target_col is not None else {}),
            }
            for _, row in peptides.iterrows()
        ]

        self.all_pids: List[int] = [m["CycPeptMPDB_ID"] for m in self.meta]
        self.train_pids: List[int] = [m["CycPeptMPDB_ID"] for m in self.meta if m["role"] == "train"]
        self.val_pids: List[int] = [m["CycPeptMPDB_ID"] for m in self.meta if m["role"] == "val"]
        self.test_pids: List[int] = [m["CycPeptMPDB_ID"] for m in self.meta if m["role"] == "test"]

        self._pid_to_y: Dict[int, float] = {}
        if target_col is not None:
            self._pid_to_y = {m["CycPeptMPDB_ID"]: m["y"] for m in self.meta}

    def filter_pids(self, keep_pids: Set[int]) -> None:
        """Filter metadata and role lists to a subset of peptide IDs (e.g. after cache check)."""
        self.meta = [m for m in self.meta if m["CycPeptMPDB_ID"] in keep_pids]
        self.all_pids = [m["CycPeptMPDB_ID"] for m in self.meta]
        self.train_pids = [m["CycPeptMPDB_ID"] for m in self.meta if m["role"] == "train"]
        self.val_pids = [m["CycPeptMPDB_ID"] for m in self.meta if m["role"] == "val"]
        self.test_pids = [m["CycPeptMPDB_ID"] for m in self.meta if m["role"] == "test"]
        if self.target_col is not None:
            self._pid_to_y = {m["CycPeptMPDB_ID"]: m["y"] for m in self.meta}

    def y_tensor(self, pids: List[int]) -> torch.Tensor:
        """Return target tensor for a given list of peptide IDs."""
        if not self._pid_to_y:
            raise RuntimeError("PeptideTable: target_col was not set; y_tensor unavailable")
        return torch.tensor([self._pid_to_y[int(p)] for p in pids], dtype=torch.float32)

    def smiles_lookup(self) -> Dict[int, str]:
        """Return mapping from CycPeptMPDB_ID -> SMILES string."""
        return {m["CycPeptMPDB_ID"]: m["SMILES"] for m in self.meta}
