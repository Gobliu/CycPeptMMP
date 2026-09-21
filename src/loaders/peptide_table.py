"""Peptide table: single source of truth for peptide metadata, roles, and targets.

A pandas table plus the split bookkeeping every loader needs -- deliberately
not a ``torch.utils.data.Dataset``. The datasets that feed ``DataLoader`` are
``single_dataset.py`` and ``pair_dataset.py``; this module sits underneath
both and knows nothing about batching or featurization.

``PeptideLoader`` owns one of these and delegates its ``*_pids`` properties
straight through; ``ChempropLoader`` and ``PyGLoader`` each build one before
featurizing, so the CSV reading, filtering and role partition happen in exactly
one place regardless of modality.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List, Set, Dict
import pandas as pd
import torch



def held_out_roles(peptides: pd.DataFrame, split_col: str, held_out_source: str) -> pd.Series:
    """Roles for a held-out-library run, derived from a random split column.

    Every peptide of ``held_out_source`` becomes ``test``. In every other
    source ``train`` stays ``train`` while ``val`` and ``test`` both become
    ``val``, so the only peptides ever scored as test are the held-out
    library's, and no peptide is discarded. Running k = 0..9 therefore gives
    ten train/validation partitions of the same held-out experiment.
    """
    if "Source" not in peptides.columns:
        raise KeyError("split csv missing 'Source'; needed to hold out a library")
    held_out = peptides["Source"] == held_out_source
    if not held_out.any():
        raise ValueError(
            f"held_out_source {held_out_source!r} matches no row; "
            f"known: {sorted(set(peptides['Source']))}"
        )
    roles = peptides[split_col].where(peptides[split_col] == "train", "val")
    return roles.where(~held_out, "test")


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

    # -----------------------------------------------------------------------
    # Construction: read -> drop -> restrict -> partition
    #
    # The order of those four steps is load-bearing. Roles are read only after
    # both filters have run, so ``train_pids`` / ``val_pids`` / ``test_pids``
    # can never name a peptide that was dropped for a missing SMILES or
    # excluded by ``allowed_pids`` -- i.e. never a peptide the loader will not
    # go on to featurize.
    # -----------------------------------------------------------------------
    def __init__(
        self,
        split_csv: Path,
        split_k: int,
        target_col: str | None = None,
        allowed_pids: Set[int] | None = None,
        held_out_source: str | None = None,
    ) -> None:
        if not 0 <= split_k <= 9:
            raise ValueError(f"split_k must be in 0..9, got {split_k}")

        peptides = pd.read_csv(split_csv)
        if "SMILES" not in peptides.columns or "CycPeptMPDB_ID" not in peptides.columns:
            raise KeyError("split csv missing 'SMILES' or 'CycPeptMPDB_ID'")

        # A target column is required by Single mode and absent in Pair mode:
        # a pair's label is the edge table's ``pampa_diff``, not a per-peptide
        # value, so ``build_pair_loader`` constructs the table without one. Its
        # absence is what leaves ``_pid_to_y`` empty and ``y_tensor`` unusable.
        if target_col is not None:
            if target_col not in peptides.columns:
                raise KeyError(f"split csv missing target column {target_col!r}")
            peptides = peptides.dropna(subset=["SMILES", target_col]).reset_index(drop=True)
        else:
            peptides = peptides.dropna(subset=["SMILES"]).reset_index(drop=True)

        # Restrict to the pair-graph peptide universe. Single mode passes the
        # union of pair-graph endpoints here so both modes train and evaluate
        # over the same peptides; Pair mode leaves it None.
        if allowed_pids is not None:
            n_before = len(peptides)
            peptides = peptides[
                peptides["CycPeptMPDB_ID"].astype(int).isin(allowed_pids)
            ].reset_index(drop=True)
            logging.info("PeptideTable: allowed_pids filter %d -> %d peptides", n_before, len(peptides))

        # One column per split, so switching folds is a column change rather
        # than a re-partition. Roles are validated up front: an unexpected
        # value would otherwise vanish silently, since the partition below
        # matches on equality and simply omits anything it does not recognise.
        split_col = f"strat_split_{split_k}"
        if split_col not in peptides.columns:
            raise KeyError(f"split csv missing column {split_col!r}")

        bad_roles = set(peptides[split_col]) - {"train", "val", "test"}
        if bad_roles:
            raise ValueError(f"unexpected role values in {split_col}: {bad_roles}")

        if held_out_source is not None:
            peptides[split_col] = held_out_roles(peptides, split_col, held_out_source)

        self.held_out_source = held_out_source
        self.split_k = split_k
        self.split_csv = split_csv
        self.target_col = target_col
        self.split_col = split_col
        self.peptides = peptides

        # ``meta`` is the materialized form everything downstream reads: the
        # pid lists and ``_pid_to_y`` are both views over it, which is why
        # ``filter_pids`` only has to rebuild them from a trimmed ``meta``
        # rather than re-read the CSV.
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

    # -----------------------------------------------------------------------
    # Post-construction narrowing
    # -----------------------------------------------------------------------
    def filter_pids(self, keep_pids: Set[int]) -> None:
        """Filter metadata and role lists to a subset of peptide IDs.

        Intended for narrowing the table after construction, e.g. when a
        featurization cache turns out to cover fewer peptides than the CSV.
        No production code currently calls it -- only ``tests/test_loaders.py``
        -- so treat it as an available hook rather than part of the live path.
        """
        self.meta = [m for m in self.meta if m["CycPeptMPDB_ID"] in keep_pids]
        self.all_pids = [m["CycPeptMPDB_ID"] for m in self.meta]
        self.train_pids = [m["CycPeptMPDB_ID"] for m in self.meta if m["role"] == "train"]
        self.val_pids = [m["CycPeptMPDB_ID"] for m in self.meta if m["role"] == "val"]
        self.test_pids = [m["CycPeptMPDB_ID"] for m in self.meta if m["role"] == "test"]
        if self.target_col is not None:
            self._pid_to_y = {m["CycPeptMPDB_ID"]: m["y"] for m in self.meta}

    # -----------------------------------------------------------------------
    # Accessors -- the surface PeptideLoader re-exports to the training code
    # -----------------------------------------------------------------------
    def y_tensor(self, pids: List[int]) -> torch.Tensor:
        """Return target tensor for a given list of peptide IDs.

        Order follows ``pids``, not table order, so callers can pair the result
        with a shuffled batch (``SinglePeptideDataset.collate`` relies on this).
        """
        if self.target_col is None:
            raise RuntimeError("PeptideTable: target_col was not set; y_tensor unavailable")
        if not self.meta:
            raise RuntimeError("PeptideTable: peptide table is empty after filtering; y_tensor unavailable")
        try:
            return torch.tensor([self._pid_to_y[int(p)] for p in pids], dtype=torch.float32)
        except KeyError as exc:
            raise KeyError(f"PeptideTable: peptide ID {exc.args[0]} not found in target table") from exc

