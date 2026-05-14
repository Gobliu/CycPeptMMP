"""Single-peptide loader for chemprop2d backbone.

Pre-featurizes every peptide once via chemprop's
``SimpleMoleculeMolGraphFeaturizer`` and yields
``(BatchMolGraph, y_tensor)`` batches per epoch. No pair sampling —
each peptide is a single training example.

Parallel to ``src.sp_pyg_loader`` (PyG featurization for the other 3
SP backbones). Mirrors the per-peptide featurization in
``src.mmp_chemprop_loader.PeptidePairGraphLoader`` but skips
pair-graph edge enumeration and regime bucketing.

chemprop / rdkit imports are at module level — this file must run
inside an env where chemprop is installed (``mmp-unified``).
"""

from __future__ import annotations

import logging
import pathlib
import random
from typing import Iterator

import numpy as np
import pandas as pd
import torch
from chemprop.data import BatchMolGraph
from chemprop.data.molgraph import MolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from rdkit import Chem


# ---------------------------------------------------------------------------
# Per-peptide featurization
# ---------------------------------------------------------------------------
def _build_molgraph_cache(
    peptides: pd.DataFrame,
) -> dict[int, MolGraph]:
    """Pre-featurize each peptide SMILES once to a chemprop MolGraph.

    ``peptides`` needs ``CycPeptMPDB_ID`` and ``SMILES`` columns.
    Raises if any SMILES fails to parse with RDKit.
    """
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    cache: dict[int, MolGraph] = {}
    for pid, smi in zip(peptides["CycPeptMPDB_ID"], peptides["SMILES"]):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"RDKit failed to parse SMILES for peptide {pid}: {smi!r}")
        cache[int(pid)] = featurizer(mol)
    return cache


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------
class SPChempropLoader:
    """Single-peptide chemprop loader.

    Reads a peptide CSV, featurizes every SMILES once via chemprop's
    featurizer, and partitions by split role (``train`` / ``val`` /
    ``test``) using ``strat_split_<k>`` from the CSV.

    Public surface:
      ``meta``         list of per-peptide metadata dicts in CSV order
                       (``CycPeptMPDB_ID``, ``SMILES``, ``y``, ``role``)
      ``train_pids``   list[int] — peptide IDs in the train split
      ``val_pids``     list[int]
      ``test_pids``    list[int]
      ``molgraph_lookup``  dict[int, MolGraph]

    Use ``iter_batches(pids, batch_size, shuffle, seed)`` to get a
    ``(BatchMolGraph, y_tensor)`` iterator.
    """

    def __init__(
        self,
        split_csv: pathlib.Path,
        target_col: str,
        split_k: int,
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
            "SPChempropLoader: featurising %d peptides via chemprop...",
            len(peptides),
        )
        self.molgraph_lookup: dict[int, MolGraph] = _build_molgraph_cache(peptides)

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

        self._pid_to_y: dict[int, float] = {m["CycPeptMPDB_ID"]: m["y"] for m in self.meta}
        logging.info(
            "SPChempropLoader split=%d: train=%d val=%d test=%d",
            split_k, len(self.train_pids), len(self.val_pids), len(self.test_pids),
        )

    def iter_batches(
        self,
        pids: list[int],
        batch_size: int,
        shuffle: bool,
        seed: int,
    ) -> Iterator[tuple[BatchMolGraph, torch.Tensor]]:
        """Yield ``(BatchMolGraph, y_tensor)`` batches over ``pids``.

        With ``shuffle=True`` each epoch produces a fresh shuffle seeded
        from ``seed`` (so two consecutive calls give the same order; the
        train-loop caller is expected to vary ``seed`` per epoch).
        """
        order = list(pids)
        if shuffle:
            random.Random(seed).shuffle(order)
        for start in range(0, len(order), batch_size):
            chunk = order[start:start + batch_size]
            mol_graphs = [self.molgraph_lookup[int(p)] for p in chunk]
            y = torch.tensor(
                [self._pid_to_y[int(p)] for p in chunk], dtype=torch.float32,
            )
            yield BatchMolGraph(mol_graphs), y
