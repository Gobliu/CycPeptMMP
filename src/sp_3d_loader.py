"""Single-peptide loader for the painn3d backbone.

Per-peptide 3D featurization from the chemprop-72d trajectory cache.
Reuses ``src.mmp_3d_loader._PerEpochFrameSampler`` (frame pool +
random/rep-mode switching + radius-graph build at ``cutoff`` Å) and
``src.mmp_3d_loader.collate_peptides_3d`` (concat (h, x, edges) over
the batch). The only difference vs the MMP 3D loader is the absence
of pair-graph edge enumeration — SP iterates peptides, not pairs.

Public surface mirrors ``src.sp_chemprop_loader.SPChempropLoader`` and
``src.sp_pyg_loader.SPPyGLoader`` so the train script can dispatch
without branching on loader API:

    iter_batches(pids, batch_size, shuffle, seed)
        -> yields (batch_dict, y_tensor)

Mode switching for train vs eval:
    set_train_mode()  -> random-frame sampling (data augmentation)
    set_eval_mode()   -> rep frame of frame_envs[0] (deterministic)
"""

from __future__ import annotations

import logging
import pathlib
import random
from typing import Iterator

import pandas as pd
import torch

from src.mmp_3d_loader import _PerEpochFrameSampler, collate_peptides_3d


class SP3DLoader:
    """Single-peptide 3D loader for the painn3d backbone.

    Parameters
    ----------
    split_csv : Path
        Peptide CSV with ``CycPeptMPDB_ID``, ``SMILES``, ``strat_split_<k>``,
        and the target column. SMILES is unused at training time (PaiNN
        gets ``h`` from the cache), kept only for the per-peptide
        predictions CSV written at end of training.
    target_col : str
        Column name in ``split_csv`` to use as the regression target.
    cache_pt : Path
        Trajectory cache built by ``scripts/preprocess_trajectories.py``;
        same format consumed by ``src.mmp_3d_loader``.
    frame_envs : list[str]
        Envs whose frames are pooled for random-mode sampling. The rep
        frame of ``frame_envs[0]`` is used for eval (rep mode).
    cutoff : float
        Radius-graph cutoff in Å.
    split_k : int
        Index of ``strat_split_<k>`` column to use (0..9).
    frame_seed : int
        Seed for the frame-sampling RNG.
    """

    def __init__(
        self,
        split_csv: pathlib.Path,
        target_col: str,
        cache_pt: pathlib.Path,
        frame_envs: list[str],
        cutoff: float,
        split_k: int,
        frame_seed: int,
    ) -> None:
        if not 0 <= split_k <= 9:
            raise ValueError(f"split_k must be in 0..9, got {split_k}")
        if not frame_envs:
            raise ValueError("frame_envs must be non-empty")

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

        peptide_ids = peptides["CycPeptMPDB_ID"].astype(int).tolist()
        logging.info(
            "SP3DLoader: loading 72-d cache for frame_envs=%s, cutoff=%.1f A...",
            frame_envs, cutoff,
        )
        self.peptide_3d_lookup = _PerEpochFrameSampler(
            cache_path=cache_pt,
            frame_envs=frame_envs,
            cutoff=cutoff,
            kelly_ids=peptide_ids,
            seed=frame_seed,
        )

        failed_ids = set(peptide_ids) - set(self.peptide_3d_lookup)
        if failed_ids:
            logging.warning(
                "SP3DLoader: %d peptides missing from cache: %s",
                len(failed_ids), sorted(failed_ids),
            )

        # Drop CSV rows whose peptide is missing from the cache, so the
        # role-partitioned pid lists are immediately usable.
        keep_mask = ~peptides["CycPeptMPDB_ID"].astype(int).isin(failed_ids)
        peptides = peptides[keep_mask].reset_index(drop=True)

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
            "SP3DLoader split=%d frame_envs=%s: train=%d val=%d test=%d (dropped %d missing)",
            split_k, frame_envs,
            len(self.train_pids), len(self.val_pids), len(self.test_pids),
            len(failed_ids),
        )

    def set_train_mode(self) -> None:
        """Random-frame sampling — used in train_one_epoch."""
        self.peptide_3d_lookup.set_mode("random")

    def set_eval_mode(self) -> None:
        """Deterministic rep frame — used in val / write_predictions."""
        self.peptide_3d_lookup.set_mode("rep")

    def iter_batches(
        self,
        pids: list[int],
        batch_size: int,
        shuffle: bool,
        seed: int,
    ) -> Iterator[tuple[dict, torch.Tensor]]:
        """Yield ``(batch_dict, y_tensor)`` over ``pids``.

        ``batch_dict`` has the same shape returned by
        ``src.mmp_3d_loader.collate_peptides_3d``:
            h               (sum_atoms, 72)
            x               (sum_atoms, 3)
            edges           list[Tensor, Tensor]
            atom_to_peptide (sum_atoms,)
            n_peptides      int
        """
        order = list(pids)
        if shuffle:
            random.Random(seed).shuffle(order)
        for start in range(0, len(order), batch_size):
            chunk = order[start:start + batch_size]
            batch = collate_peptides_3d(self.peptide_3d_lookup, chunk)
            y = torch.tensor(
                [self._pid_to_y[int(p)] for p in chunk], dtype=torch.float32,
            )
            yield batch, y
