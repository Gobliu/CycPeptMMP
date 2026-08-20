"""3D featurizer for Single and Pair training (painn3d backbone)."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd
import torch

from src.base_loader import PeptideLoader
from src.peptide_table import PeptideTable

# Chemprop MultiHotAtomFeaturizer.v2 dim, baked into the cache by preprocess.
ATOM_FEATURE_DIM = 72


class _PerEpochFrameSampler:
    """Per-peptide multi-frame sampler with train/eval modes."""

    def __init__(
        self,
        cache_path: Path,
        frame_envs: list[str],
        cutoff: float,
        kelly_ids: list[int],
        seed: int,
    ) -> None:
        raw = torch.load(cache_path, weights_only=False)
        for env in frame_envs:
            if env not in raw["envs"]:
                raise ValueError(
                    f"env {env!r} not in cache (available: {raw['envs']})"
                )
        eval_env = frame_envs[0]

        by_id = {int(m["CycPeptMPDB_ID"]): m for m in raw["molecules"]}
        self.cutoff = cutoff
        self.frame_envs = list(frame_envs)
        self.eval_env = eval_env
        self._mode = "random"
        self._rng = random.Random(seed)

        self._per_peptide: dict[int, dict] = {}
        for pid in kelly_ids:
            m = by_id.get(int(pid))
            if m is None:
                continue
            pooled = []
            for env in frame_envs:
                pooled.extend(m["envs"][env])
            rep_idx_1b = int(m["rep_frame_idxs"][eval_env])
            n_eval = len(m["envs"][eval_env])
            if not 1 <= rep_idx_1b <= n_eval:
                raise ValueError(
                    f"pid {pid}: rep_frame_idx {rep_idx_1b} out of range "
                    f"1..{n_eval} for env {eval_env}"
                )
            rep_dist, rep_coords = m["envs"][eval_env][rep_idx_1b - 1]
            self._per_peptide[int(pid)] = {
                "h":          m["node_feat"].astype(np.float32),
                "frames":     pooled,
                "rep_dist":   rep_dist,
                "rep_coords": rep_coords,
            }

    def set_mode(self, mode: str) -> None:
        if mode not in ("random", "rep"):
            raise ValueError(f"mode must be 'random' or 'rep', got {mode!r}")
        self._mode = mode

    @property
    def mode(self) -> str:
        return self._mode

    def __contains__(self, pid) -> bool:
        return int(pid) in self._per_peptide

    def __iter__(self):
        return iter(self._per_peptide)

    def keys(self):
        return self._per_peptide.keys()

    def __len__(self) -> int:
        return len(self._per_peptide)

    def __getitem__(self, pid) -> dict:
        d = self._per_peptide[int(pid)]
        if self._mode == "rep":
            dist, coords = d["rep_dist"], d["rep_coords"]
        else:
            dist, coords = d["frames"][self._rng.randrange(len(d["frames"]))]
        mask = (dist < self.cutoff) & (dist > 0.0)
        src, dst = np.where(mask)
        edges = np.stack([src, dst], axis=1).astype(np.int64)
        return {
            "h":     d["h"],
            "x":     coords.astype(np.float32),
            "edges": edges,
        }


def collate_peptides_3d(
    peptide_3d_lookup,
    pids: list[int],
) -> dict[str, torch.Tensor]:
    """Concatenate per-peptide (h, x, edges) for a batch of pids."""
    hs, xs, edge_pairs, atom_to_pep = [], [], [], []
    atom_offset = 0
    for pep_idx, pid in enumerate(pids):
        d = peptide_3d_lookup[int(pid)]
        n = d["h"].shape[0]
        hs.append(torch.from_numpy(d["h"]))
        xs.append(torch.from_numpy(d["x"]))
        edge_pairs.append(torch.from_numpy(d["edges"]) + atom_offset)
        atom_to_pep.append(torch.full((n,), pep_idx, dtype=torch.long))
        atom_offset += n

    h_cat = torch.cat(hs, dim=0)
    x_cat = torch.cat(xs, dim=0)
    edges_cat = torch.cat(edge_pairs, dim=0)
    atom_to_pep_cat = torch.cat(atom_to_pep, dim=0)
    return {
        "h":               h_cat,
        "x":               x_cat,
        "edges":           [edges_cat[:, 0].contiguous(), edges_cat[:, 1].contiguous()],
        "atom_to_peptide": atom_to_pep_cat,
        "n_peptides":      len(pids),
    }


class Loader3D(PeptideLoader):
    """3D featurization + role partitioning + (optional) y lookup."""

    def __init__(
        self,
        split_csv: Path,
        split_k: int,
        cache_pt: Path,
        frame_envs: list[str],
        cutoff: float,
        frame_seed: int,
        target_col: str | None = None,
        sources: dict[str, dict] | None = None,
        allowed_pids: Set[int] | None = None,
        clamp_min_absdiff: float | None = None,
    ) -> None:
        if not frame_envs:
            raise ValueError("frame_envs must be non-empty")
        for env in frame_envs:
            if env not in ("hexane", "water"):
                raise ValueError(f"frame_envs entry must be 'hexane' or 'water', got {env!r}")

        table = PeptideTable(
            split_csv=split_csv,
            split_k=split_k,
            target_col=target_col,
            allowed_pids=allowed_pids,
        )

        peptide_ids = table.all_pids
        logging.info(
            "Loader3D: loading 72-d cache for frame_envs=%s, cutoff=%.1f Å...",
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
                "Loader3D: %d peptides missing from cache: %s",
                len(failed_ids), sorted(failed_ids),
            )
            table.filter_pids(set(peptide_ids) - failed_ids)

        self.failed_ids: Set[int] = failed_ids
        self.atom_feature_dim = ATOM_FEATURE_DIM
        self._frame_envs = list(frame_envs)
        self._cutoff = cutoff

        super().__init__(
            table=table,
            sources=sources,
            clamp_min_absdiff=clamp_min_absdiff,
        )

        logging.info(
            "Loader3D split=%d frame_envs=%s: train=%d val=%d test=%d (dropped %d missing)",
            split_k, frame_envs,
            len(self.train_pids), len(self.val_pids), len(self.test_pids),
            len(failed_ids),
        )

    def set_train_mode(self) -> None:
        """Random-frame sampling (training)."""
        self.peptide_3d_lookup.set_mode("random")

    def set_eval_mode(self) -> None:
        """Deterministic rep-frame (eval / write_predictions)."""
        self.peptide_3d_lookup.set_mode("rep")

    def collate(self, pids: list[int]) -> dict:
        """Pack a list of pids into one 3D batch dict."""
        return collate_peptides_3d(self.peptide_3d_lookup, pids)

    def to_device(self, batch: dict, device: torch.device) -> dict:
        """Move a collated batch dict to device."""
        return {
            "h":               batch["h"].to(device),
            "x":               batch["x"].to(device),
            "edges":           [e.to(device) for e in batch["edges"]],
            "atom_to_peptide": batch["atom_to_peptide"].to(device),
            "n_peptides":      batch["n_peptides"],
        }
