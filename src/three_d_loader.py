"""3D featurizer for both Single and Pair training (painn3d backbone).

Loads the preprocessed trajectory cache (built by
``scripts/preprocess_trajectories.py``) and exposes:
  * per-peptide ``(h, x, edges)`` featurization via ``_PerEpochFrameSampler``
    — random-frame sampling at training, deterministic rep-frame at eval.
  * ``collate(pids)`` -> batched dict consumed by PaiNN backbones.
  * Single-style ``iter_peptide_batches(...)`` yielding ``(batch, y)``.
  * mode switching via ``set_train_mode()`` / ``set_eval_mode()``.

Module file name uses ``three_d_`` because Python rejects modules whose
name starts with a digit. The class is named ``Loader3D`` for symmetry
with ``ChempropLoader`` / ``PyGLoader``.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch


# Chemprop MultiHotAtomFeaturizer.v2 dim, baked into the cache by preprocess.
ATOM_FEATURE_DIM = 72


class _PerEpochFrameSampler:
    """Per-peptide multi-frame sampler with train/eval modes.

    Pools frames from ``frame_envs`` (e.g. ``["hexane", "water"]``) into a
    single per-peptide list; each ``__getitem__(pid)`` returns a freshly
    sampled ``(h, x, edges)`` dict for one uniformly-random frame from the
    pool. Atom features ``h`` are env-invariant; only ``x`` (coords) and
    ``edges`` (radius graph at ``cutoff``) vary per frame.

    Modes:
      ``random`` — fresh frame per call (use during training).
      ``rep``    — rep frame of ``frame_envs[0]`` deterministically (eval).
    """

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
    """Concatenate per-peptide ``(h, x, edges)`` for a batch of pids.

    Returns:
        h               (sum_atoms, 72)        float32
        x               (sum_atoms, 3)         float32
        edges           list[Tensor, Tensor]   each (sum_edges,) long
        atom_to_peptide (sum_atoms,)           long, in [0, len(pids))
        n_peptides      int                    len(pids)
    """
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


class Loader3D:
    """3D featurization + role partitioning + (optional) y lookup.

    Loads the trajectory cache + featurizes each peptide via
    ``_PerEpochFrameSampler``. Peptides missing from the cache (e.g. the
    9 known PDB↔HELM Kelly mismatches) are dropped from the pid lists.

    Parameters
    ----------
    split_csv : Path
    split_k : int  in 0..9
    cache_pt : Path
        Trajectory cache from ``scripts/preprocess_trajectories.py``.
    frame_envs : list[str]
        Envs whose frames are pooled for random-mode sampling. The rep
        frame of ``frame_envs[0]`` is used for eval (rep mode).
    cutoff : float
        Radius-graph cutoff in Å.
    frame_seed : int
        Seed for the frame-sampling RNG.
    target_col : str, optional
        Per-peptide regression target column. Required for Single training.
    sources : dict, optional
        Pair-graph source spec. When provided, ``self.edge_pools`` and
        ``self.peptide_source`` are populated for Pair training.
    """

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
        allowed_pids: set[int] | None = None,
        clamp_min_absdiff: float | None = None,
    ) -> None:
        if not 0 <= split_k <= 9:
            raise ValueError(f"split_k must be in 0..9, got {split_k}")
        if not frame_envs:
            raise ValueError("frame_envs must be non-empty")
        for env in frame_envs:
            if env not in ("hexane", "water"):
                raise ValueError(f"frame_envs entry must be 'hexane' or 'water', got {env!r}")

        peptides = pd.read_csv(split_csv)
        if "SMILES" not in peptides.columns or "CycPeptMPDB_ID" not in peptides.columns:
            raise KeyError("split csv missing 'SMILES' or 'CycPeptMPDB_ID'")
        if target_col is not None:
            peptides = peptides.dropna(subset=["SMILES", target_col]).reset_index(drop=True)
            if target_col not in peptides.columns:
                raise KeyError(f"split csv missing target column {target_col!r}")
        else:
            peptides = peptides.reset_index(drop=True)

        if allowed_pids is not None:
            n_before = len(peptides)
            peptides = peptides[
                peptides["CycPeptMPDB_ID"].astype(int).isin(allowed_pids)
            ].reset_index(drop=True)
            logging.info(
                "Loader3D: allowed_pids filter %d -> %d peptides",
                n_before, len(peptides),
            )

        split_col = f"strat_split_{split_k}"
        if split_col not in peptides.columns:
            raise KeyError(f"split csv missing column {split_col!r}")
        bad_roles = set(peptides[split_col]) - {"train", "val", "test"}
        if bad_roles:
            raise ValueError(f"unexpected role values in {split_col}: {bad_roles}")

        peptide_ids = peptides["CycPeptMPDB_ID"].astype(int).tolist()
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

        # Filter out peptides missing from the cache.
        failed_ids = set(peptide_ids) - set(self.peptide_3d_lookup)
        if failed_ids:
            logging.warning(
                "Loader3D: %d peptides missing from cache: %s",
                len(failed_ids), sorted(failed_ids),
            )
        keep_mask = ~peptides["CycPeptMPDB_ID"].astype(int).isin(failed_ids)
        peptides = peptides[keep_mask].reset_index(drop=True)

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
        self.failed_ids: set[int]  = failed_ids   # exposed so Pair can drop incident edges

        self._target_col = target_col
        if target_col is not None:
            self._pid_to_y: dict[int, float] = {
                m["CycPeptMPDB_ID"]: m["y"] for m in self.meta
            }

        self.atom_feature_dim = ATOM_FEATURE_DIM
        self._split_k = split_k
        self._frame_envs = list(frame_envs)
        self._cutoff = cutoff

        logging.info(
            "Loader3D split=%d frame_envs=%s: train=%d val=%d test=%d (dropped %d missing)",
            split_k, frame_envs,
            len(self.train_pids), len(self.val_pids), len(self.test_pids),
            len(failed_ids),
        )

        # Pair-side: load pair-graph + bucket edges by regime, dropping
        # edges incident to peptides missing from the cache.
        if sources is not None:
            from src.pair_edge_sampler import load_edge_pools
            self.edge_pools, self.peptide_source = load_edge_pools(
                split_csv, sources, split_k,
                featurized_pids=set(self.all_pids),
                clamp_min_absdiff=clamp_min_absdiff,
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

    def to_device(self, batch: dict, device) -> dict:
        """Move a collated batch dict to ``device``.

        ``n_peptides`` is a plain int and stays on the host.
        """
        return {
            "h":               batch["h"].to(device),
            "x":               batch["x"].to(device),
            "edges":           [e.to(device) for e in batch["edges"]],
            "atom_to_peptide": batch["atom_to_peptide"].to(device),
            "n_peptides":      batch["n_peptides"],
        }

    def y_tensor(self, pids: list[int]) -> torch.Tensor:
        if self._target_col is None:
            raise RuntimeError("Loader3D: target_col was not set; y_tensor unavailable")
        return torch.tensor(
            [self._pid_to_y[int(p)] for p in pids], dtype=torch.float32,
        )

    def iter_peptide_batches(
        self,
        pids: list[int],
        batch_size: int,
        shuffle: bool,
        seed: int,
    ) -> Iterator[tuple[dict, torch.Tensor]]:
        """Single-style iterator over a list of pids."""
        if self._target_col is None:
            raise RuntimeError(
                "Loader3D.iter_peptide_batches requires target_col at init"
            )
        order = list(pids)
        if shuffle:
            random.Random(seed).shuffle(order)
        for start in range(0, len(order), batch_size):
            chunk = order[start:start + batch_size]
            yield self.collate(chunk), self.y_tensor(chunk)
