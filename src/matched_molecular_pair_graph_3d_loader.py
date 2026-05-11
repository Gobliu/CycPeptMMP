"""Loader for the 3D pair-graph training pipeline (PaiNN backbone).

Mirror of ``src/matched_molecular_pair_graph_loader.py`` (chemprop / 2D), but
each peptide is featurized as ``(h, x, edges)`` for a 3D backbone:
  - ``h``     (N_atoms, 72)  chemprop MultiHotAtomFeaturizer.v2 features
                             (read directly from the preprocessed cache).
  - ``x``     (N_atoms, 3)   coordinates from the rep frame in the cache.
  - ``edges`` (n_edges, 2)   undirected radius graph at ``cutoff`` Å, built
                             at load time from the cache's per-frame ``dist``.

The 72-d ``node_feat`` is baked into the cache by
``scripts/preprocess_trajectories.py``; this loader does NO featurization
work and has no chemprop dependency. Peptides excluded from the cache (the
9 known PDB↔HELM mismatches in
``docs/data-analysis/kelly-pdb-helm-mismatch.md``) are dropped via
incident-edge filtering, identical to the previous failure path.

Edge / regime / sampling logic is identical to the 2D loader.
"""

import logging
import random
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch

# Chemprop MultiHotAtomFeaturizer.v2 dim, baked into the cache by preprocess.
ATOM_FEATURE_DIM = 72


# (role_i, role_j) -> regime label, or None for dropped (val<->test cross).
_REGIME = {
    ("train", "train"): "R1",
    ("train", "val"):   "R2_val",
    ("val",   "train"): "R2_val",
    ("train", "test"):  "R2_test",
    ("test",  "train"): "R2_test",
    ("val",   "val"):   "R3_val",
    ("test",  "test"):  "R3_test",
    ("val",   "test"):  None,
    ("test",  "val"):   None,
}

REGIMES = ("R1", "R2_val", "R2_test", "R3_val", "R3_test")


class _PerEpochFrameSampler:
    """Per-peptide multi-frame sampler with train/eval modes.

    Pools frames from ``frame_envs`` (e.g. ``["hexane", "water"]``) into a
    single per-peptide list; each ``__getitem__(pid)`` call returns a
    freshly-sampled ``(h, x, edges)`` dict for one uniformly-random frame
    from the pool. Atom features ``h`` are env-invariant (baked in by
    preprocess); only ``x`` (coords) and ``edges`` (radius graph at
    ``cutoff``) vary per frame.

    Modes:
      'random' (default at construction) — each call samples a fresh frame
        via the internal RNG. Use during training as data augmentation.
      'rep' — each call returns the rep frame of ``frame_envs[0]``
        deterministically. Use during evaluation so val/test metrics don't
        depend on per-call sampling RNG.

    Implements the dict-like interface (``__getitem__``, ``__contains__``,
    ``keys``, ``__iter__``, ``__len__``) so it's a drop-in replacement for
    the previous static ``peptide_3d_lookup`` dict.

    Peptides in ``kelly_ids`` but missing from the cache (e.g., the 9
    known-bad Kelly IDs excluded at preprocess time) are silently absent
    from the sampler — the caller drops incident pair-graph edges via the
    standard "missing-from-cache" path.
    """

    def __init__(
        self,
        cache_path: Path,
        frame_envs: list[str],
        cutoff: float,
        kelly_ids: list[int],
        seed: int,
    ):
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
            # Pool frames across all frame_envs into one flat list.
            pooled = []
            for env in frame_envs:
                pooled.extend(m["envs"][env])
            # Rep frame for 'rep' mode (1-based -> 0-based in eval_env's list).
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


class PeptidePairGraph3DLoader:
    """Loads kelly_data_split.csv + kelly_pair_graph.pkl + the 72-d 3D cache.

    Wires a ``_PerEpochFrameSampler`` over the cache: at training time each
    peptide call returns a uniformly-random frame from the pool of all
    ``frame_envs`` frames (e.g. 100 hexane + 100 water = 200 frames per
    peptide); for evaluation, set ``loader.peptide_3d_lookup.set_mode('rep')``
    to return the rep frame of ``frame_envs[0]`` deterministically.

    Pair edges incident to a peptide that is missing from the cache (e.g.,
    one of the 9 Kelly IDs excluded in preprocess) are dropped before regime
    bucketing.

    Parameters
    ----------
    split_csv : Path
        kelly_data_split.csv (with `kelly_split_<k>` column).
    graph_pkl : Path
        kelly_pair_graph.pkl (edge list with id_i, id_j, pampa_diff, zone, ...).
    cache_pt : Path
        Path to the 72-d cache, e.g.
        ``data/kelly_data_split_hexane+water_noH_chemprop72d.pt``.
    frame_envs : list[str]
        Envs whose frames are pooled for random-mode sampling. The rep frame
        of ``frame_envs[0]`` is used for 'rep' mode (eval).
    cutoff : float
        Radius-graph cutoff in Å.
    split_k : int
        Which `kelly_split_<k>` column to use, k in 0..9.
    frame_seed : int
        Seed for the per-epoch frame-sampling RNG.
    """

    def __init__(
        self,
        split_csv: Path,
        sources: dict[str, dict],
        cache_pt: Path,
        frame_envs: list[str],
        cutoff: float,
        split_k: int,
        frame_seed: int,
    ):
        if not 0 <= split_k <= 9:
            raise ValueError(f"split_k must be in 0..9, got {split_k}")
        if not frame_envs:
            raise ValueError("frame_envs must be non-empty")
        for env in frame_envs:
            if env not in ("hexane", "water"):
                raise ValueError(f"frame_envs entry must be 'hexane' or 'water', got {env!r}")

        # Local imports of the validation/loader helpers from the 2D loader,
        # which live in the same package.
        from src.matched_molecular_pair_graph_loader import (
            _validate_sources, _load_and_filter_source,
        )
        _validate_sources(sources)

        peptides = pd.read_csv(split_csv)

        logging.info("PeptidePairGraph3DLoader: loading %d source(s)...", len(sources))
        edge_frames = [
            _load_and_filter_source(name, Path(cfg["graph_pkl"]), cfg["pair_dist_cutoff"])
            for name, cfg in sources.items()
        ]
        edges = pd.concat(edge_frames, ignore_index=True, sort=False)
        logging.info("  combined edges across sources: %d", len(edges))

        peptide_ids = peptides["CycPeptMPDB_ID"].astype(int).tolist()
        logging.info(
            "PeptidePairGraph3DLoader: loading 72-d cache for frame_envs=%s, cutoff=%.1f Å...",
            frame_envs, cutoff,
        )
        self.peptide_3d_lookup = _PerEpochFrameSampler(
            cache_path=cache_pt,
            frame_envs=frame_envs,
            cutoff=cutoff,
            kelly_ids=peptide_ids,   # arg name retained for back-compat with sampler internals
            seed=frame_seed,
        )
        failed_ids = set(peptide_ids) - set(self.peptide_3d_lookup)
        if failed_ids:
            logging.warning(
                "PeptidePairGraph3DLoader: %d peptides missing from cache: %s",
                len(failed_ids), sorted(failed_ids),
            )

        # Per-peptide role under split_k
        role_col = f"strat_split_{split_k}"
        if role_col not in peptides.columns:
            raise KeyError(f"split csv missing column {role_col!r}")
        roles: dict[int, str] = dict(
            zip(peptides["CycPeptMPDB_ID"].astype(int), peptides[role_col])
        )
        bad_roles = set(roles.values()) - {"train", "val", "test"}
        if bad_roles:
            raise ValueError(f"unexpected role values in {role_col}: {bad_roles}")

        # Drop edges incident to a missing peptide BEFORE regime bucketing,
        # so per-regime sizes reflect the actually-trainable pool.
        n_edges_before = len(edges)
        keep = ~(edges["id_i"].isin(failed_ids) | edges["id_j"].isin(failed_ids))
        edges = edges[keep].reset_index(drop=True)
        n_edges_dropped_for_missing = n_edges_before - len(edges)

        # Bucket edges by regime
        regimes_per_edge: list[str | None] = []
        for u, v in zip(edges["id_i"], edges["id_j"]):
            if u not in roles or v not in roles:
                raise KeyError(
                    f"edge ({u}, {v}) has endpoint not in peptide table"
                )
            regimes_per_edge.append(_REGIME[(roles[u], roles[v])])
        edges = edges.assign(regime=regimes_per_edge)

        self.edge_pools: dict[str, pd.DataFrame] = {
            r: edges[edges.regime == r].reset_index(drop=True) for r in REGIMES
        }
        n_dropped_cross = edges.regime.isna().sum()

        self._split_k = split_k
        self._frame_envs = list(frame_envs)
        self._cutoff = cutoff
        self.atom_feature_dim = ATOM_FEATURE_DIM

        logging.info(
            "PeptidePairGraph3DLoader split=%d frame_envs=%s: %s; dropped %d edges (val<->test) + %d edges (missing peptide).",
            split_k, frame_envs,
            {r: len(p) for r, p in self.edge_pools.items()},
            int(n_dropped_cross), int(n_edges_dropped_for_missing),
        )


def collate_peptides_3d(
    peptide_3d_lookup: dict[int, dict],
    pids: list[int],
) -> dict[str, torch.Tensor]:
    """Concatenate per-peptide ``(h, x, edges)`` for a batch.

    Returns a dict with:
      h               (sum_atoms, 72)        float32
      x               (sum_atoms, 3)         float32
      edges           list[Tensor, Tensor]   each (sum_edges,) long
                      formatted to match PaiNNBackbone.forward(edges=[idx_i, idx_j]).
      atom_to_peptide (sum_atoms,)           long, in [0, n_peptides)
      n_peptides      int                    len(pids)
    """
    hs, xs, edge_pairs, atom_to_pep = [], [], [], []
    atom_offset = 0
    for pep_idx, pid in enumerate(pids):
        d = peptide_3d_lookup[int(pid)]
        n = d["h"].shape[0]
        hs.append(torch.from_numpy(d["h"]))
        xs.append(torch.from_numpy(d["x"]))
        # edges: shift by atom_offset so indices are valid in the concat tensor
        edge_pairs.append(torch.from_numpy(d["edges"]) + atom_offset)
        atom_to_pep.append(torch.full((n,), pep_idx, dtype=torch.long))
        atom_offset += n

    h_cat = torch.cat(hs, dim=0)
    x_cat = torch.cat(xs, dim=0)
    edges_cat = torch.cat(edge_pairs, dim=0)  # (sum_edges, 2)
    atom_to_pep_cat = torch.cat(atom_to_pep, dim=0)
    return {
        "h":               h_cat,
        "x":               x_cat,
        "edges":           [edges_cat[:, 0].contiguous(), edges_cat[:, 1].contiguous()],
        "atom_to_peptide": atom_to_pep_cat,
        "n_peptides":      len(pids),
    }


class EdgeBatchSampler3D:
    """Iterate the R1 training-pool edges in batches for the 3D loader.

    Yields ``(batch, idx_A, idx_B, delta_y)`` per batch where ``batch`` is
    the dict returned by :func:`collate_peptides_3d` over the 2*B peptides
    in this batch — A peptides at positions ``[0, B)``, B peptides at
    ``[B, 2*B)``. ``idx_A`` / ``idx_B`` index into the per-peptide feature
    tensor produced by the backbone (same convention as the chemprop loader).

    Balanced sampling logic is identical to ``EdgeBatchSampler``: 50/50
    directional (NEG ∪ POS) vs HARD per batch when ``balance_by_zone=True``.
    """

    def __init__(
        self,
        edges: pd.DataFrame,
        peptide_3d_lookup: dict[int, dict],
        batch_size: int,
        balance_by_zone: bool,
        seed: int,
    ):
        if len(edges) == 0:
            raise ValueError("EdgeBatchSampler3D: empty training-pool edges")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        self._edges = edges.reset_index(drop=True)
        self._peptide_3d_lookup = peptide_3d_lookup
        self._batch_size = batch_size
        self._balance_by_zone = balance_by_zone
        self._seed = seed
        self._rng = random.Random(seed)

        if balance_by_zone:
            if batch_size % 2 != 0:
                raise ValueError(
                    f"batch_size must be divisible by 2 for balanced sampling; got {batch_size}"
                )
            self._per_bucket = batch_size // 2
            directional_mask = self._edges.zone.isin(("NEG", "POS"))
            self._bucket_indices: dict[str, list[int]] = {
                "directional": list(self._edges.index[directional_mask]),
                "HARD":        list(self._edges.index[self._edges.zone == "HARD"]),
            }
            for b, idx in self._bucket_indices.items():
                if not idx:
                    raise ValueError(
                        f"R1 pool has no '{b}' edges; cannot use balanced sampling"
                    )
            self._n_batches = len(self._edges) // batch_size

    def __iter__(self) -> Iterator:
        if self._balance_by_zone:
            yield from self._iter_balanced()
        else:
            yield from self._iter_uniform()

    def __len__(self) -> int:
        if self._balance_by_zone:
            return self._n_batches
        return (len(self._edges) + self._batch_size - 1) // self._batch_size

    def _iter_uniform(self):
        order = list(self._edges.index)
        self._rng.shuffle(order)
        for start in range(0, len(order), self._batch_size):
            yield self._build_batch(order[start:start + self._batch_size])

    def _iter_balanced(self):
        cycled = {b: self._cycle(idx) for b, idx in self._bucket_indices.items()}
        for _ in range(self._n_batches):
            batch_idx: list[int] = []
            for b in ("directional", "HARD"):
                for _ in range(self._per_bucket):
                    batch_idx.append(next(cycled[b]))
            self._rng.shuffle(batch_idx)
            yield self._build_batch(batch_idx)

    def _cycle(self, idx_list: list[int]) -> Iterator[int]:
        local_rng = random.Random(self._rng.random())
        while True:
            order = list(idx_list)
            local_rng.shuffle(order)
            yield from order

    def _build_batch(self, batch_idx: list[int]):
        rows = self._edges.loc[batch_idx]
        n = len(rows)
        # A peptides at [0, n), B peptides at [n, 2n).
        pids = (
            [int(pid) for pid in rows["id_i"]]
            + [int(pid) for pid in rows["id_j"]]
        )
        batch = collate_peptides_3d(self._peptide_3d_lookup, pids)
        idx_A = torch.arange(0, n,     dtype=torch.long)
        idx_B = torch.arange(n, 2 * n, dtype=torch.long)
        delta_y = torch.tensor(rows["pampa_diff"].values, dtype=torch.float32)
        return batch, idx_A, idx_B, delta_y
