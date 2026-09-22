"""All-pairs training dataset for Pair mode.

``PairEdgeDataset`` draws each anchor's partner from its pair-graph
neighbours, i.e. peptides within ``pair_dist_cutoff`` mutations. The
all-pairs sampler drops that distance limit, as deep-learning pairwise models
such as DeepDelta do: the partner can be any training peptide of the same
source with the same ring closure. That is ~3.3M pairs across the seven
sources, so no edge table is built; partners are drawn on the fly.

Only the training pool changes. Validation and test still score the pair-graph
edge pools from ``load_edge_pools``, so an all-pairs run compares directly with
a graph-edge run.

Public surface
--------------
* ``AllPairsDataset(peptides, collate_fn, clamp_min_absdiff)`` -- map-style
  over anchor peptides; each item is one (anchor, partner) pair.
* ``build_all_pairs_dataloader(...)`` -- that dataset wired to a ``DataLoader``.
"""

from __future__ import annotations

import logging
import random
from typing import Callable, List, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.helm import parse_helm_connectivity
from src.loaders.pair_dataset import clipped_endpoint_mask


# Columns of the split CSV that the sampler reads, one row per training peptide.
PEPTIDE_COLUMNS = ("CycPeptMPDB_ID", "Source", "HELM", "PAMPA_norm")


def build_all_pairs_dataloader(
    peptides: pd.DataFrame,
    collate_fn: Callable[[List[int]], object],
    batch_size: int,
    clamp_min_absdiff: float,
) -> DataLoader:
    """Shuffled, reproducible epoch iterator over the training anchors.

    Seeding, ``drop_last`` and ``num_workers=0`` follow
    ``build_pair_dataloader``; see its docstring for why.
    """
    dataset = AllPairsDataset(peptides, collate_fn, clamp_min_absdiff)
    generator = torch.Generator()
    generator.manual_seed(torch.initial_seed())
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=dataset.collate,
        generator=generator,
        num_workers=0,
        drop_last=True,
    )


class AllPairsDataset(Dataset):
    """One item = one anchor peptide, paired with a partner drawn on the fly.

    A peptide is a valid partner of the anchor when:
      1. it has the same ``Source`` and the same ring closure
         (``parse_helm_connectivity`` of ``HELM``);
      2. it is not the anchor itself;
      3. it passes the clipped-edge filter of ``load_edge_pools``: if either
         peptide is clipped, ``|y_anchor - y_partner| > clamp_min_absdiff``.
         This removes same-end clipped pairs, whose difference carries no
         direction, before they can reach the censored loss.

    The partner is drawn uniformly from the valid ones and redrawn every
    epoch. A training peptide with no valid partner is not an anchor, just as
    a peptide with no R1 edge is not an anchor of ``PairEdgeDataset``.

    Orientation: the anchor is A, the partner is B, and ``delta_y`` is
    ``y_A - y_B`` computed for that orientation. ``PairEdgeDataset`` must keep
    the stored ``id_i`` / ``id_j`` order because its label is the stored
    ``pampa_diff``; here there is no stored label to disagree with.

    Seeding and ``num_workers`` follow ``PairEdgeDataset``; see its docstring.
    """

    def __init__(
        self,
        peptides: pd.DataFrame,
        collate_fn: Callable[[List[int]], object],
        clamp_min_absdiff: float,
    ) -> None:
        missing = [c for c in PEPTIDE_COLUMNS if c not in peptides.columns]
        if missing:
            raise KeyError(f"AllPairsDataset: peptide table missing columns {missing}")
        if len(peptides) == 0:
            raise ValueError("AllPairsDataset: empty training peptide table")
        if peptides["PAMPA_norm"].isna().any():
            raise ValueError("AllPairsDataset: PAMPA_norm has missing values")

        self._collate_fn = collate_fn
        self._rng = random.Random(torch.initial_seed())

        self.pids = peptides["CycPeptMPDB_ID"].astype(int).to_numpy()
        self.pampa = peptides["PAMPA_norm"].astype(float).to_numpy()
        ring_closure = [parse_helm_connectivity(h) for h in peptides["HELM"]]
        self._partners = _valid_partners(
            peptides["Source"].to_numpy(), ring_closure, self.pampa, clamp_min_absdiff,
        )
        # Positions (into self.pids) of the peptides that have a partner.
        self.anchors = [pos for pos, p in enumerate(self._partners) if len(p) > 0]
        if not self.anchors:
            raise ValueError("AllPairsDataset: no training peptide has a valid partner")

        n_pairs = sum(len(p) for p in self._partners) // 2
        logging.info(
            "AllPairsDataset: %d training peptides, %d anchors (%d without a partner), "
            "%d valid unordered pairs (clamp_min_absdiff=%.3f)",
            len(self.pids), len(self.anchors), len(self.pids) - len(self.anchors),
            n_pairs, clamp_min_absdiff,
        )

    def __len__(self) -> int:
        return len(self.anchors)

    def __getitem__(self, i: int) -> tuple[int, int]:
        """``(anchor, partner)`` positions, with the partner drawn uniformly.

        Deliberately not a pure function of ``i``, as in ``PairEdgeDataset``:
        the same anchor gets a different partner each epoch.
        """
        anchor = self.anchors[i]
        return anchor, int(self._rng.choice(self._partners[anchor]))

    def collate(self, pairs: Sequence[tuple[int, int]]) -> tuple:
        """Pack pairs into ``(batch, idx_A, idx_B, delta_y, pampa_i, pampa_j)``.

        Same layout as ``PairEdgeDataset.collate``: A peptides at positions
        ``[0, n)`` and B peptides at ``[n, 2n)`` of one combined batch.
        """
        pos_A = np.array([a for a, _ in pairs])
        pos_B = np.array([b for _, b in pairs])
        n = len(pairs)
        pids = [int(p) for p in self.pids[pos_A]] + [int(p) for p in self.pids[pos_B]]
        return (
            self._collate_fn(pids),
            torch.arange(0, n, dtype=torch.long),
            torch.arange(n, 2 * n, dtype=torch.long),
            torch.tensor(self.pampa[pos_A] - self.pampa[pos_B], dtype=torch.float32),
            torch.tensor(self.pampa[pos_A], dtype=torch.float32),
            torch.tensor(self.pampa[pos_B], dtype=torch.float32),
        )


def _valid_partners(
    source: np.ndarray,
    ring_closure: list[str],
    pampa: np.ndarray,
    clamp_min_absdiff: float,
) -> list[np.ndarray]:
    """For each peptide position, the positions of its valid partners.

    Built once per run, one (source, ring closure) group at a time. The largest
    group (Townsend's 7-mers) has ~1.5k training peptides, so its validity
    matrix is ~2M booleans.
    """
    clipped = clipped_endpoint_mask(pampa)
    groups = pd.DataFrame({"source": source, "ring_closure": ring_closure})
    partners: list[np.ndarray] = [np.empty(0, dtype=np.int64)] * len(pampa)
    for positions in groups.groupby(["source", "ring_closure"]).indices.values():
        y = pampa[positions]
        c = clipped[positions]
        either_clipped = c[:, None] | c[None, :]
        significant = np.abs(y[:, None] - y[None, :]) > clamp_min_absdiff
        valid = ~either_clipped | significant
        np.fill_diagonal(valid, False)
        for row, pos in enumerate(positions):
            partners[pos] = positions[valid[row]]
    return partners
