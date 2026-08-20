"""Single peptide batch sampler."""

from __future__ import annotations

from typing import Any, Iterator, List
import torch


class SinglePeptideSampler:
    """Iterates single peptides in batches, yielding (batch, y) tuples."""

    def __init__(
        self,
        loader: Any,
        pids: List[int],
        batch_size: int,
        seed: int,
    ) -> None:
        if len(pids) == 0:
            raise ValueError("SinglePeptideSampler: empty pids list")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        self.loader = loader
        self.pids = list(pids)
        self.batch_size = batch_size
        self.seed = seed
        self._epoch = 0

    def __iter__(self) -> Iterator:
        yield from self.loader.iter_peptide_batches(
            self.pids,
            self.batch_size,
            shuffle=True,
            seed=self.seed + self._epoch,
        )
        self._epoch += 1

    def __len__(self) -> int:
        return (len(self.pids) + self.batch_size - 1) // self.batch_size
