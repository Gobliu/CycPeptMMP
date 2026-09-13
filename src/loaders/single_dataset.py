"""Training dataset for Single mode: one item is one peptide.

Map-style over the training peptide ids. ``__getitem__`` hands back an id and
``collate`` turns a list of ids into ``(batch, y)`` using the loader's
pre-built featurization cache, so shuffling and batching stay ``DataLoader``'s
job rather than this module's.

Evaluation and inference do not go through here: they walk peptides in table
order via ``PeptideLoader.iter_peptide_batches``.
"""

from __future__ import annotations

from typing import Any, List

import torch
from torch.utils.data import DataLoader, Dataset


class SinglePeptideDataset(Dataset):
    """One item = one peptide id; featurization comes from ``loader``."""

    def __init__(self, loader: Any, pids: List[int]) -> None:
        if len(pids) == 0:
            raise ValueError("SinglePeptideDataset: empty pids list")
        self.loader = loader
        self.pids = [int(p) for p in pids]

    def __len__(self) -> int:
        return len(self.pids)

    def __getitem__(self, i: int) -> int:
        return self.pids[i]

    def collate(self, pids: List[int]) -> tuple[Any, torch.Tensor]:
        """Pack sampled ids into the ``(batch, y)`` layout ``train_one_epoch`` reads."""
        return self.loader.collate(pids), self.loader.y_tensor(pids)


def build_single_dataloader(
    loader: Any,
    pids: List[int],
    batch_size: int,
) -> DataLoader:
    """Shuffled, reproducible epoch iterator over ``pids``.

    There is no seed argument by design. The shuffle seed is read from
    ``torch.initial_seed()`` -- whatever ``seed_everything`` installed -- so
    ``training.seed`` is the single knob governing the run and cannot drift out
    of step with it. To vary the stream, call ``seed_everything`` first.

    The shuffle still runs off a dedicated ``generator`` rather than the global
    RNG. Without one, ``DataLoader`` draws a fresh seed from torch's global
    stream at every ``__iter__``, so batch order would shift whenever anything
    upstream consumed a different number of draws -- a changed dropout rate, an
    added layer, a stray ``torch.randn``. The point is replayability of a single
    run under unrelated edits, not comparability across backbones: architectures
    differ in init and dropout regardless, and the sweep's ten splits are what
    absorb that variance. ``DataLoader`` reshuffles on each ``__iter__``, so no
    epoch counter is kept here.

    ``drop_last`` is on because a trailing batch of exactly one peptide is one
    graph, and GIN-VN's virtual-node MLP runs ``BatchNorm1d`` over a
    one-row-per-graph tensor, which raises in train mode. At batch size 50 over
    ~4.3k peptides this discards under 50 of them per epoch, and the reshuffle
    makes it a different handful each time. If the pool is ever smaller than one
    batch this yields nothing, and ``train_one_epoch`` raises rather than
    silently training on nothing.

    ``num_workers`` stays 0 on purpose: every peptide is already featurized in
    memory, so collation is a dict lookup and worker processes would only add
    pickling overhead. Raising it would also need a ``worker_init_fn``, since
    forked copies of a dataset share its RNG state.
    """
    dataset = SinglePeptideDataset(loader, pids)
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
