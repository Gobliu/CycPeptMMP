"""Abstract base class for all peptide data loaders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator, List
import torch

from src.loaders.peptide_table import PeptideTable


class PeptideLoader(ABC):
    """Abstract base loader managing shared peptide metadata, iteration, and pair edge pools."""

    def __init__(
        self,
        table: PeptideTable,
        sources: dict[str, dict] | None = None,
        clamp_min_absdiff: float | None = None,
    ) -> None:
        self.table = table
        self.edge_pools: Dict[str, Any] = {}

        if sources is not None:
            from src.loaders.pair_dataset import load_edge_pools
            # load_edge_pools also returns a {pid -> source} map; main_perf.py
            # calls it directly for that, so the loader does not hold a copy.
            self.edge_pools, _ = load_edge_pools(
                split_csv=table.split_csv,
                sources=sources,
                split_k=table.split_k,
                featurized_pids=set(table.all_pids),
                clamp_min_absdiff=clamp_min_absdiff,
                held_out_source=table.held_out_source,
            )

    @property
    def meta(self) -> List[Dict[str, Any]]:
        return self.table.meta

    @property
    def all_pids(self) -> List[int]:
        return self.table.all_pids

    @property
    def train_pids(self) -> List[int]:
        return self.table.train_pids

    @train_pids.setter
    def train_pids(self, pids: List[int]) -> None:
        self.table.train_pids = list(pids)

    @property
    def val_pids(self) -> List[int]:
        return self.table.val_pids

    @property
    def test_pids(self) -> List[int]:
        return self.table.test_pids

    def y_tensor(self, pids: List[int]) -> torch.Tensor:
        """Get target tensor for a list of peptide IDs."""
        return self.table.y_tensor(pids)

    def iter_peptide_batches(
        self,
        pids: List[int],
        batch_size: int,
    ) -> Iterator[tuple[Any, torch.Tensor]]:
        """Yield ``(batch, y)`` over ``pids`` in order, for evaluation and inference.

        Deterministic and unshuffled by design. Shuffled training iteration
        goes through ``src.loaders.single_dataset.build_single_dataloader``
        instead, so there is exactly one place that draws random numbers.

        ``y_tensor`` is called unconditionally rather than yielding ``None``
        for a table built without ``target_col``. Asking a target-less table
        for targets is a construction mistake, and raising here names it --
        yielding ``None`` would defer it to an ``AttributeError`` on
        ``None.to(device)`` inside whichever consumer happened to read ``y``.
        """
        pids_list = list(pids)
        for start in range(0, len(pids_list), batch_size):
            chunk = pids_list[start : start + batch_size]
            yield self.collate(chunk), self.y_tensor(chunk)

    @abstractmethod
    def collate(self, pids: List[int]) -> Any:
        """Collate a list of peptide IDs into a batch representation."""
        pass

    @abstractmethod
    def to_device(self, batch: Any, device: torch.device) -> Any:
        """Move batch to the target device."""
        pass
