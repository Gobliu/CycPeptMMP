"""Abstract base class for all molecular/conformer data loaders."""

from __future__ import annotations

from abc import ABC, abstractmethod
import random
from typing import Any, Dict, Iterator, List
import torch

from src.peptide_table import PeptideTable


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
        self.peptide_source: Dict[int, str] = {}

        if sources is not None:
            from src.pair_edge_sampler import load_edge_pools
            self.edge_pools, self.peptide_source = load_edge_pools(
                split_csv=table.split_csv,
                sources=sources,
                split_k=table.split_k,
                featurized_pids=set(table.all_pids),
                clamp_min_absdiff=clamp_min_absdiff,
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

    @property
    def smiles_lookup(self) -> Dict[int, str]:
        return self.table.smiles_lookup()

    def y_tensor(self, pids: List[int]) -> torch.Tensor:
        """Get target tensor for a list of peptide IDs."""
        return self.table.y_tensor(pids)

    def iter_peptide_batches(
        self,
        pids: List[int],
        batch_size: int,
        shuffle: bool,
        seed: int,
    ) -> Iterator[tuple[Any, torch.Tensor]]:
        """Yield (batch, y) tuples for Single-style training or evaluation."""
        if not pids:
            return

        pids_list = list(pids)
        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(pids_list)

        for start in range(0, len(pids_list), batch_size):
            chunk = pids_list[start : start + batch_size]
            batch = self.collate(chunk)
            y = self.y_tensor(chunk)
            yield batch, y

    @abstractmethod
    def collate(self, pids: List[int]) -> Any:
        """Collate a list of peptide IDs into a batch representation."""
        pass

    @abstractmethod
    def to_device(self, batch: Any, device: torch.device) -> Any:
        """Move batch to the target device."""
        pass

    @abstractmethod
    def set_train_mode(self) -> None:
        """Set loader mode for training (e.g. random frame sampling for 3D/4D)."""
        pass

    @abstractmethod
    def set_eval_mode(self) -> None:
        """Set loader mode for evaluation (e.g. deterministic / representative frame)."""
        pass
