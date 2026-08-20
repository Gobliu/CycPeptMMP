"""Base objective interface for both Single and Pair training modes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
import torch


class BaseObjective(ABC):
    """Abstract contract for training and validation objectives.

    Encapsulates:
      - training loss computation & train diagnostic metric
      - validation evaluation
      - tracked early stopping metric key
      - dataset compatibility validation
    """

    val_metric_key: str
    train_metric_name: str | None = None

    @abstractmethod
    def training_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        is_upper: torch.Tensor | None = None,
        is_lower: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the scalar training loss."""
        pass

    def train_metric(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        is_upper: torch.Tensor | None = None,
        is_lower: torch.Tensor | None = None,
    ) -> float:
        """Compute the per-epoch training diagnostic metric (if train_metric_name is set)."""
        raise NotImplementedError("train_metric is not implemented for this objective.")

    @abstractmethod
    def evaluate(
        self,
        model: torch.nn.Module,
        data_pool: Any,
        loader: Any,
        device: torch.device,
        regime_name: str,
        batch_size: int,
    ) -> dict[str, float]:
        """Evaluate validation metrics over a data pool / edge set."""
        pass

    def assert_sources_valid(self, data_cfg: dict) -> None:
        """Validate whether the dataset/graph sources are valid for this objective."""
        pass
