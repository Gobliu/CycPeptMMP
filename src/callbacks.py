"""Training callbacks for EnsemFormer.

This module defines a small callback system with lifecycle hooks for the
training loop and common utilities such as early stopping, checkpointing, and
metric aggregation.
"""

import logging
from typing import Literal
from abc import ABC
import torch
import torch.distributed as dist

from src.loggers import Logger


class BaseCallback(ABC):
    """Abstract base class for training callbacks."""

    def on_fit_start(self, *args, **kwargs):
        pass

    def on_fit_end(self, *args, **kwargs):
        pass

    def on_epoch_end(self, *args, **kwargs):
        pass

    def on_batch_start(self, *args, **kwargs):
        pass

    def on_validation_step(self, *args, **kwargs):
        pass

    def on_validation_end(self, *args, **kwargs):
        pass

    def on_checkpoint_load(self, *args, **kwargs):
        pass

    def on_checkpoint_save(self, *args, **kwargs):
        pass


class EarlyStoppingCallback(BaseCallback):
    """Simple early stopping on a scalar metric.

    Parameters
    ----------
    patience : int
        Number of validations without improvement to tolerate before stopping.
    delta : float
        Minimum change in the monitored metric to qualify as an improvement.
    direction : {"min", "max"}
        Whether a lower (``"min"``) or higher (``"max"``) value is considered
        better.
    """

    def __init__(
        self,
        patience: int,
        delta: float,
        direction: Literal["min", "max"],
    ):
        self.counter = 0
        self.patience = patience
        self.delta = delta
        self.early_stop = False
        self.best_metric = None
        self.direction = direction

    def on_validation_end(self, epoch_idx, metric, **kwargs):
        """Update internal state and set ``early_stop`` when appropriate."""
        if self.direction == "min":
            if self.best_metric is None:
                self.best_metric = metric
            elif metric < self.best_metric - self.delta:
                self.best_metric = metric
                self.counter = 0
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
        else:
            if self.best_metric is None:
                self.best_metric = metric
            elif metric > self.best_metric + self.delta:
                self.best_metric = metric
                self.counter = 0
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True


class AllMetricsCallback(BaseCallback):
    """Accumulate and log regression metrics (MAE, RMSE, R², Pearson r).

    Parameters
    ----------
    logger : Logger
        Logger instance used to record metrics at the end of validation.
    rescale_factor : float, default=1
        Post-multiplicative factor applied to MAE and RMSE to undo any
        normalization performed by a datamodule.
    prefix : {"valid", "test"}, default="valid"
        Prefix added to metric names when logging.
    """

    def __init__(
        self,
        logger: Logger,
        rescale_factor: float = 1,
        prefix: Literal["valid", "test"] = "valid",
    ):
        self.logger = logger
        self.rescale_factor = float(rescale_factor)
        self.prefix = prefix
        self.best_mae = float("inf")
        self.last_mae = None
        self.best_rmse = float("inf")
        self.last_rmse = None
        self.best_r2 = float("-inf")
        self.last_r2 = None
        self.best_pearson = float("-inf")
        self.last_pearson = None
        self._pred_chunks: list[torch.Tensor] = []
        self._target_chunks: list[torch.Tensor] = []

    @staticmethod
    def _all_gather_1d(x: torch.Tensor) -> torch.Tensor:
        """Gather a 1-D tensor from all ranks, handling variable local lengths."""
        if not dist.is_initialized():
            return x

        world_size = dist.get_world_size()
        local_len = torch.tensor([x.numel()], device=x.device, dtype=torch.long)
        all_lens = [torch.zeros_like(local_len) for _ in range(world_size)]
        dist.all_gather(all_lens, local_len)
        lens = torch.stack(all_lens).view(-1)
        max_len = int(lens.max().item())

        padded = torch.zeros(max_len, device=x.device, dtype=x.dtype)
        if x.numel() > 0:
            padded[: x.numel()] = x

        gathered = [torch.zeros_like(padded) for _ in range(world_size)]
        dist.all_gather(gathered, padded)
        parts = [buf[: int(n.item())] for buf, n in zip(gathered, lens)]
        return torch.cat(parts, dim=0)

    @staticmethod
    def _compute_r2(pred: torch.Tensor, target: torch.Tensor) -> float:
        if target.numel() < 2:
            return float("nan")
        target_mean = target.mean()
        ss_tot = torch.sum((target - target_mean) ** 2)
        if float(ss_tot) == 0.0:
            return float("nan")
        ss_res = torch.sum((target - pred) ** 2)
        return float(1.0 - ss_res / ss_tot)

    @staticmethod
    def _compute_pearson(pred: torch.Tensor, target: torch.Tensor) -> float:
        if target.numel() < 2:
            return float("nan")
        pred_centered = pred - pred.mean()
        target_centered = target - target.mean()
        denom = torch.sqrt(
            torch.sum(pred_centered ** 2) * torch.sum(target_centered ** 2)
        )
        if float(denom) == 0.0:
            return float("nan")
        return float(torch.sum(pred_centered * target_centered) / denom)

    @staticmethod
    def _is_finite(v: float) -> bool:
        return not (v != v or v == float("inf") or v == float("-inf"))

    def on_validation_step(self, input, target, pred):
        """Update metric accumulators for the current batch."""
        self._pred_chunks.append(pred.detach().view(-1).float())
        self._target_chunks.append(target.detach().view(-1).float())

    def on_validation_end(self, epoch=None, **kwargs):
        """Compute epoch-level metrics from globally gathered predictions."""
        if not self._pred_chunks or not self._target_chunks:
            raise RuntimeError("No validation batches were seen before on_validation_end().")

        pred_local = torch.cat(self._pred_chunks, dim=0)
        target_local = torch.cat(self._target_chunks, dim=0)
        pred_global = self._all_gather_1d(pred_local).cpu()
        target_global = self._all_gather_1d(target_local).cpu()
        self._pred_chunks.clear()
        self._target_chunks.clear()

        ## CHANGED: clamp predictions to [-1, 1] before computing metrics
        pred_global = pred_global.clamp(-1, 1)
        ## END CHANGED
        err = pred_global - target_global
        mae = float(torch.mean(torch.abs(err))) * self.rescale_factor
        rmse = float(torch.sqrt(torch.mean(err ** 2))) * self.rescale_factor
        r2 = self._compute_r2(pred_global, target_global)
        pearson = self._compute_pearson(pred_global, target_global)

        logging.info(
            f"\n"
            f"            {self.prefix} MAE: {mae:.4f}\n"
            f"            {self.prefix} RMSE: {rmse:.4f}\n"
            f"            {self.prefix} R²: {r2:.4f}\n"
            f"            {self.prefix} Pearson r: {pearson:.4f}"
        )
        self.logger.log_metrics(
            {
                f"{self.prefix} MAE": mae,
                f"{self.prefix} RMSE": rmse,
                f"{self.prefix} R²": r2,
                f"{self.prefix} Pearson r": pearson,
            },
            epoch,
        )
        if self._is_finite(mae):
            self.best_mae = min(self.best_mae, mae)
        self.last_mae = mae
        if self._is_finite(rmse):
            self.best_rmse = min(self.best_rmse, rmse)
        self.last_rmse = rmse
        if self._is_finite(r2):
            self.best_r2 = max(self.best_r2, r2)
        self.last_r2 = r2
        if self._is_finite(pearson):
            self.best_pearson = max(self.best_pearson, pearson)
        self.last_pearson = pearson

    def on_fit_end(self):
        """Log best metrics observed over validation/test runs."""
        if self.best_mae != float("inf"):
            self.logger.log_metrics({f"{self.prefix} best MAE": self.best_mae})
            self.logger.log_metrics(
                {f"{self.prefix} final loss": self.last_mae / self.rescale_factor}
            )
        if self.best_rmse != float("inf"):
            self.logger.log_metrics({f"{self.prefix} best RMSE": self.best_rmse})
        if self.best_r2 != float("-inf"):
            self.logger.log_metrics({f"{self.prefix} best R²": self.best_r2})
        if self.best_pearson != float("-inf"):
            self.logger.log_metrics(
                {f"{self.prefix} best Pearson r": self.best_pearson}
            )
