"""Checkpoint-on-improvement + patience-based stopping."""

from __future__ import annotations

import logging
import pathlib

import torch


class EarlyStopping:
    """Track a lower-is-better validation metric; checkpoint each improvement.

    Owns both halves of the decision that used to be loose state in ``main``:
    whether this epoch improved (and therefore whether to write the
    checkpoint), and whether ``patience`` epochs have passed without one.

    ``metric_key`` names the metric inside the per-epoch dict — e.g.
    ``R2_val/MAE`` for regression, ``R2_val/BCE`` for direction — so the
    objective decides what "better" means and this class stays agnostic.
    """

    def __init__(self, patience: int, ckpt_path: pathlib.Path, metric_key: str) -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1; got {patience}")
        self.patience = patience
        self.ckpt_path = ckpt_path
        self.metric_key = metric_key
        self.best_value = float("inf")
        self.best_epoch = -1
        self._epochs_since_best = 0

    @property
    def should_stop(self) -> bool:
        return self._epochs_since_best >= self.patience

    def update(
        self,
        metrics: dict,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
    ) -> bool:
        """Record this epoch; save a checkpoint if it improved. Returns improved."""
        if self.metric_key not in metrics:
            raise KeyError(
                f"EarlyStopping: metric {self.metric_key!r} missing from the "
                f"epoch metrics; got {sorted(metrics)}"
            )
        value = metrics[self.metric_key]
        if not value < self.best_value:
            self._epochs_since_best += 1
            return False

        self.best_value = value
        self.best_epoch = epoch
        self._epochs_since_best = 0
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "metrics": metrics,
            },
            self.ckpt_path,
        )
        logging.info("New best %s %.4f — checkpoint saved.", self.metric_key, value)
        return True
