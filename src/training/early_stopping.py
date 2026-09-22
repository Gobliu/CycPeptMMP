"""Checkpoint-on-improvement + patience-based stopping."""

from __future__ import annotations

import logging
import math
import pathlib

import torch

from src.training.checkpoint import save_checkpoint


class EarlyStopping:
    """Track a lower-is-better validation metric; checkpoint each improvement.

    Owns both halves of the decision that used to be loose state in ``main``:
    whether this epoch improved (and therefore whether to write the
    checkpoint), and whether ``patience`` epochs have passed without one.

    ``metric_key`` names the metric inside the per-epoch dict — e.g.
    ``R2_val/MAE`` for regression, ``R2_val/BCE`` for direction — so the
    objective decides what "better" means and this class stays agnostic.

    Patience only counts once the learning rate has reached its floor, at
    epoch ``lr_cosine_epochs`` (the cosine length already includes warmup,
    see ``src/training/lr_schedule.py``). Before that the counter stays at 0,
    so every run trains through the full decay and then has to go
    ``patience`` epochs at the final learning rate without improving before
    it stops: the shortest possible run is ``lr_cosine_epochs + patience``
    epochs. Improvements before the floor still save checkpoints. The rule
    exists because single mode selects on a few hundred validation peptides:
    a lucky epoch at near-peak learning rate used to set a record that the
    next ``patience`` epochs could not beat, ending runs before the decay.
    """

    def __init__(
        self,
        patience: int,
        ckpt_path: pathlib.Path,
        metric_key: str,
        lr_cosine_epochs: int,
    ) -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1; got {patience}")
        if lr_cosine_epochs < 0:
            raise ValueError(f"lr_cosine_epochs must be >= 0; got {lr_cosine_epochs}")
        self.patience = patience
        self.ckpt_path = ckpt_path
        self.metric_key = metric_key
        self.lr_cosine_epochs = lr_cosine_epochs
        self.best_value = float("inf")
        self.best_epoch = -1
        self._epochs_since_best = 0
        logging.info(
            "Early stopping: patience %d, counted from epoch %d (learning-rate floor).",
            patience, lr_cosine_epochs,
        )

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
        if not math.isfinite(value):
            raise FloatingPointError(
                f"EarlyStopping: tracked metric {self.metric_key} is {value} at "
                f"epoch {epoch}. NaN compares false against every best, so the run "
                "would count it as 'no improvement' until patience ran out and "
                "then exit as if it had converged."
            )
        if not value < self.best_value:
            if epoch < self.lr_cosine_epochs:
                self._epochs_since_best = 0
            else:
                self._epochs_since_best += 1
            return False

        self.best_value = value
        self.best_epoch = epoch
        self._epochs_since_best = 0
        save_checkpoint(self.ckpt_path, model, optimizer, epoch, metrics)
        logging.info("New best %s %.4f — checkpoint saved.", self.metric_key, value)
        return True
