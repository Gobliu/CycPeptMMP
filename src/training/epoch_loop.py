"""Mode-agnostic training loop: per-epoch train + validate + checkpoint + stop.

Supports both Single and Pair training modes via the Objective contract.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Iterable
import torch

_DEFAULT_EVAL_BATCH_SIZE = 256


def run_training(
    model: torch.nn.Module,
    train_loader: Any,
    loader: Any,
    objective: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    csv_log: Any,
    stopper: Any,
    device: torch.device,
    max_epochs: int,
    eval_pools: dict[str, Any] | None = None,
    eval_batch_size: int = _DEFAULT_EVAL_BATCH_SIZE,
) -> float:
    """Train until ``max_epochs`` or early stopping; return the best metric.

    Args:
        model: SingleModel or PairModel.
        train_loader: DataLoader over SinglePeptideDataset or PairEdgeDataset,
                 yielding one training batch per step.
        loader: ChempropLoader or PyGLoader instance.
        objective: BaseObjective subclass instance (censored_mse).
        optimizer: PyTorch optimizer (AdamW).
        scheduler: Learning rate scheduler.
        csv_log: MetricsCsvLogger instance.
        stopper: EarlyStopping instance.
        device: Target torch.device.
        max_epochs: Maximum epochs to run.
        eval_pools: Optional custom dict of validation pools to evaluate.
                    If None, auto-detected from loader. Every pool must be
                    non-empty: an empty one would log NaN for the whole run.
        eval_batch_size: Batch size for validation only, independent of the
                    training batch size. In Pair mode one eval batch featurizes
                    2x this many peptide graphs, so the default of 256 edges is
                    512 graphs -- several times a typical training batch, and
                    the usual cause of an out-of-memory crash at the end of
                    epoch 0 on a smaller GPU. Metrics are batch-size invariant
                    (residuals are concatenated, then averaged once), so
                    lowering it changes memory use and nothing else.
    """
    if eval_pools is None:
        edge_pools = getattr(loader, "edge_pools", None)
        if edge_pools is not None and "R2_val" in edge_pools:
            eval_pools = {
                "R2_val": edge_pools["R2_val"],
                "R3_val": edge_pools["R3_val"],
            }
        elif hasattr(loader, "val_pids"):
            eval_pools = {"val": loader.val_pids}
        else:
            raise ValueError("Could not determine eval_pools from loader.")

    for regime, pool in eval_pools.items():
        if len(pool) == 0:
            raise ValueError(
                f"run_training: eval pool {regime!r} is empty. Its metrics would "
                "be NaN for the whole run, and if it carries the tracked metric "
                "early stopping would have nothing to select on. Check the split "
                "and the edge filters that built this pool."
            )

    for epoch in range(max_epochs):
        train_metrics = train_one_epoch(
            model, train_loader, loader, objective, optimizer, device,
        )

        val_metrics = {}
        for regime, pool in eval_pools.items():
            val_metrics.update(objective.evaluate(
                model, pool, loader, device,
                regime_name=regime, batch_size=eval_batch_size,
            ))

        metrics = {**train_metrics, **val_metrics, "epoch": epoch}
        csv_log.write(metrics, epoch)
        _log_epoch(epoch, metrics, objective, list(eval_pools))
        stopper.update(metrics, model, optimizer, epoch)
        scheduler.step()

        if stopper.should_stop:
            logging.info(
                "Early stopping at epoch %d (%d epochs without improvement).",
                epoch, stopper.patience,
            )
            break

    return stopper.best_value


def train_one_epoch(
    model: torch.nn.Module,
    train_loader: Any,
    loader: Any,
    objective: Any,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    """Execute one training epoch across batches yielded by ``train_loader``."""
    model.train()
    sum_loss, sum_metric, n_total = 0.0, 0.0, 0

    for batch_data in train_loader:
        optimizer.zero_grad()

        if len(batch_data) == 6:
            # Pair mode: (batch, idx_A, idx_B, delta_y, pampa_i, pampa_j)
            batch, idx_A, idx_B, delta_y, pampa_i, pampa_j = batch_data
            batch = loader.to_device(batch, device)
            idx_A = idx_A.to(device)
            idx_B = idx_B.to(device)
            delta_y = delta_y.to(device)
            pampa_i = pampa_i.to(device)
            pampa_j = pampa_j.to(device)

            pred = model(batch, idx_A, idx_B)
            loss = objective.training_loss(pred, delta_y, pampa_i=pampa_i, pampa_j=pampa_j)
            target = delta_y
            metric_kwargs = {"pampa_i": pampa_i, "pampa_j": pampa_j}

        elif len(batch_data) == 2:
            # Single mode: (batch_in, y)
            batch_in, y = batch_data
            batch_in = loader.to_device(batch_in, device)
            y = y.to(device)

            pred = model(batch_in)
            loss = objective.training_loss(pred, y)
            target = y
            metric_kwargs = {}

        else:
            raise ValueError(f"Unexpected batch layout with {len(batch_data)} elements.")

        # .item() syncs the device once per step either way; reading it before
        # backward keeps a NaN loss from reaching the weights, so the raise
        # leaves the model in its last finite state.
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise FloatingPointError(
                f"train_one_epoch: training loss is {loss_value} after {n_total} "
                "samples of this epoch. Training cannot recover from a non-finite "
                "loss; lower training.max_lr or check the targets and features."
            )
        loss.backward()
        optimizer.step()

        bs = target.size(0)
        sum_loss += loss_value * bs
        if objective.train_metric_name is not None:
            sum_metric += objective.train_metric(pred.detach(), target, **metric_kwargs) * bs
        n_total += bs

    if n_total == 0:
        raise RuntimeError(
            "train_one_epoch: the train_loader yielded no batches "
            "(with drop_last=True this means the pool is smaller than one batch)."
        )

    metrics = {"train/loss": sum_loss / n_total, "train/n": n_total}
    if objective.train_metric_name is not None:
        metrics[objective.train_metric_name] = sum_metric / n_total
    return metrics


def _log_epoch(epoch: int, metrics: dict, objective: Any, regimes: Iterable[str]) -> None:
    """Log one line: train loss, the train diagnostic, and the tracked metric per regime.

    ``regimes`` are the eval pools that were actually evaluated, so each key
    is an exact ``<regime>/<metric>`` lookup, the metric name being whatever
    ``objective.val_metric_key`` carries after its own regime prefix. A key
    the objective did not emit raises here instead of vanishing from the log.
    """
    _tracked_regime, metric = objective.val_metric_key.split("/", 1)
    parts = [f"epoch {epoch}", f"train/loss={metrics['train/loss']:.4g}"]
    if objective.train_metric_name is not None:
        parts.append(
            f"{objective.train_metric_name}={metrics[objective.train_metric_name]:.4f}"
        )
    for regime in regimes:
        key = f"{regime}/{metric}"
        parts.append(f"{key}={metrics[key]:.4f}")
    logging.info("  ".join(parts))
