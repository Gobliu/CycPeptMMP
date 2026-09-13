"""Mode-agnostic training loop: per-epoch train + validate + checkpoint + stop.

Supports both Single and Pair training modes via the Objective contract.
"""

from __future__ import annotations

import logging
from typing import Any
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
                    If None, auto-detected from loader.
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
        _log_epoch(epoch, metrics, objective)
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

        loss.backward()
        optimizer.step()

        bs = target.size(0)
        sum_loss += loss.item() * bs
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


def _log_epoch(epoch: int, metrics: dict, objective: Any) -> None:
    """Log one line summarizing the epoch's training and validation metrics."""
    val_key = objective.val_metric_key
    parts = [f"epoch {epoch}", f"train/loss={metrics['train/loss']:.4g}"]

    if val_key in metrics:
        parts.append(f"{val_key}={metrics[val_key]:.4f}")

    r3_key = val_key.replace("R2_val", "R3_val")
    if r3_key != val_key and r3_key in metrics:
        parts.append(f"{r3_key}={metrics[r3_key]:.4f}")

    if "R2_val/clamp_acc" in metrics:
        parts.append(f"R2_val/clamp_acc={metrics['R2_val/clamp_acc']:.3f}")

    logging.info("  ".join(parts))
