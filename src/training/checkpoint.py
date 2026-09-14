"""Unified checkpointing utilities for Single and Pair models."""

from __future__ import annotations

import os
import pathlib
import torch


def save_checkpoint(
    path: pathlib.Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    metrics: dict,
) -> None:
    """Save a standard training checkpoint, atomically.

    The payload is written to ``<name>.tmp`` beside ``path`` and renamed into
    place only once ``torch.save`` has returned. A crash or kill in the middle
    of the write therefore leaves the previous best checkpoint intact instead
    of a truncated file that ``torch.load`` rejects at inference time. The
    temp file sits in the same directory so the rename is one filesystem
    operation, never a copy across devices. A failed write leaves the temp
    file behind as evidence; ``create_run_dir``'s clobber guard does not count
    it (it looks for ``*.pth``).
    """
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "epoch": epoch,
        "metrics": metrics,
    }
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(
    path: pathlib.Path,
    device: torch.device | str = "cpu",
) -> dict:
    """Load a checkpoint dict, supporting both new and legacy key formats."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if "model_state_dict" not in ckpt and "model" in ckpt:
        ckpt["model_state_dict"] = ckpt["model"]
    return ckpt
