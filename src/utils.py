"""Utility helpers shared across the project."""

from __future__ import annotations

import logging
import os
import pathlib
import random
import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (CPU + all GPUs) for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def print_parameters_count(model: torch.nn.Module) -> int:
    """Log and return the number of trainable parameters in a model."""
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info("Number of trainable parameters: %s", f"{num_params:,}")
    return num_params


def get_next_version(log_dir: pathlib.Path) -> int:
    """Return the next integer version based on existing run_N directories."""
    if not log_dir.exists():
        return 0
    existing = []
    for d in log_dir.iterdir():
        if d.is_dir() and d.name.startswith("run_"):
            try:
                n = int(d.name.split("_", 1)[1])
                existing.append(n)
            except (IndexError, ValueError):
                pass
    return 0 if not existing else max(existing) + 1
