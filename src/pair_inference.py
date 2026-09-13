"""Unified pair edge scoring and inference functions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from src.loaders.pair_dataset import collate_edges


@torch.no_grad()
def predict_edges(
    model: torch.nn.Module,
    edges: pd.DataFrame,
    loader: Any,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Delta prediction over edges; returns an array of shape (len(edges),)."""
    if len(edges) == 0:
        return np.zeros(0, dtype=np.float64)

    model.eval()
    edges = edges.reset_index(drop=True)
    preds = []

    for start in range(0, len(edges), batch_size):
        rows = edges.iloc[start:start + batch_size]
        batch_combined, idx_A, idx_B = collate_edges(loader, rows)
        batch_combined = loader.to_device(batch_combined, device)
        delta_y = model(batch_combined, idx_A.to(device), idx_B.to(device))
        preds.append(delta_y.cpu().numpy())

    return np.concatenate(preds)


