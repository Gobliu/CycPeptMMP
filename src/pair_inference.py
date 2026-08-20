"""Unified pair edge scoring and inference functions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.pair_edge_sampler import collate_edges


@torch.no_grad()
def predict_edges(
    model: torch.nn.Module,
    edges: pd.DataFrame,
    loader: any,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-frame delta prediction over edges.

    Returns:
        (delta_pred, delta_pred_std) each of shape (len(edges),).
    """
    if len(edges) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    model.eval()
    edges = edges.reset_index(drop=True)
    means, stds = [], []

    for start in range(0, len(edges), batch_size):
        rows = edges.iloc[start:start + batch_size]
        batch_combined, idx_A, idx_B = collate_edges(loader, rows)
        batch_combined = loader.to_device(batch_combined, device)
        delta_y = model(batch_combined, idx_A.to(device), idx_B.to(device))
        means.append(delta_y.cpu().numpy())
        stds.append(np.zeros(len(rows), dtype=np.float64))

    return np.concatenate(means), np.concatenate(stds)


@torch.no_grad()
def predict_edges_significance(
    model: torch.nn.Module,
    edges: pd.DataFrame,
    loader: any,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Predict directional confidence s = sigmoid(logit) in [0, 1]."""
    if len(edges) == 0:
        return np.zeros(0, dtype=np.float64)

    model.eval()
    edges = edges.reset_index(drop=True)
    confs = []

    for start in range(0, len(edges), batch_size):
        rows = edges.iloc[start:start + batch_size]
        batch_combined, idx_A, idx_B = collate_edges(loader, rows)
        batch_combined = loader.to_device(batch_combined, device)
        logits = model(batch_combined, idx_A.to(device), idx_B.to(device))
        confs.append(torch.sigmoid(logits).cpu().numpy())

    return np.concatenate(confs)


@torch.no_grad()
def predict_edges_multiframe(
    model: torch.nn.Module,
    edges: pd.DataFrame,
    loader: any,
    *,
    n_frames: int,
    avg_mode: str,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-frame evaluation for 3D/4D conformer ensembles."""
    if len(edges) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    model.eval()
    loader.set_train_mode()
    edges = edges.reset_index(drop=True)
    means, stds = [], []

    for start in range(0, len(edges), batch_size):
        rows = edges.iloc[start:start + batch_size]
        B = len(rows)
        pids_A = [int(p) for p in rows["id_i"]]
        pids_B = [int(p) for p in rows["id_j"]]
        pids_all = pids_A + pids_B

        reps_A, reps_B = [], []
        for _ in range(n_frames):
            batch = loader.to_device(loader.collate(pids_all), device)
            feats = model.backbone(batch)
            reps_A.append(feats[:B])
            reps_B.append(feats[B:])

        if avg_mode == "embeddings":
            mean_fA = torch.stack(reps_A, dim=0).mean(dim=0)
            mean_fB = torch.stack(reps_B, dim=0).mean(dim=0)
            delta_y = model.pair_score(mean_fA, mean_fB)
            means.append(delta_y.cpu().numpy())
            stds.append(np.zeros(B, dtype=np.float64))
        elif avg_mode == "cartesian":
            samples = []
            for fA in reps_A:
                for fB in reps_B:
                    samples.append(model.pair_score(fA, fB))
            samples_t = torch.stack(samples, dim=0)
            means.append(samples_t.mean(dim=0).cpu().numpy())
            stds.append(samples_t.std(dim=0).cpu().numpy())
        else:
            raise ValueError(f"unknown avg_mode {avg_mode!r}")

    return np.concatenate(means), np.concatenate(stds)
