"""Train a PyG 2D-GNN single-peptide baseline (AttentiveFP / GIN-VN /
GraphGPS) on Kelly-only PAMPA_norm regression.

YAML-config-driven (same convention as
``scripts/main_train_matched_molecular_pair_graph.py``). Output mirrors
the chemprop CLI baseline so the existing pair-eval pipeline
(``scripts/main_eval_chemprop_baseline_pair.py``) can consume it after
a small adapter:

    <experiments_dir>/
        config.yaml                 # copy of the resolved config
        training_log.csv            # per-epoch loss + val MAE
        best_ckpt.pth               # best by val MAE
        per_peptide_predictions.csv # all 1396 peptides: id, smiles, pred,
                                    # true, role (train/val/test)

Run:
    conda activate ensemformer
    python scripts/main_train_pyg_baseline.py \\
        --config config/pyg_baseline_kelly_attentivefp.yaml
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader as _TorchDataLoader  # noqa: F401  (typing only)

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.transforms import AddRandomWalkPE
from ogb.utils.mol import smiles2graph

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.models_2d.pyg_baselines import build_pyg_baseline  # noqa: E402
from src.utils import seed_everything, get_next_version  # noqa: E402


# ===========================================================================
# Top-level: load + train + write per-peptide predictions
# ===========================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument("--config", type=pathlib.Path, required=True,
                        help="YAML config; see config/pyg_baseline_kelly_attentivefp.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())

    run_dir = _resolve_run_dir(cfg["paths"]["experiments_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    _setup_logging(run_dir)
    logging.info("CLI: %s", " ".join(sys.argv))
    logging.info("Resolved config:\n%s", yaml.safe_dump(cfg, sort_keys=False))
    shutil.copy2(args.config, run_dir / "config.yaml")

    seed_everything(cfg["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, all_loader, all_meta = _build_dataloaders(cfg)
    model = build_pyg_baseline(cfg["model"]["kind"], cfg["model"]["hp"]).to(device)
    logging.info("model: %s | params=%d", cfg["model"]["kind"],
                 sum(p.numel() for p in model.parameters()))

    best_val_mae = _run_training(cfg, model, train_loader, val_loader, run_dir, device)
    logging.info("training done | best_val_mae=%.4f", best_val_mae)

    _write_per_peptide_predictions(model, all_loader, all_meta, run_dir, device)
    logging.info("predictions written: %s", run_dir / "per_peptide_predictions.csv")


# ===========================================================================
# Data loading + featurization
# ===========================================================================
def _build_dataloaders(cfg: dict):
    """Read CSV, OGB-featurize each SMILES, attach RWPE if requested,
    return (train, val, all) PyG DataLoaders + per-peptide metadata.
    """
    csv_path = pathlib.Path(cfg["paths"]["split_csv"])
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["SMILES", "PAMPA_norm"]).reset_index(drop=True)

    split_col = f"strat_split_{cfg['data']['split_k']}"
    if split_col not in df.columns:
        raise KeyError(f"missing split column {split_col} in {csv_path}")

    pe_transform = None
    if cfg["model"]["kind"] == "graphgps":
        walk_length = cfg["model"]["hp"]["walk_length"]
        pe_transform = AddRandomWalkPE(walk_length=walk_length, attr_name="pe")

    data_list = []
    meta = []
    for _, row in df.iterrows():
        g = smiles2graph(row["SMILES"])
        d = Data(
            x=torch.from_numpy(g["node_feat"]).long(),
            edge_index=torch.from_numpy(g["edge_index"]).long(),
            edge_attr=torch.from_numpy(g["edge_feat"]).long(),
            y=torch.tensor([row["PAMPA_norm"]], dtype=torch.float),
        )
        if pe_transform is not None:
            d = pe_transform(d)
        data_list.append(d)
        meta.append({
            "CycPeptMPDB_ID": int(row["CycPeptMPDB_ID"]),
            "SMILES": row["SMILES"],
            "true": float(row["PAMPA_norm"]),
            "role": row[split_col],
        })

    roles = np.array([m["role"] for m in meta])
    train_idx = np.where(roles == "train")[0]
    val_idx = np.where(roles == "val")[0]

    bs = cfg["training"]["batch_size"]
    train_loader = PyGDataLoader([data_list[i] for i in train_idx], batch_size=bs, shuffle=True)
    val_loader   = PyGDataLoader([data_list[i] for i in val_idx], batch_size=bs, shuffle=False)
    all_loader   = PyGDataLoader(data_list, batch_size=bs, shuffle=False)
    logging.info("dataset: %d total | train=%d val=%d test=%d",
                 len(data_list), int((roles == "train").sum()),
                 int((roles == "val").sum()), int((roles == "test").sum()))
    return train_loader, val_loader, all_loader, meta


# ===========================================================================
# Training loop (warmup-cosine LR schedule + early stopping by val MAE)
# ===========================================================================
def _run_training(cfg, model, train_loader, val_loader, run_dir, device) -> float:
    epochs = cfg["training"]["max_epochs"]
    patience = cfg["training"]["patience"]
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["training"]["init_lr"])
    scheduler = _make_warmup_cosine_lr(
        optimizer,
        warmup_epochs=cfg["training"]["warmup_epochs"],
        total_epochs=epochs,
        init_lr=cfg["training"]["init_lr"],
        max_lr=cfg["training"]["max_lr"],
        final_lr=cfg["training"]["final_lr"],
    )

    log_path = run_dir / "training_log.csv"
    log_path.write_text("epoch,train_loss,val_mae,lr\n")

    best_val_mae = float("inf")
    best_epoch = -1
    epochs_since_best = 0

    for epoch in range(epochs):
        train_loss = _train_one_epoch(model, train_loader, optimizer, device)
        val_mae = _eval_mae(model, val_loader, device)
        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        with log_path.open("a") as fh:
            fh.write(f"{epoch},{train_loss:.6f},{val_mae:.6f},{cur_lr:.6e}\n")

        improved = val_mae < best_val_mae
        if improved:
            best_val_mae = val_mae
            best_epoch = epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_mae": val_mae},
                       run_dir / "best_ckpt.pth")
            epochs_since_best = 0
        else:
            epochs_since_best += 1
        logging.info("epoch %d  train/loss=%.5f  val/MAE=%.4f  lr=%.2e%s",
                     epoch, train_loss, val_mae, cur_lr,
                     "  [best]" if improved else "")
        if epochs_since_best >= patience:
            logging.info("early stop: %d epochs without val improvement", patience)
            break

    ckpt = torch.load(run_dir / "best_ckpt.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    logging.info("loaded best ckpt | epoch=%d val_mae=%.4f", best_epoch, best_val_mae)
    return best_val_mae


def _train_one_epoch(model, loader, optimizer, device) -> float:
    model.train()
    total_loss, total_n = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        pred = model(batch)
        loss = nn.functional.mse_loss(pred, batch.y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
        total_n += batch.num_graphs
    return total_loss / max(total_n, 1)


@torch.no_grad()
def _eval_mae(model, loader, device) -> float:
    model.eval()
    abs_err, n = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch)
        abs_err += (pred - batch.y.view(-1)).abs().sum().item()
        n += batch.num_graphs
    return abs_err / max(n, 1)


@torch.no_grad()
def _write_per_peptide_predictions(model, all_loader, meta, run_dir, device) -> None:
    model.eval()
    preds = []
    for batch in all_loader:
        batch = batch.to(device)
        preds.append(model(batch).cpu().numpy())
    preds = np.concatenate(preds, axis=0)
    df = pd.DataFrame(meta)
    df["pred"] = preds
    df.to_csv(run_dir / "per_peptide_predictions.csv", index=False)


# ===========================================================================
# LR schedule + plumbing helpers
# ===========================================================================
def _make_warmup_cosine_lr(optimizer, warmup_epochs, total_epochs,
                           init_lr, max_lr, final_lr):
    """Match the chemprop fair-sweep schedule: linear warmup init_lr -> max_lr
    over ``warmup_epochs``, then cosine decay max_lr -> final_lr to ``total_epochs``.
    """
    def lr_at(epoch):
        if epoch < warmup_epochs:
            t = (epoch + 1) / max(warmup_epochs, 1)
            return (init_lr + t * (max_lr - init_lr)) / max_lr
        t = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        cos = 0.5 * (1 + np.cos(np.pi * t))
        return (final_lr + (max_lr - final_lr) * cos) / max_lr
    for g in optimizer.param_groups:
        g["lr"] = max_lr
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_at)


def _resolve_run_dir(rel_or_abs: str) -> pathlib.Path:
    p = pathlib.Path(rel_or_abs)
    if not p.is_absolute():
        p = _REPO_ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    version = get_next_version(p)
    return p / f"run_{version}"


def _setup_logging(run_dir: pathlib.Path) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(run_dir / "train.log", mode="w"),
        ],
    )


if __name__ == "__main__":
    main()
