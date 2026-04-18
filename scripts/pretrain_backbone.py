"""Standalone PaiNN backbone pretraining on auxiliary-descriptor targets.

Bypasses CycloFormerCore entirely. Trains just the PaiNN backbone + a small
aux head to predict per-conformer aux features (PSA, NPSA, R_g, etc.) from a
single conformer's (node_feat, coords). Saves backbone weights for later
finetune handoff via CycloFormerModule.

Usage:
    python scripts/pretrain_backbone.py --config config/painn_pretrain.yaml

Output (in <log_dir>/<version>/):
    config.yaml               copy of the input config
    best_backbone.pth         best-by-val-aux-L1(z-score) checkpoint
    backbone_epoch{N}.pth     periodic snapshots (every save_every epochs)

Checkpoint schema:
    {
        "backbone_state_dict": PaiNNBackbone weights,
        "aux_head_state_dict": pretrain aux head weights (diagnostic only),
        "epoch":               int,
        "val_loss":            float, mean L1 on z-scored aux (lower = better),
        "aux_feature_names":   list[str], features this backbone was trained on,
        "gnn_config":          dict, backbone hps used (sanity check at finetune),
    }

At finetune time, `src.trainer.load_pretrained_state` detects the
"backbone_state_dict" key and loads only into `module.model.backbone`.
"""

import argparse
import sys
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.networks.egnn_graph_utils import get_edges_batch  # noqa: E402
from src.networks.painn_backbone import PaiNNBackbone  # noqa: E402


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(cfg["data"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ------------- load cache + CSV -----------------------------------------
    cache_path = _resolve(cfg["paths"]["cache_file"])
    csv_path = _resolve(cfg["paths"]["csv_path"])
    if not cache_path.is_file():
        raise FileNotFoundError(f"cache_file not found: {cache_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"csv_path not found: {csv_path}")

    print(f"Loading cache: {cache_path}")
    cache = torch.load(cache_path, weights_only=False, map_location="cpu")
    print(f"Loading CSV:   {csv_path}")
    df = pd.read_csv(csv_path)

    d_atom = int(cache["d_atom"])
    cache_envs = list(cache["envs"])
    aux_feature_names: list[str] = cache["aux_feature_names"]
    aux_norm_stats: dict[str, dict[str, float]] = cache["aux_norm_stats"]

    # ------------- resolve envs + features from config ----------------------
    envs: list[str] = cfg["data"]["envs"]
    for e in envs:
        if e not in cache_envs:
            raise ValueError(f"env '{e}' not in cache envs {cache_envs}")

    requested = cfg["data"].get("aux_features")
    if requested is None:
        aux_features = list(aux_feature_names)
    else:
        for name in requested:
            if name not in aux_feature_names:
                raise ValueError(
                    f"aux_feature '{name}' not in cache: {aux_feature_names}"
                )
        aux_features = list(requested)
    aux_idx = np.array([aux_feature_names.index(n) for n in aux_features])
    n_aux = len(aux_features)

    means = torch.tensor(
        [aux_norm_stats[n]["mean"] for n in aux_features], dtype=torch.float32
    ).to(device)
    stds = torch.tensor(
        [aux_norm_stats[n]["std"] for n in aux_features], dtype=torch.float32
    ).to(device)
    if (stds < 1e-8).any():
        raise ValueError(f"zero std in aux norm stats: {stds.tolist()}")

    # ------------- split molecules by pretrain_split column -----------------
    split_col = cfg["data"]["split_col"]
    if split_col not in df.columns:
        raise ValueError(f"CSV missing split column '{split_col}'")
    split_map = dict(zip(df["CycPeptMPDB_ID"].astype(str), df[split_col]))

    train_mols, val_mols = [], []
    unknown_counts: dict[str, int] = {}
    for mol in cache["molecules"]:
        mid = str(mol["CycPeptMPDB_ID"])
        label = split_map.get(mid)
        if label == "train":
            train_mols.append(mol)
        elif label == "val":
            val_mols.append(mol)
        else:
            unknown_counts[str(label)] = unknown_counts.get(str(label), 0) + 1
    print(f"Split '{split_col}': train={len(train_mols)} val={len(val_mols)} "
          f"excluded={unknown_counts}")

    # ------------- datasets + loaders ---------------------------------------
    batch_size = int(cfg["data"]["batch_size"])
    num_workers = int(cfg["data"]["num_workers"])

    train_ds = PretrainConformerDataset(train_mols, envs, aux_idx)
    val_ds = PretrainConformerDataset(val_mols, envs, aux_idx)

    train_dl = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=num_workers, drop_last=False,
    )
    val_dl = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=num_workers, drop_last=False,
    )
    print(f"Loaders: train_steps={len(train_dl)} val_steps={len(val_dl)} "
          f"bs={batch_size}")

    # ------------- model + optim --------------------------------------------
    gnn_cfg = cfg["gnn"]["painn"]
    aux_head_cfg = cfg["aux_head"]
    model = BackbonePretrainModel(
        d_atom=d_atom,
        hidden_nf=int(gnn_cfg["hidden_nf"]),
        n_layers=int(gnn_cfg["n_layers"]),
        n_rbf=int(gnn_cfg["n_rbf"]),
        cutoff=float(gnn_cfg["cutoff"]),
        n_aux=n_aux,
        aux_d_hidden=int(aux_head_cfg["d_hidden"]),
        aux_dropout=float(aux_head_cfg["dropout"]),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,} "
          f"(backbone {sum(p.numel() for p in model.backbone.parameters()):,}, "
          f"aux_head {sum(p.numel() for p in model.aux_head.parameters()):,})")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    epochs = int(cfg["training"]["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(cfg["training"]["min_lr"]),
    )

    # ------------- output dir + config copy ---------------------------------
    out_dir = _resolve(cfg["paths"]["log_dir"]) / cfg["training"]["version"]
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.yaml").open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"Output dir: {out_dir}")

    # ------------- training loop --------------------------------------------
    save_every = int(cfg["training"].get("save_every", 50))
    patience = int(cfg["training"].get("patience", 0))    # 0 = disabled
    delta = float(cfg["training"].get("delta", 0.0))
    best_val = float("inf")
    best_epoch = 0
    stale = 0
    t0 = time.time()
    stopped_early = False
    for epoch in range(1, epochs + 1):
        train_loss, train_perfeat = run_epoch(
            model, train_dl, device, means, stds, aux_features,
            optimizer=optimizer, train=True,
        )
        val_loss, val_perfeat = run_epoch(
            model, val_dl, device, means, stds, aux_features,
            optimizer=None, train=False,
        )
        scheduler.step()

        improved = val_loss < best_val - delta
        if improved:
            best_val = val_loss
            best_epoch = epoch
            stale = 0
            save_checkpoint(
                out_dir / "best_backbone.pth",
                model, epoch, val_loss, aux_features, gnn_cfg,
            )
        else:
            stale += 1

        perfeat_str = "  ".join(f"{n}={v:.3f}" for n, v in val_perfeat.items())
        print(
            f"[epoch {epoch:>4d}/{epochs}] "
            f"lr={optimizer.param_groups[0]['lr']:.2e}  "
            f"train_z_L1={train_loss:.4f}  val_z_L1={val_loss:.4f}  "
            f"best={best_val:.4f}@{best_epoch}  stale={stale}  "
            f"| val per-feat: {perfeat_str}  "
            f"elapsed={time.time() - t0:.1f}s",
            flush=True,
        )

        if epoch % save_every == 0 or epoch == epochs:
            save_checkpoint(
                out_dir / f"backbone_epoch{epoch}.pth",
                model, epoch, val_loss, aux_features, gnn_cfg,
            )

        if patience > 0 and stale >= patience:
            print(
                f"\nEarly stopping at epoch {epoch}: val loss has not improved "
                f"by > delta={delta} for {patience} epochs. "
                f"Best val z-L1 {best_val:.4f} at epoch {best_epoch}."
            )
            stopped_early = True
            break

    if not stopped_early:
        print(f"\nCompleted all {epochs} epochs. Best val z-L1: {best_val:.4f} at epoch {best_epoch}.")
    print(f"Best backbone ckpt: {out_dir / 'best_backbone.pth'}")


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------

def run_epoch(
    model, loader, device, means, stds, aux_feature_names,
    optimizer, train: bool,
):
    model.train(train)
    total_loss = 0.0
    n_batches = len(loader)
    perfeat_sum = torch.zeros(len(aux_feature_names), device=device)

    ctx = torch.enable_grad() if train else torch.inference_mode()
    with ctx:
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            pred = model(batch)                                # (B, n_aux)
            target_z = (batch["aux_target"] - means) / stds
            pred_z = (pred - means) / stds
            abs_err = torch.abs(pred_z - target_z)             # (B, n_aux)
            loss = abs_err.mean()

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            total_loss += loss.item() / n_batches
            perfeat_sum += abs_err.mean(dim=0).detach()

    perfeat = {n: float(v.item() / n_batches) for n, v in zip(aux_feature_names, perfeat_sum)}
    return total_loss, perfeat


# ---------------------------------------------------------------------------
# Model (backbone + aux head only)
# ---------------------------------------------------------------------------

class BackbonePretrainModel(nn.Module):
    """PaiNN backbone + small MLP aux head. Input: per-conformer batch.

    Output: (B, n_aux) raw predictions. z-scoring is applied in the loss.
    """

    def __init__(
        self,
        d_atom: int,
        hidden_nf: int,
        n_layers: int,
        n_rbf: int,
        cutoff: float,
        n_aux: int,
        aux_d_hidden: int,
        aux_dropout: float,
    ):
        super().__init__()
        self.backbone = PaiNNBackbone(
            d_atom=d_atom,
            hidden_nf=hidden_nf,
            n_layers=n_layers,
            n_rbf=n_rbf,
            cutoff=cutoff,
        )
        self.aux_head = nn.Sequential(
            nn.Linear(hidden_nf, aux_d_hidden),
            nn.SiLU(),
            nn.Dropout(aux_dropout),
            nn.Linear(aux_d_hidden, n_aux),
        )

    def forward(self, batch: dict) -> torch.Tensor:
        h = batch["node_feat"]       # (B, N, F)
        x = batch["coords"]          # (B, N, 3)
        mask = batch["atom_mask"]    # (B, N) bool

        B, N, F = h.shape
        h_flat = h.reshape(B * N, F)
        x_flat = x.reshape(B * N, 3)

        edges, _ = get_edges_batch(N, B, device=h_flat.device)
        node_valid = mask.reshape(B * N)
        row, col = edges
        keep = node_valid[row] & node_valid[col]
        edges = [row[keep], col[keep]]

        h_out = self.backbone(h_flat, x_flat, edges)  # (B*N, hidden_nf)

        h_graphs = h_out.reshape(B, N, -1)
        mask_bc = mask.unsqueeze(-1).to(h_graphs.dtype)
        pooled = (h_graphs * mask_bc).sum(dim=1)       # (B, hidden_nf)

        return self.aux_head(pooled)                   # (B, n_aux)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PretrainConformerDataset(Dataset):
    """One item = (molecule, env) — yields a random conformer each __getitem__.

    Each epoch's iteration covers every (mol, env) pair exactly once; the
    random conformer index is drawn via torch's global RNG, which DataLoader
    auto-seeds uniquely per worker (base_seed + worker_id), so worker draws
    are decorrelated while the full sequence remains reproducible given the
    seed set at main() startup.
    """

    def __init__(self, molecules, envs, aux_idx):
        self.molecules = molecules
        self.envs = envs
        self.aux_idx = aux_idx
        self.items = [(mi, env) for mi in range(len(molecules)) for env in envs]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        mol_i, env = self.items[idx]
        mol = self.molecules[mol_i]
        frames = mol["envs"][env]
        frame_idx = int(torch.randint(len(frames), (1,)).item())
        _, coords = frames[frame_idx]
        aux_row = mol["aux_targets"][env][frame_idx]  # shape (N_aux_total,)

        node_feat = torch.as_tensor(mol["node_feat"], dtype=torch.float32)
        coords_t = torch.as_tensor(coords, dtype=torch.float32)
        aux_target = torch.as_tensor(aux_row, dtype=torch.float32)[self.aux_idx.tolist()]

        return {
            "node_feat": node_feat,
            "coords": coords_t,
            "aux_target": aux_target,
        }


def collate_fn(items):
    B = len(items)
    sizes = [item["node_feat"].shape[0] for item in items]
    N_max = max(sizes)
    F = items[0]["node_feat"].shape[1]

    node_feat = torch.zeros(B, N_max, F, dtype=torch.float32)
    coords = torch.zeros(B, N_max, 3, dtype=torch.float32)
    atom_mask = torch.zeros(B, N_max, dtype=torch.bool)
    aux_targets = torch.stack([item["aux_target"] for item in items], dim=0)

    for i, item in enumerate(items):
        n = sizes[i]
        node_feat[i, :n] = item["node_feat"]
        coords[i, :n] = item["coords"]
        atom_mask[i, :n] = True

    return {
        "node_feat": node_feat,
        "coords": coords,
        "atom_mask": atom_mask,
        "aux_target": aux_targets,
    }


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: Path, model, epoch: int, val_loss: float,
    aux_feature_names, gnn_cfg: dict,
) -> None:
    torch.save(
        {
            "backbone_state_dict": model.backbone.state_dict(),
            "aux_head_state_dict": model.aux_head.state_dict(),
            "epoch": epoch,
            "val_loss": val_loss,
            "aux_feature_names": list(aux_feature_names),
            "gnn_config": dict(gnn_cfg),
        },
        str(path),
    )


def _resolve(p: str) -> Path:
    q = Path(p)
    if q.is_absolute():
        return q
    return REPO_ROOT / q


if __name__ == "__main__":
    main()
