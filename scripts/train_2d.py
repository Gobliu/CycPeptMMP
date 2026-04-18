"""Training entrypoint for 2D molecular baselines (DMPNN, etc.).

Distinct from scripts/main_train.py — does not use CycloFormerCore,
no conformer transformer, no aux-feature prediction. Just a 2D graph
model (DMPNN) producing a scalar PAMPA prediction.

Reuses:
    - ``src.mol_loader.MolLoader`` for split + cache loading + balanced sampling
    - ``src.mol_dataset.conformer_collate_fn`` for batched tensors
    - the same PAMPA label normalization ([-8, -4] -> [-1, 1])

Usage:
    python scripts/train_2d.py --config config/dmpnn_baseline.yaml
"""

import argparse
import copy
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.mol_loader import MolLoader, get_conformer_selection_kwargs  # noqa: E402
from src.models_2d.dmpnn import DMPNN, DMPNNHead  # noqa: E402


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

    split_val = cfg["data"]["split"]
    if isinstance(split_val, list):
        # Multi-split mode: run each sequentially, append `_split{s}` to version,
        # combine test predictions + per-split test metrics into one CSV.
        base_version = str(cfg["training"]["version"])
        rows = []
        all_preds = []
        for s in split_val:
            per_cfg = copy.deepcopy(cfg)
            per_cfg["data"]["split"] = s
            per_cfg["training"]["version"] = f"{base_version}_split{s}"
            logging.info(f"===== Running split {s}  (version={per_cfg['training']['version']}) =====")
            metrics, preds_df = run_one_split(per_cfg)
            rows.append({"split": s, **metrics})
            preds_df["split"] = s
            all_preds.append(preds_df)

        out_root = _resolve(cfg["paths"]["log_dir"])
        summary = pd.DataFrame(rows)
        summary.to_csv(out_root / f"{base_version}_splits_summary.csv", index=False)
        pd.concat(all_preds, ignore_index=True).to_csv(
            out_root / f"{base_version}_splits_predictions.csv", index=False
        )
        print("\n=== Per-split test metrics ===")
        print(summary.to_string(index=False))
        mean_row = summary[["mae", "rmse", "r2", "pearson"]].mean()
        std_row = summary[["mae", "rmse", "r2", "pearson"]].std()
        print(f"\nMean across {len(summary)} splits: " +
              "  ".join(f"{c}={mean_row[c]:.4f}±{std_row[c]:.4f}" for c in mean_row.index))
    else:
        run_one_split(cfg)


def run_one_split(cfg: dict) -> tuple[dict, pd.DataFrame]:
    """Train + test a single-split run from ``cfg``.

    Returns: (test_metrics_dict, test_predictions_df)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(cfg["data"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ---- output dir + config copy + logging -------------------------------
    out_dir = _resolve(cfg["paths"]["log_dir"]) / f"run_{cfg['training']['version']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_logging(out_dir)
    logging.info(f"CLI command: {' '.join(sys.argv)}")
    with (out_dir / "config.yaml").open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # ---- data loader ------------------------------------------------------
    dc = cfg["data"]
    cache_file = _resolve(cfg["paths"]["cache_file"])
    env = dc["env"] if isinstance(dc["env"], list) else [dc["env"]]

    bin_counts_file = dc.get("bin_counts_file")
    loader = MolLoader(
        csv_path=_resolve(cfg["paths"]["csv_path"]),
        cache_file=cache_file,
        env=env,
        **get_conformer_selection_kwargs(dc),
        rep_frame_only=dc["rep_frame_only"],
        split=dc["split"],
        batch_size=dc["batch_size"],
        num_workers=dc["num_workers"],
        balanced_sampling=dc.get("balanced_sampling", "none") or "none",
        bin_counts_file=_resolve(bin_counts_file) if bin_counts_file else None,
    )

    train_dl = loader.train_dataloader()
    val_dl = loader.val_dataloader()
    test_dl = loader.test_dataloader()
    logging.info(f"Splits — train: {len(loader.ds_train)}  val: {len(loader.ds_val)}  test: {len(loader.ds_test)}")

    # ---- model -----------------------------------------------------------
    mcfg = cfg["model"]
    if mcfg["type"] != "dmpnn":
        raise ValueError(f"Unsupported model type for 2D training: {mcfg['type']!r}")
    dmpnn_cfg = mcfg["dmpnn"]
    head_cfg = cfg["head"]

    backbone = DMPNN(
        d_atom=loader.d_atom,
        n_bond_types=int(dmpnn_cfg["n_bond_types"]),
        d_hidden=int(dmpnn_cfg["d_hidden"]),
        depth=int(dmpnn_cfg["depth"]),
        dropout=float(dmpnn_cfg["dropout"]),
        d_out=int(dmpnn_cfg["d_out"]),
    ).to(device)
    head = DMPNNHead(
        d_in=int(dmpnn_cfg["d_out"]),
        d_hidden=int(head_cfg["d_hidden"]),
        dropout=float(head_cfg["dropout"]),
    ).to(device)
    model = Model2D(backbone, head).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    logging.info(f"DMPNN + head params: {n_params:,}")

    # ---- optimizer + scheduler + loss ------------------------------------
    tc = cfg["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tc["learning_rate"]),
        weight_decay=float(tc["weight_decay"]),
    )
    epochs = int(tc["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(tc.get("min_lr", 1e-6)),
    )
    loss_name = tc.get("loss", "l1")
    if loss_name == "l1":
        criterion = nn.L1Loss()
    elif loss_name == "mse":
        criterion = nn.MSELoss()
    else:
        raise ValueError(f"Unsupported loss for 2D training: {loss_name!r}")

    # ---- training loop ---------------------------------------------------
    patience = int(tc.get("patience", 0))
    delta = float(tc.get("delta", 0.0))
    best_val = float("inf")
    best_epoch = 0
    stale = 0
    t0 = time.time()
    best_ckpt = out_dir / "best_epoch_ckpt.pth"

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_dl, device, criterion, optimizer=optimizer, train=True)
        val_loss, val_mae, val_rmse, val_r2, val_pearson = run_eval(model, val_dl, device, criterion)
        scheduler.step()

        improved = val_mae < best_val - delta
        if improved:
            best_val = val_mae
            best_epoch = epoch
            stale = 0
            torch.save({
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "val_mae": val_mae,
            }, best_ckpt)
        else:
            stale += 1

        logging.info(
            f"Epoch {epoch:>4d}/{epochs}  lr={optimizer.param_groups[0]['lr']:.2e}  "
            f"train_loss={train_loss:.4f}  val_mae={val_mae:.4f}  val_rmse={val_rmse:.4f}  "
            f"best={best_val:.4f}@{best_epoch}  stale={stale}  "
            f"elapsed={time.time() - t0:.1f}s"
        )

        if patience > 0 and stale >= patience:
            logging.info(
                f"Early stopping at epoch {epoch}: val_mae hasn't improved by >"
                f"{delta} for {patience} epochs."
            )
            break

    # ---- test on best checkpoint ----------------------------------------
    ck = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    test_loss, test_mae, test_rmse, test_r2, test_pearson = run_eval(model, test_dl, device, criterion)
    logging.info(
        f"TEST (best ckpt epoch {ck['epoch']}): "
        f"MAE={test_mae:.4f}  RMSE={test_rmse:.4f}  R²={test_r2:.4f}  Pearson={test_pearson:.4f}"
    )

    # Save test predictions for later fusion / analysis
    preds, targets, ids = collect_predictions(model, test_dl, device)
    preds_df = pd.DataFrame({
        "CycPeptMPDB_ID": ids,
        "target": targets,
        "pred": preds,
    })
    preds_df.to_csv(out_dir / "test_predictions.csv", index=False)
    logging.info(f"Wrote test predictions → {out_dir / 'test_predictions.csv'}")

    metrics = {
        "mae": test_mae,
        "rmse": test_rmse,
        "r2": test_r2,
        "pearson": test_pearson,
        "best_epoch": int(ck["epoch"]),
    }
    return metrics, preds_df


# ---------------------------------------------------------------------------
# Model wrapper + eval helpers
# ---------------------------------------------------------------------------

class Model2D(nn.Module):
    """Compose DMPNN backbone + prediction head."""
    def __init__(self, backbone: DMPNN, head: DMPNNHead):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, batch: dict) -> torch.Tensor:
        # 2D cache keys duplicate topology across conformer dim; take the slice at N_conf=0.
        node_feat = batch["node_feat"][:, 0]    # (B, N, d_atom)
        bond_type = batch["bond_type"][:, 0]    # (B, N, N)
        atom_mask = batch["atom_mask"]          # (B, N)
        h = self.backbone(node_feat, bond_type, atom_mask)  # (B, d_out)
        return self.head(h)                                  # (B, 1)


def run_epoch(model, loader, device, criterion, optimizer, train: bool) -> float:
    model.train(train)
    total_loss = 0.0
    n_batches = len(loader)
    ctx = torch.enable_grad() if train else torch.inference_mode()
    with ctx:
        for batch in loader:
            batch = _to_device(batch, device)
            pred = model(batch).flatten()
            target = batch["target"].flatten()
            loss = criterion(pred, target)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() / n_batches
    return total_loss


def run_eval(model, loader, device, criterion) -> tuple[float, float, float, float, float]:
    """Returns (loss, mae, rmse, r2, pearson)."""
    preds, targets, _ = collect_predictions(model, loader, device)
    err = preds - targets
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((targets - targets.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    pearson = float(np.corrcoef(preds, targets)[0, 1]) if len(preds) > 1 else float("nan")
    loss = float(np.abs(err).mean())  # match L1 reporting regardless of criterion
    return loss, mae, rmse, r2, pearson


def collect_predictions(model, loader, device) -> tuple[np.ndarray, np.ndarray, list]:
    model.eval()
    preds_list, targets_list, id_list = [], [], []
    with torch.inference_mode():
        for batch in loader:
            batch = _to_device(batch, device)
            pred = model(batch).flatten().detach().cpu().numpy()
            target = batch["target"].flatten().detach().cpu().numpy()
            preds_list.append(pred)
            targets_list.append(target)
            id_list.extend(batch["CycPeptMPDB_ID"])
    return np.concatenate(preds_list), np.concatenate(targets_list), id_list


# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------

def _to_device(batch: dict, device) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def _resolve(p) -> Path:
    q = Path(p)
    return q if q.is_absolute() else REPO_ROOT / q


def _configure_logging(out_dir: Path) -> None:
    """Reset handlers so each split's train.log is independent."""
    root = logging.getLogger()
    for h in list(root.handlers):
        h.close()
        root.removeHandler(h)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(out_dir / "train.log", mode="w")
    sh = logging.StreamHandler(sys.stdout)
    fh.setFormatter(formatter)
    sh.setFormatter(formatter)
    root.setLevel(logging.INFO)
    root.addHandler(fh)
    root.addHandler(sh)


if __name__ == "__main__":
    main()
