"""MMP-aware training entrypoint.

Trains a model for matched-molecular-pair learning:

    - Toggle B per-source sampling (W/N share a 50/50 toggling slot).
    - Prevalence-weighted L_pep_mse via the static ``loss_weight`` field on
      each peptide.
    - Combined train loss ``L = L_pair + λ · L_pep_mse`` (or plain MAE for the
      comparison baseline).
    - Whole-pass val/test evaluation via ``mmp_eval_loss``: per-source
      L_pair / L_pep_mse / BCE plus prevalence-weighted aggregates.

See ``docs/design/matched-molecular-pair-design.md`` for the design.

Currently supports the **DMPNN** 2D backbone via ``model.type: dmpnn``.
4D backbones (egnn / cpmp / se3t) plug in by extending
``_build_model``; the loss / loader path is backbone-agnostic.

Usage::

    python scripts/main_train_mmp.py --config config/mmp_dmpnn.yaml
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

from src.mmp_loader import MMPLoader, SOURCE_NAMES
from src.mmp_loss import (
    PairConfidenceBCE,
    mae_train_loss,
    mmp_eval_loss,
    mmp_train_loss,
)
from src.models_2d.dmpnn import DMPNN, DMPNNHead


# -----------------------------------------------------------------------------
# Entrypoint
# -----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)

    split_val = cfg["data"]["split"]
    if isinstance(split_val, list):
        # Multi-split: run each, append `_split{s}` to the version, combine summary.
        base_version = str(cfg["training"]["version"])
        rows: list[dict] = []
        all_preds: list[pd.DataFrame] = []
        for s in split_val:
            per_cfg = copy.deepcopy(cfg)
            per_cfg["data"]["split"] = s
            per_cfg["training"]["version"] = f"{base_version}_split{s}"
            logging.info(
                f"===== Running split {s}  "
                f"(version={per_cfg['training']['version']}) ====="
            )
            row, preds = run_one_split(per_cfg)
            rows.append({"split": s, **row})
            preds = preds.copy()
            preds["split"] = s
            all_preds.append(preds)

        out_root = _resolve(cfg["paths"]["log_dir"])
        summary = pd.DataFrame(rows)
        summary.to_csv(out_root / f"{base_version}_splits_summary.csv", index=False)
        pd.concat(all_preds, ignore_index=True).to_csv(
            out_root / f"{base_version}_splits_predictions.csv", index=False,
        )
        print("\n=== Per-split test metrics ===")
        print(summary.to_string(index=False))
        agg_cols = [
            c for c in ("l_pair_agg", "l_pep_mse_agg", "bce_agg", "rmse_agg")
            if c in summary.columns
        ]
        if agg_cols:
            mean_row = summary[agg_cols].mean()
            std_row = summary[agg_cols].std()
            print(
                f"\nMean across {len(summary)} splits: "
                + "  ".join(f"{c}={mean_row[c]:.4f}±{std_row[c]:.4f}" for c in agg_cols)
            )
    else:
        run_one_split(cfg)


# -----------------------------------------------------------------------------
# Per-split run
# -----------------------------------------------------------------------------

def run_one_split(cfg: dict) -> tuple[dict, pd.DataFrame]:
    """Train + test on one split. Return (test metrics row, per-peptide test preds)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(cfg["data"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_dir = _resolve(cfg["paths"]["log_dir"]) / f"run_{cfg['training']['version']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_logging(out_dir)
    logging.info(f"CLI command: {' '.join(sys.argv)}")
    with (out_dir / "config.yaml").open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # ---- Data: MMPLoader (toggle B, prevalence weights) ------------------
    dc = cfg["data"]
    loader = MMPLoader(
        csv_path=_resolve(cfg["paths"]["csv_path"]),
        cache_file=_resolve(cfg["paths"]["cache_file"]),
        env=dc["env"] if isinstance(dc["env"], list) else [dc["env"]],
        total_conformers=int(dc["total_conformers"]),
        conformers_per_env=int(dc["conformers_per_env"]),
        split=int(dc["split"]),
        train_sources=list(dc["train_sources"]),
        eval_sources=list(dc["eval_sources"]),
        k_large=int(dc["k_large"]),
        k_small=int(dc["k_small"]),
        num_train_batches_per_epoch=int(dc["num_train_batches_per_epoch"]),
        num_workers=int(dc["num_workers"]),
        seed=seed,
    )
    train_dl = loader.train_dataloader()
    val_dl   = loader.val_dataloader()
    test_dl  = loader.test_dataloader()
    logging.info(
        f"Splits — train: {len(loader.ds_train)}  "
        f"val: {len(loader.ds_val)}  test: {len(loader.ds_test)}"
    )

    # ---- Model -----------------------------------------------------------
    model = _build_model(cfg["model"], cfg["head"], loader.d_atom).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Model params: {n_params:,}")

    # ---- Optimizer + scheduler ------------------------------------------
    tc = cfg["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tc["learning_rate"]),
        weight_decay=float(tc["weight_decay"]),
    )
    epochs = int(tc["epochs"])
    batches_per_epoch = len(train_dl)
    total_steps = epochs * batches_per_epoch
    scheduler = _build_scheduler(optimizer, tc, total_steps, batches_per_epoch)

    # ---- Loss dispatch --------------------------------------------------
    loss_type = tc["loss"]                        # "mmp" or "mae"
    lambda_pep_mse = float(tc.get("lambda_pep_mse", 0.05))
    confidence_sigma = float(tc.get("confidence_sigma", 0.13))
    bce_fn = PairConfidenceBCE(sigma=confidence_sigma)
    if loss_type not in ("mmp", "mae"):
        raise ValueError(f"training.loss must be 'mmp' or 'mae', got {loss_type!r}.")
    logging.info(
        f"Loss: {loss_type}  "
        f"(λ_pep_mse={lambda_pep_mse}, confidence σ={confidence_sigma})"
    )

    # ---- Training loop --------------------------------------------------
    patience = int(tc.get("patience", 0))
    delta = float(tc.get("delta", 0.0))
    best_val = float("inf")
    best_epoch = 0
    ckpt_path = out_dir / "best_epoch_ckpt.pth"
    stale = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        train_loss_avg = run_train_epoch(
            model, train_dl, device, loss_type, lambda_pep_mse, optimizer, scheduler,
        )
        val_metrics = run_eval(
            model, val_dl, device, bce_fn, loader.n_s_val,
        )
        # Selection criterion: combined train objective on val.
        # (For loss_type="mae" the combined still works — λ·L_pep_mse adds a small
        #  consistent term; main signal is L_pair_agg.)
        val_combined = val_metrics["l_pair_agg"] + lambda_pep_mse * val_metrics["l_pep_mse_agg"]

        if val_combined < best_val - delta:
            best_val = val_combined
            best_epoch = epoch
            torch.save({
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "val_combined": val_combined,
                "val_metrics": val_metrics,
            }, ckpt_path)
            stale = 0
        else:
            stale += 1

        logging.info(
            f"Epoch {epoch:>4d}/{epochs}  "
            f"lr={optimizer.param_groups[0]['lr']:.2e}  "
            f"train={train_loss_avg:.4f}  "
            f"val_pair={val_metrics['l_pair_agg']:.4f}  "
            f"val_pep_mse={val_metrics['l_pep_mse_agg']:.4f}  "
            f"val_bce={val_metrics['bce_agg']:.4f}  "
            f"val_combined={val_combined:.4f}  "
            f"best={best_val:.4f}@{best_epoch}  stale={stale}  "
            f"elapsed={time.time() - t0:.1f}s"
        )

        if patience > 0 and stale >= patience:
            logging.info(
                f"Early stopping at epoch {epoch}: val_combined hasn't improved by "
                f">{delta} for {patience} epochs."
            )
            break

    # ---- Test eval at best checkpoint -----------------------------------
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    test_metrics = run_eval(model, test_dl, device, bce_fn, loader.n_s_test)
    pred_data = collect_predictions(model, test_dl, device)
    preds_df = pd.DataFrame({
        "CycPeptMPDB_ID": pred_data["ids"],
        "source":         pred_data["sources"],
        "target":         pred_data["targets"],
        "pred":           pred_data["preds"],
    })
    preds_df.to_csv(out_dir / "test_predictions.csv", index=False)

    logging.info(
        f"TEST (best @ epoch {ck['epoch']}): "
        f"l_pair_agg={test_metrics['l_pair_agg']:.4f}  "
        f"l_pep_mse_agg={test_metrics['l_pep_mse_agg']:.4f}  "
        f"bce_agg={test_metrics['bce_agg']:.4f}"
    )
    for s in SOURCE_NAMES:
        logging.info(
            f"  TEST per-source [{s:<9s}]: "
            f"l_pair={test_metrics['l_pair_per_src'][s]:.4f}  "
            f"l_pep_mse={test_metrics['l_pep_mse_per_src'][s]:.4f}  "
            f"bce={test_metrics['bce_per_src'][s]:.4f}"
        )

    row = {
        "best_epoch":  int(ck["epoch"]),
        "l_pair_agg":  test_metrics["l_pair_agg"],
        "l_pep_mse_agg":   test_metrics["l_pep_mse_agg"],
        "bce_agg":     test_metrics["bce_agg"],
        **{f"l_pair_{s}": test_metrics["l_pair_per_src"][s] for s in SOURCE_NAMES},
        **{f"l_pep_mse_{s}":  test_metrics["l_pep_mse_per_src"][s]  for s in SOURCE_NAMES},
        **{f"bce_{s}":    test_metrics["bce_per_src"][s]    for s in SOURCE_NAMES},
    }
    return row, preds_df


# -----------------------------------------------------------------------------
# Train / eval inner loops
# -----------------------------------------------------------------------------

def run_train_epoch(
    model, loader, device, loss_type: str, lambda_pep_mse: float,
    optimizer, scheduler,
) -> float:
    """One training epoch. Returns mean per-batch combined loss."""
    model.train()
    n_batches = len(loader)
    total = 0.0
    for batch in loader:
        batch = _to_device(batch, device)
        pred = model(batch)
        if loss_type == "mmp":
            losses = mmp_train_loss(
                pred=pred,
                target=batch["target"],
                source=batch["source"],
                loss_weight=batch["loss_weight"],
                lambda_pep_mse=lambda_pep_mse,
            )
        else:   # mae
            losses = mae_train_loss(pred=pred, target=batch["target"])
        loss = losses["loss"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total += loss.item() / n_batches
    return total


def run_eval(model, loader, device, bce_fn, n_s_split: dict) -> dict:
    """Whole-pass eval. Forward all peptides, then call mmp_eval_loss."""
    model.eval()
    pd_data = collect_predictions(model, loader, device)
    preds   = torch.tensor(pd_data["preds"])
    targets = torch.tensor(pd_data["targets"])
    sources = pd_data["sources"]
    return mmp_eval_loss(preds, targets, sources, n_s_split, bce_fn)


def collect_predictions(model, loader, device) -> dict:
    """Forward over a loader, return ids/sources/targets/preds as Python lists / np arrays."""
    model.eval()
    ids, sources, targets, preds = [], [], [], []
    with torch.inference_mode():
        for batch in loader:
            batch_dev = _to_device(batch, device)
            pred = model(batch_dev).flatten().detach().cpu().numpy()
            preds.append(pred)
            targets.append(batch["target"].flatten().numpy())
            ids.extend(batch["CycPeptMPDB_ID"])
            sources.extend(batch["source"])
    return {
        "preds":   np.concatenate(preds),
        "targets": np.concatenate(targets),
        "ids":     ids,
        "sources": sources,
    }


# -----------------------------------------------------------------------------
# Model + scheduler builders
# -----------------------------------------------------------------------------

class _DMPNNWrapper(nn.Module):
    """Wraps DMPNN backbone + head into a ``forward(batch) -> (B,)`` callable."""

    def __init__(self, backbone: DMPNN, head: DMPNNHead):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, batch: dict) -> torch.Tensor:
        # 2D mode: take topology slice at conformer index 0; bond_features is molecule-level.
        node_feat     = batch["node_feat"][:, 0]
        bond_features = batch["bond_features"]
        atom_mask     = batch["atom_mask"]
        h = self.backbone(node_feat, bond_features, atom_mask)
        return self.head(h)


def _build_model(model_cfg: dict, head_cfg: dict, d_atom: int) -> nn.Module:
    """Construct the prediction model from config. Currently supports 'dmpnn'."""
    mtype = model_cfg["type"]
    if mtype == "dmpnn":
        dc = model_cfg["dmpnn"]
        backbone = DMPNN(
            d_atom=d_atom,
            d_bond_feat=int(dc["d_bond_feat"]),
            d_hidden=int(dc["d_hidden"]),
            depth=int(dc["depth"]),
            dropout=float(dc["dropout"]),
            d_out=int(dc["d_out"]),
            aggregation_norm=float(dc["aggregation_norm"]),
        )
        head = DMPNNHead(
            d_in=int(dc["d_out"]),
            d_hidden=int(head_cfg["d_hidden"]),
            dropout=float(head_cfg["dropout"]),
        )
        return _DMPNNWrapper(backbone, head)
    raise NotImplementedError(
        f"model.type={mtype!r} not yet wired in main_train_mmp. "
        "Supported: 'dmpnn'. 4D backbones (egnn / cpmp / se3t) come next."
    )


def _build_scheduler(optimizer, tc: dict, total_steps: int, batches_per_epoch: int):
    """Per-step LR scheduler. Mirrors train_2d.py dispatch."""
    sched_cfg = tc.get("scheduler", {"type": "cosine"})
    sched_type = sched_cfg.get("type", "cosine")
    if sched_type == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps,
            eta_min=float(tc.get("min_lr", 1e-6)),
        )
    if sched_type == "noam":
        init_lr_v  = float(sched_cfg["init_lr"])
        max_lr_v   = float(sched_cfg["max_lr"])
        final_lr_v = float(sched_cfg["final_lr"])
        warmup_steps   = int(sched_cfg["warmup_epochs"]) * batches_per_epoch
        cooldown_steps = total_steps - warmup_steps
        for pg in optimizer.param_groups:
            pg["lr"] = init_lr_v
        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return step * (max_lr_v - init_lr_v) / warmup_steps / init_lr_v + 1.0
            if step < warmup_steps + cooldown_steps:
                cooldown_factor = (final_lr_v / max_lr_v) ** (1.0 / cooldown_steps)
                return (max_lr_v * (cooldown_factor ** (step - warmup_steps))) / init_lr_v
            return final_lr_v / init_lr_v
        return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    raise ValueError(f"Unknown scheduler.type: {sched_type!r}")


# -----------------------------------------------------------------------------
# Plumbing
# -----------------------------------------------------------------------------

def _to_device(batch: dict, device) -> dict:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
    return out


def _resolve(p) -> Path:
    q = Path(p)
    return q if q.is_absolute() else REPO_ROOT / q


def _configure_logging(out_dir: Path) -> None:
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
