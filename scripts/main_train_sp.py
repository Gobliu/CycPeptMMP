"""Train a single-peptide regression model (any registered SP backbone).

Unified entry point for the four SP backbones — chemprop2d,
attentivefp, gin_vn, graphgps. Dispatches loader / featurization /
to-device from ``_SP_BACKEND`` based on ``backbone.kind``; the model
itself comes from ``src.sp_models._SP_MODEL_REGISTRY``.

Mirrors the structure of ``scripts/main_train_mmp.py``: one Python
file, one ``_SP_BACKEND`` dict, one training loop. Adding a new SP
backbone is two registry entries (here + ``src.sp_models``) plus a
loader if a new featurization is needed.

Output (under ``paths.experiments_dir/run_<v>``):

    config.yaml                  copy of the resolved YAML config
    training_log.csv             per-epoch loss + val MAE + lr
    best_ckpt.pth                best by val MAE
    per_peptide_predictions.csv  every peptide: CycPeptMPDB_ID, SMILES,
                                 true, pred, role — input to the
                                 unified ``main_eval_sp.py``

Run:
    conda activate mmp-unified
    python scripts/main_train_sp.py --config config/sp_<exp>.yaml
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import shutil
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.config_validation import validate_sp_config                     # noqa: E402
from src.sp_models import build_sp_model                                  # noqa: E402
from src.utils import seed_everything, get_next_version                   # noqa: E402


# ===========================================================================
# Per-backbone dispatch
# ===========================================================================
def _resolve_split_csv(cfg: dict) -> pathlib.Path:
    p = pathlib.Path(cfg["paths"]["split_csv"])
    if not p.is_absolute():
        p = _REPO_ROOT / p
    return p


def _build_loader_chemprop(cfg: dict):
    from src.chemprop_loader import ChempropLoader
    return ChempropLoader(
        split_csv=_resolve_split_csv(cfg),
        split_k=cfg["data"]["split_k"],
        target_col=cfg["training"]["target_col"],
    )


def _build_loader_pyg(cfg: dict):
    from src.pyg_loader import PyGLoader
    return PyGLoader(
        split_csv=_resolve_split_csv(cfg),
        split_k=cfg["data"]["split_k"],
        target_col=cfg["training"]["target_col"],
    )


def _build_loader_graphgps(cfg: dict):
    from src.pyg_loader import PyGLoader
    walk_length = int(cfg["backbone"]["graphgps"]["rwse_walk_length"])
    return PyGLoader(
        split_csv=_resolve_split_csv(cfg),
        split_k=cfg["data"]["split_k"],
        target_col=cfg["training"]["target_col"],
        rwse_walk_length=walk_length,
    )


def _build_loader_painn3d(cfg: dict):
    from src.three_d_loader import Loader3D
    cache_pt = pathlib.Path(cfg["paths"]["cache_pt"])
    if not cache_pt.is_absolute():
        cache_pt = _REPO_ROOT / cache_pt
    return Loader3D(
        split_csv=_resolve_split_csv(cfg),
        split_k=cfg["data"]["split_k"],
        cache_pt=cache_pt,
        frame_envs=cfg["data"]["frame_envs"],
        cutoff=cfg["data"]["cutoff"],
        frame_seed=cfg["training"]["seed"],
        target_col=cfg["training"]["target_col"],
    )


def _to_device(batch_input, device):
    """Chemprop BatchMolGraph and PyG Batch both support .to(device)."""
    return batch_input.to(device)


def _to_device_painn3d(batch: dict, device) -> dict:
    """painn3d batch is a dict; move each tensor explicitly."""
    return {
        "h":               batch["h"].to(device),
        "x":               batch["x"].to(device),
        "edges":           [e.to(device) for e in batch["edges"]],
        "atom_to_peptide": batch["atom_to_peptide"].to(device),
        "n_peptides":      batch["n_peptides"],
    }


def _set_mode_noop(loader) -> None:
    """No-op for backbones whose featurization is deterministic."""


def _set_train_mode_painn3d(loader) -> None:
    """Random-frame sampling during training (data augmentation)."""
    loader.set_train_mode()


def _set_eval_mode_painn3d(loader) -> None:
    """Deterministic rep-frame for val / write_predictions."""
    loader.set_eval_mode()


_SP_BACKEND = {
    "chemprop2d":  {
        "build_loader":   _build_loader_chemprop,
        "to_device":      _to_device,
        "set_train_mode": _set_mode_noop,
        "set_eval_mode":  _set_mode_noop,
    },
    "attentivefp": {
        "build_loader":   _build_loader_pyg,
        "to_device":      _to_device,
        "set_train_mode": _set_mode_noop,
        "set_eval_mode":  _set_mode_noop,
    },
    "gin_vn": {
        "build_loader":   _build_loader_pyg,
        "to_device":      _to_device,
        "set_train_mode": _set_mode_noop,
        "set_eval_mode":  _set_mode_noop,
    },
    "graphgps": {
        "build_loader":   _build_loader_graphgps,
        "to_device":      _to_device,
        "set_train_mode": _set_mode_noop,
        "set_eval_mode":  _set_mode_noop,
    },
    "painn3d": {
        "build_loader":   _build_loader_painn3d,
        "to_device":      _to_device_painn3d,
        "set_train_mode": _set_train_mode_painn3d,
        "set_eval_mode":  _set_eval_mode_painn3d,
    },
}


# ===========================================================================
# Top-level
# ===========================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument("--config", type=pathlib.Path, required=True,
                        help="YAML config; see config/sp_kelly_attentivefp.yaml for the schema.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    validate_sp_config(cfg)
    kind = cfg["backbone"]["kind"]
    hooks = _SP_BACKEND[kind]

    run_dir = _make_run_dir(cfg["paths"]["experiments_dir"])
    _setup_logging(run_dir)
    logging.info("CLI: %s", " ".join(sys.argv))
    logging.info("Resolved config:\n%s", yaml.safe_dump(cfg, sort_keys=False))
    shutil.copy2(args.config, run_dir / "config.yaml")

    seed_everything(cfg["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader = hooks["build_loader"](cfg)
    model = build_sp_model(kind, cfg["backbone"][kind]).to(device)
    logging.info("model: %s | params=%d", kind, sum(p.numel() for p in model.parameters()))

    best_val_mae = _run_training(cfg, model, loader, hooks, run_dir, device)
    logging.info("training done | best_val_mae=%.4f", best_val_mae)

    _write_per_peptide_predictions(model, loader, hooks, run_dir, device)
    logging.info("predictions written: %s", run_dir / "per_peptide_predictions.csv")


# ===========================================================================
# Training loop  (warmup-cosine LR + val-MAE early stopping)
# ===========================================================================
def _run_training(cfg, model, loader, hooks, run_dir, device) -> float:
    epochs    = cfg["training"]["max_epochs"]
    patience  = cfg["training"]["patience"]
    batch_size = cfg["training"]["batch_size"]
    seed_base = cfg["training"]["seed"]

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
        train_loss = _train_one_epoch(
            model, loader, hooks, optimizer, device, batch_size, seed_base + epoch,
        )
        val_mae = _eval_mae(model, loader, hooks, device, batch_size)
        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        with log_path.open("a") as fh:
            fh.write(f"{epoch},{train_loss:.6f},{val_mae:.6f},{cur_lr:.6e}\n")

        improved = val_mae < best_val_mae
        if improved:
            best_val_mae = val_mae
            best_epoch = epoch
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "val_mae": val_mae},
                run_dir / "best_ckpt.pth",
            )
            epochs_since_best = 0
        else:
            epochs_since_best += 1
        logging.info(
            "epoch %d  train/loss=%.5f  val/MAE=%.4f  lr=%.2e%s",
            epoch, train_loss, val_mae, cur_lr,
            "  [best]" if improved else "",
        )
        if epochs_since_best >= patience:
            logging.info("early stop: %d epochs without val improvement", patience)
            break

    ckpt = torch.load(run_dir / "best_ckpt.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    logging.info("loaded best ckpt | epoch=%d val_mae=%.4f", best_epoch, best_val_mae)
    return best_val_mae


def _train_one_epoch(model, loader, hooks, optimizer, device, batch_size, seed) -> float:
    model.train()
    hooks["set_train_mode"](loader)
    total_loss, total_n = 0.0, 0
    for batch_in, y in loader.iter_peptide_batches(
        loader.train_pids, batch_size, shuffle=True, seed=seed,
    ):
        batch_in = hooks["to_device"](batch_in, device)
        y = y.to(device)
        optimizer.zero_grad()
        pred = model(batch_in)
        loss = nn.functional.mse_loss(pred, y)
        loss.backward()
        optimizer.step()
        n = y.size(0)
        total_loss += loss.item() * n
        total_n += n
    return total_loss / max(total_n, 1)


@torch.no_grad()
def _eval_mae(model, loader, hooks, device, batch_size) -> float:
    model.eval()
    hooks["set_eval_mode"](loader)
    abs_err, n = 0.0, 0
    for batch_in, y in loader.iter_peptide_batches(
        loader.val_pids, batch_size, shuffle=False, seed=0,
    ):
        batch_in = hooks["to_device"](batch_in, device)
        y = y.to(device)
        pred = model(batch_in)
        abs_err += (pred - y).abs().sum().item()
        n += y.size(0)
    return abs_err / max(n, 1)


@torch.no_grad()
def _write_per_peptide_predictions(model, loader, hooks, run_dir, device) -> None:
    """Write predictions for *every* peptide (train + val + test) so the
    pair-eval downstream has predictions for both endpoints of every
    edge. Output schema: CycPeptMPDB_ID, SMILES, true, pred, role.
    """
    model.eval()
    hooks["set_eval_mode"](loader)
    preds: list[np.ndarray] = []
    for batch_in, _ in loader.iter_peptide_batches(
        loader.all_pids, batch_size=256, shuffle=False, seed=0,
    ):
        batch_in = hooks["to_device"](batch_in, device)
        preds.append(model(batch_in).cpu().numpy())
    preds_arr = np.concatenate(preds, axis=0)
    df = pd.DataFrame(loader.meta)
    df = df.rename(columns={"y": "true"})
    df["pred"] = preds_arr
    df.to_csv(run_dir / "per_peptide_predictions.csv", index=False)


# ===========================================================================
# Helpers
# ===========================================================================
def _make_warmup_cosine_lr(optimizer, warmup_epochs, total_epochs,
                           init_lr, max_lr, final_lr):
    """Linear warmup init_lr -> max_lr over ``warmup_epochs``, then cosine
    decay max_lr -> final_lr to ``total_epochs``. Matches the chemprop
    fair-sweep schedule used elsewhere in this project.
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


def _make_run_dir(rel_or_abs: str) -> pathlib.Path:
    p = pathlib.Path(rel_or_abs)
    if not p.is_absolute():
        p = _REPO_ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    version = get_next_version(p)
    run_dir = p / f"run_{version}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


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
