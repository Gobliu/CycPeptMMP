"""Train a single-peptide regression model (any registered backbone).

Unified entry point for all Single backbones — chemprop2d, attentivefp,
gin_vn, graphgps, painn3d. ``src.loader_factory.build_single_loader`` picks
the loader matching ``backbone.kind``, and that loader also handles its own
collation, device movement and frame-mode switching, so nothing in this file
branches per backbone. The model is ``src.single_model.SingleModel``, which
dispatches its backbone via ``src.networks.backbones.build_backbone``.

Mirrors the structure of ``scripts/main_train_pair.py``: one Python file,
one training loop. Adding a new Single backbone is the backbone class in
``src.networks.backbones`` plus a modality entry in ``src.loader_factory``.

Output (under ``paths.experiments_dir/run_<v>``):

    config.yaml                  copy of the resolved YAML config
    training_log.csv             per-epoch loss + val MAE + lr
    best_ckpt.pth                best by val MAE
    per_peptide_predictions.csv  every peptide: CycPeptMPDB_ID, SMILES,
                                 true, pred, role — input to the
                                 unified ``main_eval_single.py``

Run:
    conda activate mmp-unified
    python scripts/main_train_single.py --config config/single_<exp>.yaml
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

from src.config_validation import validate_config                        # noqa: E402
from src.loader_factory import build_single_loader                        # noqa: E402
from src.pair_edge_sampler import load_pair_graph_pids                    # noqa: E402
from src.single_model import SingleModel                                  # noqa: E402
from src.censored_loss import censored_mae, censored_mse                  # noqa: E402
from src.utils import seed_everything, get_next_version                   # noqa: E402


# ===========================================================================
# Top-level
# ===========================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument("--config", type=pathlib.Path, required=True,
                        help="YAML config; see config/single_kelly_attentivefp.yaml for the schema.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    validate_config(cfg)
    kind = cfg["backbone"]["kind"]

    run_dir = _make_run_dir(cfg["paths"]["experiments_dir"])
    _setup_logging(run_dir)
    logging.info("CLI: %s", " ".join(sys.argv))
    logging.info("Resolved config:\n%s", yaml.safe_dump(cfg, sort_keys=False))
    shutil.copy2(args.config, run_dir / "config.yaml")

    seed_everything(cfg["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    allowed_pids = load_pair_graph_pids(cfg["data"]["sources"], _REPO_ROOT)
    loader = build_single_loader(cfg, allowed_pids, _REPO_ROOT)
    _log_censor_stats(loader, cfg)
    if cfg["training"].get("balance_censored_sides", False):
        _balance_censored_sides(loader, cfg)
    model = SingleModel(cfg["backbone"], cfg["head"]).to(device)
    logging.info("model: %s | params=%d", kind, sum(p.numel() for p in model.parameters()))

    best_val_mae = _run_training(cfg, model, loader, run_dir, device)
    logging.info("training done | best_val_mae=%.4f", best_val_mae)
    logging.info(
        "Run scripts/main_infer_single.py against this run dir to write "
        "per_peptide_predictions.csv."
    )


# ===========================================================================
# Training loop  (warmup-cosine LR + val-MAE early stopping)
# ===========================================================================
def _run_training(cfg, model, loader, run_dir, device) -> float:
    epochs    = cfg["training"]["max_epochs"]
    patience  = cfg["training"]["patience"]
    batch_size = cfg["training"]["batch_size"]
    seed_base = cfg["training"]["seed"]
    train_loss_fn, val_metric_fn = _build_loss_fns(cfg)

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
            model, loader, optimizer, device, batch_size, seed_base + epoch,
            train_loss_fn,
        )
        val_mae = _eval_metric(model, loader, device, batch_size, val_metric_fn)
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


def _train_one_epoch(model, loader, optimizer, device, batch_size, seed,
                     train_loss_fn) -> float:
    model.train()
    loader.set_train_mode()
    total_loss, total_n = 0.0, 0
    for batch_in, y in loader.iter_peptide_batches(
        loader.train_pids, batch_size, shuffle=True, seed=seed,
    ):
        batch_in = loader.to_device(batch_in, device)
        y = y.to(device)
        optimizer.zero_grad()
        pred = model(batch_in)
        loss = train_loss_fn(pred, y)
        loss.backward()
        optimizer.step()
        n = y.size(0)
        total_loss += loss.item() * n
        total_n += n
    return total_loss / max(total_n, 1)


@torch.no_grad()
def _eval_metric(model, loader, device, batch_size, val_metric_fn) -> float:
    """Mean val metric (plain MAE for mse; censored MAE for censored_mse).

    Early stopping tracks this, so it matches the training objective —
    the censored metric does not penalize predicting past a clip bound.
    """
    model.eval()
    loader.set_eval_mode()
    metric_sum, n = 0.0, 0
    for batch_in, y in loader.iter_peptide_batches(
        loader.val_pids, batch_size, shuffle=False, seed=0,
    ):
        batch_in = loader.to_device(batch_in, device)
        y = y.to(device)
        pred = model(batch_in)
        bs = y.size(0)
        metric_sum += val_metric_fn(pred, y).item() * bs
        n += bs
    return metric_sum / max(n, 1)


# ===========================================================================
# Helpers
# ===========================================================================
def _build_loss_fns(cfg: dict):
    """Return (train_loss_fn, val_metric_fn), each ``(pred, y) -> scalar``.

    ``loss.kind``:
      mse          — train MSE, early-stop plain MAE (prior default).
      censored_mse — train censored MSE, early-stop censored MAE, treating the
                     PAMPA_norm clip bounds as one-sided constraints
                     (see src/censored_loss.py).
    """
    if "loss" not in cfg:
        raise KeyError(
            "config missing required 'loss' section (loss.kind: mse | censored_mse)"
        )
    loss_cfg = cfg["loss"]
    kind = loss_cfg["kind"]
    if kind == "mse":
        return (
            lambda pred, y: nn.functional.mse_loss(pred, y),
            lambda pred, y: (pred - y).abs().mean(),
        )
    if kind == "censored_mse":
        lo = float(loss_cfg["censor_lo"])
        hi = float(loss_cfg["censor_hi"])
        return (
            lambda pred, y: censored_mse(pred, y, lo, hi),
            lambda pred, y: censored_mae(pred, y, lo, hi),
        )
    raise ValueError(f"loss.kind must be 'mse' or 'censored_mse'; got {kind!r}")


def _balance_censored_sides(loader, cfg: dict) -> None:
    """Duplicate upper-censored (y >= censor_hi) TRAIN peptides until their
    count matches the lower-censored (y <= censor_lo) count, balancing the two
    one-sided censored tails. Only extends ``loader.train_pids`` (val/test
    untouched); the appended pids are the same molecules sampled again per
    epoch (oversampling). Duplicates cycle through the upper-censored pids."""
    lo = float(cfg["loss"]["censor_lo"])
    hi = float(cfg["loss"]["censor_hi"])
    pids = list(loader.train_pids)
    ys = loader.y_tensor(pids).tolist()
    lo_pids = [p for p, y in zip(pids, ys) if y <= lo]
    hi_pids = [p for p, y in zip(pids, ys) if y >= hi]
    n_lo, n_hi = len(lo_pids), len(hi_pids)
    if n_hi == 0:
        raise ValueError(
            "balance_censored_sides: no upper-censored (y >= censor_hi) train "
            "peptides to duplicate — check the clip pool and loss.censor_hi."
        )
    n_add = n_lo - n_hi
    if n_add <= 0:
        logging.info(
            "balance_censored_sides: upper (%d) already >= lower (%d); no duplication",
            n_hi, n_lo,
        )
        return
    dups = [hi_pids[i % n_hi] for i in range(n_add)]
    loader.train_pids = pids + dups
    logging.info(
        "balance_censored_sides: upper-censored %d -> %d (each ~%.1fx) to match "
        "lower %d; train pool %d -> %d",
        n_hi, n_hi + n_add, (n_hi + n_add) / n_hi, n_lo, len(pids), len(loader.train_pids),
    )


def _log_censor_stats(loader, cfg: dict) -> None:
    """Log the loss kind and, for censored_mse, how many train/val peptides
    sit on a clip bound — i.e. how many points the censored loss actually
    affects. Zero on the noclip pool, where censored_mse == mse."""
    loss_cfg = cfg["loss"]
    if loss_cfg["kind"] != "censored_mse":
        logging.info("loss: %s", loss_cfg["kind"])
        return
    lo, hi = float(loss_cfg["censor_lo"]), float(loss_cfg["censor_hi"])
    for role, pids in (("train", loader.train_pids), ("val", loader.val_pids)):
        y = loader.y_tensor(pids)
        n_lo = int((y <= lo).sum())
        n_hi = int((y >= hi).sum())
        logging.info(
            "loss: censored_mse (lo=%.2f hi=%.2f) | %s pool: %d at lower bound, "
            "%d at upper bound, of %d",
            lo, hi, role, n_lo, n_hi, len(pids),
        )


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
