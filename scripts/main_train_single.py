"""Train a single-peptide property prediction model (any registered backbone).

Mirrors scripts/main_train_pair.py: composes data loaders, backbones, objectives,
and shared training engine.
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys
import torch
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.config_validation import validate_config
from src.loaders import (
    build_single_dataloader,
    build_single_loader,
    load_pair_graph_pids,
)
from src.loss import build_objective
from src.single_model import SingleModel
from src.training.early_stopping import EarlyStopping
from src.training.epoch_loop import run_training
from src.training.logging_setup import setup_run_logging
from src.training.lr_schedule import build_lr_schedule
from src.training.metrics_csv import MetricsCsvLogger
from src.training.run_dir import create_run_dir
from src.utils import print_parameters_count, seed_everything


def main(config_path: pathlib.Path) -> None:
    # -------------------------------------------------------------------------
    # 1. Hardware & Configuration Initialization
    # -------------------------------------------------------------------------
    # Enable Tensor Core acceleration for float32 matrix multiplications on modern NVIDIA GPUs
    torch.set_float32_matmul_precision("high")

    # Load and validate the YAML configuration file against schema rules
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    validate_config(cfg)

    # -------------------------------------------------------------------------
    # 2. Objective & Loss Setup
    # -------------------------------------------------------------------------
    # Instantiate the single-mode objective (e.g. SingleCensoredMseObjective)
    # and verify that the data sources conform to its requirements
    objective = build_objective(cfg, mode="single")
    objective.assert_sources_valid(cfg["data"])

    # -------------------------------------------------------------------------
    # 3. Logging, Run Directory, and Random Seeding
    # -------------------------------------------------------------------------
    # Create the versioned run directory (e.g. experiments/<run_name>/split0/run_0)
    run_dir = create_run_dir(cfg, _REPO_ROOT)
    setup_run_logging(run_dir, cfg)
    # Ensure exact reproducibility across Python, NumPy, and PyTorch
    seed_everything(cfg["training"]["seed"])

    # -------------------------------------------------------------------------
    # 4. Data Loading & Sampler Construction
    # -------------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Only include peptides present in the pair graph universe to ensure
    # fair evaluation and representation consistency with Pair models
    allowed_pids = load_pair_graph_pids(cfg["data"]["sources"], _REPO_ROOT)
    loader = build_single_loader(cfg, allowed_pids, _REPO_ROOT)

    # censored_mse is only meaningful if some peptide actually reaches a bound.
    # Config alone cannot tell, so the check waits until the peptide pool exists.
    objective.assert_targets_censored(loader.y_tensor(loader.train_pids))

    # Optional: Balance upper-censored peptides if training on skewed censored bounds
    if cfg["training"].get("balance_censored_sides", False):
        _balance_censored_sides(loader, cfg)

    # One epoch = one shuffled pass over the train peptides. The shuffle seed
    # is picked up from seed_everything above, so training.seed is the only
    # place a seed is set.
    train_loader = build_single_dataloader(
        loader=loader,
        pids=loader.train_pids,
        batch_size=cfg["training"]["batch_size"],
    )

    # -------------------------------------------------------------------------
    # 5. Model Architecture & Optimizer
    # -------------------------------------------------------------------------
    # SingleModel wraps the backbone (chemprop2d, attentivefp, gin_vn, graphgps, pna) and a ScalarHead (predicts y)
    model = SingleModel(backbone_cfg=cfg["backbone"], head_cfg=cfg["head"]).to(device)
    print_parameters_count(model)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["training"]["max_lr"], weight_decay=0.0,
    )
    # Warmup + Cosine decay learning rate scheduler
    scheduler = build_lr_schedule(optimizer, cfg["training"])

    # -------------------------------------------------------------------------
    # 6. Training Diagnostics & Early Stopping
    # -------------------------------------------------------------------------
    csv_log = MetricsCsvLogger(run_dir / "training_log.csv")
    stopper = EarlyStopping(
        patience=cfg["training"]["patience"],
        ckpt_path=run_dir / "best_epoch_ckpt.pth",
        metric_key=objective.val_metric_key,
        lr_cosine_epochs=cfg["training"]["lr_cosine_epochs"],
    )

    # -------------------------------------------------------------------------
    # 7. Training Execution Loop
    # -------------------------------------------------------------------------
    # Run the unified training loop (evaluating validation/test sets each epoch)
    best = run_training(
        model=model,
        train_loader=train_loader,
        loader=loader,
        objective=objective,
        optimizer=optimizer,
        scheduler=scheduler,
        csv_log=csv_log,
        stopper=stopper,
        device=device,
        max_epochs=cfg["training"]["max_epochs"],
        eval_batch_size=cfg["training"].get("eval_batch_size", 256),
    )
    logging.info("Done. Best %s: %.4f (epoch %d)", objective.val_metric_key, best, stopper.best_epoch)


def _balance_censored_sides(loader, cfg: dict) -> None:
    """Duplicate upper-censored (y >= censor_hi) train peptides to balance lower-censored counts."""
    lo = float(cfg["loss"].get("censor_lo", -1.0))
    hi = float(cfg["loss"].get("censor_hi", 1.0))
    pids = list(loader.train_pids)
    ys = loader.y_tensor(pids).tolist()
    lo_pids = [p for p, y in zip(pids, ys) if y <= lo]
    hi_pids = [p for p, y in zip(pids, ys) if y >= hi]
    n_lo, n_hi = len(lo_pids), len(hi_pids)

    if n_hi == 0:
        raise ValueError("balance_censored_sides: no upper-censored train peptides to duplicate.")
    n_add = n_lo - n_hi
    if n_add <= 0:
        return
    dups = [hi_pids[i % n_hi] for i in range(n_add)]
    loader.train_pids = pids + dups
    logging.info("balance_censored_sides: oversampled %d upper-censored peptides.", n_add)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Single peptide model training")
    parser.add_argument("--config", type=pathlib.Path, required=True, help="Path to training config YAML")
    args = parser.parse_args()
    main(args.config)
