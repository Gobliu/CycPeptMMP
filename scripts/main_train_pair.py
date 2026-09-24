"""Train the pair graph siamese-F model (any registered backbone).

Predicts DeltaPAMPA between two peptides. The model scores a pair as

    pred = 0.5 * (head(f_A, f_B) - head(f_B, f_A))

which is antisymmetric by construction (see src/pair_model.py), so the model
has exactly ONE output and ``loss.kind`` selects only what is done with it:

  - ``censored_mse``     pred is Delta_y; MSE on the censored residual, which
                         is one-sided for edges with a clamped endpoint.
                         Early-stops on R2_val/MAE.

``censored_mse`` requires ``data.clamp_min_absdiff``, which keeps an edge with a clipped
endpoint only when its observed difference clears the noise threshold.
"""

import argparse
import logging
import pathlib
import sys
import torch
import yaml
from torch.utils.data import DataLoader

# Anchor the repo root via __file__ — imports work from any cwd.
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.config_validation import validate_config
from src.loaders import (
    build_all_pairs_dataloader,
    build_edge_uniform_dataloader,
    build_pair_dataloader,
    build_pair_loader,
)
from src.pair_model import PairModel
from src.loss import build_objective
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

    # Load and validate configuration
    cfg = load_config(config_path)

    # -------------------------------------------------------------------------
    # 2. Objective & Loss Setup
    # -------------------------------------------------------------------------
    # Instantiate the pair-mode objective (PairCensoredMseObjective)
    # and verify the edge-pool setting it depends on (data.clamp_min_absdiff)
    objective = build_objective(cfg, mode="pair")
    objective.assert_sources_valid(cfg["data"])

    # -------------------------------------------------------------------------
    # 3. Logging, Run Directory, and Random Seeding
    # -------------------------------------------------------------------------
    # Create the run directory under experiments/<run_name>/split<k>/run_<v>
    run_dir = create_run_dir(cfg, _REPO_ROOT)
    setup_run_logging(run_dir, cfg)
    seed_everything(cfg["training"]["seed"])
    logging.info("backbone=%s  loss=%s  val_metric=%s",
                 cfg["backbone"]["kind"], cfg["loss"]["kind"], objective.val_metric_key)

    # -------------------------------------------------------------------------
    # 4. Data Loading & Edge Sampler Construction
    # -------------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = build_pair_loader(cfg, _REPO_ROOT)
    logging.info(
        "Edge pools (split %d): %s",
        cfg["data"]["split_k"],
        {k: len(v) for k, v in loader.edge_pools.items()},
    )

    # Same-end clamped edges carry no direction. Prove their absence once per
    # pool here rather than re-checking inside every training batch.
    for _pool_name, _pool in loader.edge_pools.items():
        objective.assert_edges_valid(_pool, _pool_name)

    # One epoch is one shuffled pass over the anchor peptides, each paired with
    # one partner; data.pair_sampling decides where the partner comes from.
    # Sampling seeds come from seed_everything above, so training.seed is the
    # only place a seed is set.
    train_loader = build_train_loader(cfg, loader)

    # -------------------------------------------------------------------------
    # 5. Model Architecture & Optimizer
    # -------------------------------------------------------------------------
    # PairModel encapsulates:
    # 1. Molecular backbone (runs on unique peptides in the batch)
    # 2. Pair head (MLP evaluating the pair)
    # 3. Antisymmetric scoring: 0.5 * (head(A, B) - head(B, A))
    model = PairModel(backbone_cfg=cfg["backbone"], head_cfg=cfg["head"]).to(device)
    print_parameters_count(model)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["training"]["max_lr"], weight_decay=0.0,
    )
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
    logging.info("Done. Best %s: %.4f (epoch %d)",
                 objective.val_metric_key, best, stopper.best_epoch)


def build_train_loader(cfg: dict, loader) -> DataLoader:
    """Training iterator for ``data.pair_sampling`` (absent == ``graph_edges``).

    ``graph_edges``: the partner is one of the anchor's R1 pair-graph
    neighbours (both endpoints in train, within ``pair_dist_cutoff``).
    ``all_pairs``: the partner is any training peptide of the same source and
    ring closure, with no distance limit.
    ``edge_uniform``: the same R1 edge pool as ``graph_edges``, but each draw
    is uniform over edges rather than over anchors, so exposure follows degree.
    The epoch keeps the anchor-count number of batches, so only the draw
    distribution differs.

    Validation and test score the pair-graph pools under either sampler.
    """
    sampling = cfg["data"].get("pair_sampling") or "graph_edges"
    batch_size = cfg["training"]["batch_size"]
    if sampling == "graph_edges":
        return build_pair_dataloader(
            edges=loader.edge_pools["R1"],
            collate_fn=loader.collate,
            batch_size=batch_size,
        )
    if sampling == "all_pairs":
        peptides = loader.table.peptides
        train_peptides = peptides[
            peptides["CycPeptMPDB_ID"].astype(int).isin(set(loader.train_pids))
        ]
        return build_all_pairs_dataloader(
            peptides=train_peptides,
            collate_fn=loader.collate,
            batch_size=batch_size,
            clamp_min_absdiff=cfg["data"]["clamp_min_absdiff"],
        )
    if sampling == "edge_uniform":
        return build_edge_uniform_dataloader(
            edges=loader.edge_pools["R1"],
            collate_fn=loader.collate,
            batch_size=batch_size,
        )
    raise ValueError(f"unknown data.pair_sampling {sampling!r}")


def load_config(config_path: pathlib.Path) -> dict:
    """Load and schema-validate the YAML configuration."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    validate_config(cfg)
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pair graph siamese-F training")
    parser.add_argument("--config", type=pathlib.Path, required=True, help="Path to training config YAML")
    args = parser.parse_args()
    main(args.config)
