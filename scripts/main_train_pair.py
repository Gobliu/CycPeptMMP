"""Train the pair graph siamese-F model (any registered backbone).

Predicts DeltaPAMPA between two peptides. The model scores a pair as

    pred = 0.5 * (head(f_A, f_B) - head(f_B, f_A))

which is antisymmetric by construction (see src/pair_model.py), so the model
has exactly ONE output and ``loss.kind`` selects only what is done with it:

  - ``censored_mse``     pred is Delta_y; MSE on the censored residual, which
                         is one-sided for edges with a clamped endpoint. On
                         noclip graphs nothing is censored and this is plain
                         MSE. Early-stops on R2_val/MAE.
  - ``significance_bce`` pred is a direction logit; sigmoid(pred) = P(A more
                         permeable than B). Soft-label BCE, one-sided for
                         clamp-vs-interior edges. Requires CLIP pair graphs +
                         data.clamp_min_absdiff. Early-stops on R2_val/BCE.

Everything mode-specific lives in ``src.pair_objective``; everything reusable
lives in ``src.training``. This file only composes them.

Eval regimes (per-component splits + the pair-graph edge list; see
docs/design/pair-architecture-and-sampling-design.md §6):

    R1   both train             -> training pool, sampled for SGD (not reported)
    R2   one train + one held-out  -> headline lead-opt metric
    R3   both held-out          -> hardest-stress metric
    dropped (val/test cross)    -> unused

Test held-out evaluation is NOT done here — run scripts/main_infer_pair.py
against the saved best checkpoint.

Run env depends on ``backbone.kind``:
    chemprop2d -> conda activate chemprop
    others     -> conda activate mmp-unified

Usage:
    python scripts/main_train_pair.py --config config/train.yaml
"""

import argparse
import logging
import pathlib
import sys

import torch
import yaml

# Anchor the repo root via __file__ — imports work from any cwd.
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.config_validation import validate_config
from src.loader_factory import build_pair_loader
from src.pair_edge_sampler import PairEdgeSampler
from src.pair_model import PairModel
from src.objectives import build_objective
from src.training.early_stopping import EarlyStopping
from src.training.epoch_loop import run_training
from src.training.logging_setup import setup_run_logging
from src.training.lr_schedule import build_lr_schedule
from src.training.metrics_csv import MetricsCsvLogger
from src.training.run_dir import create_run_dir
from src.utils import print_parameters_count, seed_everything


def main(config_path: pathlib.Path) -> None:
    torch.set_float32_matmul_precision("high")        # TF32 on RTX 5090

    cfg = load_config(config_path)
    objective = build_objective(cfg, mode="pair")
    objective.assert_sources_valid(cfg["data"])

    run_dir = create_run_dir(cfg, _REPO_ROOT)
    setup_run_logging(run_dir, cfg)
    seed_everything(cfg["training"]["seed"])
    logging.info("backbone=%s  loss=%s  val_metric=%s",
                 cfg["backbone"]["kind"], cfg["loss"]["kind"], objective.val_metric_key)

    device = torch.device("cuda")
    loader = build_pair_loader(cfg, _REPO_ROOT)
    logging.info(
        "Edge pools (split %d): %s",
        cfg["data"]["split_k"],
        {k: len(v) for k, v in loader.edge_pools.items()},
    )
    sampler = PairEdgeSampler(
        edges=loader.edge_pools["R1"],
        collate_fn=loader.collate,
        batch_size=cfg["training"]["batch_size"],
        seed=cfg["training"]["seed"],
    )

    model = PairModel(backbone_cfg=cfg["backbone"], head_cfg=cfg["head"]).to(device)
    print_parameters_count(model)

    # AdamW with weight_decay=0 is identical to Adam; kept on AdamW so a
    # non-zero decay stays a one-line change.
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["training"]["max_lr"], weight_decay=0.0,
    )
    scheduler = build_lr_schedule(optimizer, cfg["training"])
    csv_log = MetricsCsvLogger(run_dir / "training_log.csv")
    stopper = EarlyStopping(
        patience=cfg["training"]["patience"],
        ckpt_path=run_dir / "best_epoch_ckpt.pth",
        metric_key=objective.val_metric_key,
    )

    best = run_training(
        model, sampler, loader, objective, optimizer, scheduler,
        csv_log, stopper, device, cfg["training"]["max_epochs"],
    )
    logging.info("Done. Best %s: %.4f (epoch %d)",
                 objective.val_metric_key, best, stopper.best_epoch)


def load_config(config_path: pathlib.Path) -> dict:
    """Load and schema-validate the YAML.

    The loss/graph coupling is NOT checked here — that rule belongs to the
    objective, which owns everything ``loss.kind`` implies. ``main`` calls
    ``objective.assert_sources_valid`` immediately after building it.
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    validate_config(cfg)
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pair graph siamese-F training")
    parser.add_argument("--config", type=pathlib.Path, required=True)
    args = parser.parse_args()
    main(args.config)
