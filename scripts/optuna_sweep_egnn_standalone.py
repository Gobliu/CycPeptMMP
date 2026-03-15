"""Optuna hyperparameter sweep for EnsemFormer (EGNN standalone).

Usage:
    python scripts/optuna_sweep.py
    python scripts/optuna_sweep.py --n_trials 100 --db experiments/optuna_egnn.db
    python scripts/optuna_sweep.py --study_name my_study --config config/custom.yaml

The study is SQLite-backed so it survives crashes and can be resumed.
"""

import argparse
import copy
import logging
import pathlib
import sys
import warnings

import torch
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optuna sweep for EnsemFormer")
    parser.add_argument(
        "--n_trials",
        type=int,
        default=50,
        help="Number of Optuna trials to run (default: 50).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(_REPO_ROOT / "config" / "default.yaml"),
        help="Path to the base YAML config file.",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=str(_REPO_ROOT / "experiments" / "optuna_egnn.db"),
        help="Path to the SQLite database file for Optuna.",
    )
    parser.add_argument(
        "--study_name",
        type=str,
        default="egnn_standalone",
        help="Optuna study name.",
    )
    parser.add_argument(
        "--use_bond_type",
        action="store_true",
        help="Enable bond type edge features.",
    )
    return parser.parse_args()


def load_base_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def objective(trial, base_config: dict) -> float:
    """Train one trial and return best validation RMSE."""
    import optuna

    # Deep-copy so each trial starts from scratch
    config = copy.deepcopy(base_config)

    # ---- Suggest hyperparameters ----
    lr = trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True)
    wd = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)
    if base_config.get("_use_bond_type", False):
        batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])
    else:
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    head_d_hidden = trial.suggest_categorical("head.d_hidden", [64, 128])
    head_dropout = trial.suggest_float("head.dropout", 0.05, 0.4)
    egnn_hidden_nf = trial.suggest_categorical("gnn.egnn.hidden_nf", [64, 128, 256])
    egnn_n_layers = trial.suggest_int("gnn.egnn.n_layers", 2, 6)
    egnn_attention = trial.suggest_categorical("gnn.egnn.attention", [True, False])

    # ---- Apply overrides ----
    config["training"]["learning_rate"] = lr
    config["training"]["weight_decay"] = wd
    config["training"]["loss"] = "l1"
    config["training"]["silent"] = True
    config["data"]["batch_size"] = batch_size
    config["data"]["rep_frame_only"] = True
    config["data"]["env"] = ["hexane"]
    config["gnn"]["type"] = "egnn"
    config["gnn"]["mode"] = "standalone"
    config["gnn"]["egnn"]["hidden_nf"] = egnn_hidden_nf
    config["gnn"]["egnn"]["n_layers"] = egnn_n_layers
    config["gnn"]["egnn"]["attention"] = egnn_attention
    config["head"]["d_hidden"] = head_d_hidden
    config["head"]["dropout"] = head_dropout
    config["paths"]["cache_file"] = "data/thumbnail_traj_hexane+water_noH.pt"

    # Conformer transformer d_model must match d_gnn for standalone EGNN
    config["conformer_transformer"]["d_model"] = egnn_hidden_nf

    # Use cosine scheduler (winner from scheduler comparison; avoid
    # ReduceLROnPlateau which needs metric passed to .step())
    config["training"]["scheduler"]["type"] = "cosine"
    config["training"]["gradient_clip"] = None  # no clip (v1 winner)

    # Bond type edge features (controlled by --use_bond_type CLI flag)
    config["gnn"]["use_bond_type"] = base_config.get("_use_bond_type", False)

    # ---- Imports (deferred to avoid top-level CUDA init) ----
    from src.mol_loader import MolLoader
    from src.networks.cycloformer_model import CycloFormerModule
    from src.trainer import Trainer
    from src.callbacks import EarlyStoppingCallback, AllMetricsCallback
    from src.loggers import CSVLogger, LoggerCollection
    from src.utils import seed_everything, get_next_version

    seed_everything(config["data"]["seed"])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    # ---- DataModule ----
    paths_cfg = config["paths"]
    data_cfg = config["data"]

    cache_file = str(_REPO_ROOT / paths_cfg["cache_file"])
    cfg_env = data_cfg["env"]
    env = cfg_env if isinstance(cfg_env, list) else [cfg_env]

    datamodule = MolLoader(
        csv_path=_REPO_ROOT / paths_cfg["csv_path"],
        cache_file=cache_file,
        env=env,
        n_conformers=data_cfg["n_conformers"],
        rep_frame_only=data_cfg["rep_frame_only"],
        split=data_cfg["split"],
        batch_size=data_cfg["batch_size"],
        num_workers=data_cfg["num_workers"],
    )

    # ---- Model ----
    modelmodule = CycloFormerModule.from_config(config, datamodule.d_atom, device, 0)
    modelmodule.model.to(device)

    # ---- Logging ----
    gnn_cfg = config["gnn"]
    log_base = _REPO_ROOT / paths_cfg["log_dir"] / "optuna" / gnn_cfg["type"]
    version = get_next_version(log_base)
    log_dir = log_base / f"trial_{trial.number}_v{version}"
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = LoggerCollection([
        CSVLogger(log_dir / "logs" / "csv"),
    ])
    logger.log_hyperparams(config)

    # ---- Callbacks ----
    callbacks = {
        "early_stopping": EarlyStoppingCallback(
            patience=config["training"]["patience"],
            delta=config["training"]["delta"],
            direction="min",
        ),
        "all_metrics": AllMetricsCallback(logger, rescale_factor=1, prefix="valid"),
    }

    # ---- Training loop with Optuna pruning ----
    tc = config["training"]
    max_epochs = tc["epochs"]

    modelmodule.configure_optimizers(config)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=tc["amp"])
    train_dataloader = datamodule.train_dataloader()

    best_mae = float("inf")

    for epoch_idx in range(max_epochs):
        # Train one epoch
        modelmodule.train_one_epoch(
            train_dataloader,
            epoch_idx,
            grad_scaler,
            callbacks,
            config,
        )

        if modelmodule.lr_scheduler is not None:
            modelmodule.lr_scheduler.step()

        # Validate
        eval_interval = tc.get("eval_interval", 1)
        if (eval_interval > 0 and (epoch_idx + 1) % eval_interval == 0) or (epoch_idx + 1 == max_epochs):
            val_dataloader = datamodule.val_dataloader()
            modelmodule.evaluate_one_epoch(val_dataloader, callbacks, config)
            callbacks["all_metrics"].on_validation_end(epoch_idx)
            callbacks["early_stopping"].on_validation_end(epoch_idx, callbacks["all_metrics"].last_mae)

            mae = callbacks["all_metrics"].last_mae
            if mae < best_mae:
                best_mae = mae

            # Report to Optuna for pruning
            trial.report(mae, epoch_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if callbacks["early_stopping"].early_stop:
            break

    for cb in callbacks.values():
        cb.on_fit_end()

    # Clean up GPU memory between trials
    del modelmodule, datamodule, grad_scaler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best_mae


def main():
    import optuna

    warnings.simplefilter("ignore", FutureWarning)
    warnings.simplefilter("ignore", UserWarning)
    torch.set_float32_matmul_precision("high")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    args = get_args()
    base_config = load_base_config(args.config)
    base_config["_use_bond_type"] = args.use_bond_type

    # Ensure parent directory of DB file exists
    db_path = pathlib.Path(args.db)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    study = optuna.create_study(
        study_name=args.study_name,
        storage=f"sqlite:///{db_path}",
        load_if_exists=True,
        direction="minimize",
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=10,
            n_warmup_steps=30,
        ),
    )

    def trial_callback(study, trial):
        if trial.value is None:
            logging.error(
                f"Trial {trial.number} ended in state {trial.state} with no value. "
                f"Params: {trial.params}"
            )
            return
        msg = (
            f"Trial {trial.number} finished: "
            f"val MAE = {trial.value:.4f}, "
            f"params = {trial.params}"
        )
        if trial.value == study.best_value:
            msg += "  ** new best **"
        logging.info(msg)

    study.optimize(
        lambda trial: objective(trial, base_config),
        n_trials=args.n_trials,
        callbacks=[trial_callback],
    )

    # ---- Summary ----
    print("\n" + "=" * 70)
    print("SWEEP COMPLETE")
    print("=" * 70)
    print(f"Study name      : {args.study_name}")
    print(f"Database        : {db_path}")
    print(f"Total trials    : {len(study.trials)}")
    print(f"Best trial      : #{study.best_trial.number}")
    print(f"Best val MAE    : {study.best_value:.4f}")
    print(f"Best params     :")
    for k, v in study.best_params.items():
        print(f"  {k:30s} = {v}")
    print("=" * 70)


if __name__ == "__main__":
    main()
