"""Optuna hyperparameter sweep for EnsemFormer ensemble mode.

Loads a pretrained backbone checkpoint, freezes it, and sweeps only the
conformer transformer and MLP head hyperparameters. Backbone-agnostic: works
with any gnn_type (egnn, cpmp, se3t) as long as the checkpoint matches the
config.

Usage:
    python scripts/optuna_sweep_ensemble.py \
        --checkpoint experiments/egnn/run_109/best_epoch_ckpt.pth \
        --config config/best_egnn_bondtype.yaml \
        --n_trials 50

    python scripts/optuna_sweep_ensemble.py \
        --checkpoint experiments/egnn/run_109/best_epoch_ckpt.pth \
        --config config/best_egnn_bondtype.yaml \
        --db experiments/optuna_ensemble_egnn.db \
        --study_name egnn_ensemble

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
    parser = argparse.ArgumentParser(
        description="Optuna sweep for EnsemFormer ensemble (frozen backbone)"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to pretrained backbone checkpoint (relative to repo root).",
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to the base YAML config (must match checkpoint architecture).",
    )
    parser.add_argument(
        "--n_trials", type=int, default=50,
        help="Number of Optuna trials to run (default: 50).",
    )
    parser.add_argument(
        "--db", type=str, default=None,
        help="Path to SQLite DB. Defaults to experiments/optuna_ensemble_<gnn_type>.db",
    )
    parser.add_argument(
        "--study_name", type=str, default=None,
        help="Optuna study name. Defaults to <gnn_type>_ensemble.",
    )
    return parser.parse_args()


def load_base_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def objective(trial, base_config: dict, ckpt_path: pathlib.Path) -> float:
    """Train one trial with frozen backbone and return best validation MAE."""
    import optuna

    config = copy.deepcopy(base_config)

    # ---- Suggest transformer + head hyperparameters ----
    tf_d_model = trial.suggest_categorical("conformer_transformer.d_model", [64, 128, 256])
    tf_n_heads = trial.suggest_categorical("conformer_transformer.n_heads", [2, 4, 8])
    tf_n_layers = trial.suggest_int("conformer_transformer.n_layers", 1, 4)
    tf_dropout = trial.suggest_float("conformer_transformer.dropout", 0.0, 0.3)
    tf_pooling = trial.suggest_categorical("conformer_transformer.pooling", ["cls", "mean"])

    head_d_hidden = trial.suggest_categorical("head.d_hidden", [64, 128, 256])
    head_dropout = trial.suggest_float("head.dropout", 0.05, 0.4)

    lr = trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True)
    wd = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)
    batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])

    # ---- Apply overrides ----
    config["conformer_transformer"]["d_model"] = tf_d_model
    config["conformer_transformer"]["n_heads"] = tf_n_heads
    config["conformer_transformer"]["n_layers"] = tf_n_layers
    config["conformer_transformer"]["dropout"] = tf_dropout
    config["conformer_transformer"]["pooling"] = tf_pooling

    config["head"]["d_hidden"] = head_d_hidden
    config["head"]["dropout"] = head_dropout

    config["training"]["learning_rate"] = lr
    config["training"]["weight_decay"] = wd
    config["training"]["silent"] = True
    config["training"]["loss"] = "l1"
    config["data"]["batch_size"] = batch_size

    # Force ensemble mode
    config["gnn"]["mode"] = "ensemble"

    # Use cosine scheduler, no gradient clip
    config["training"]["scheduler"] = {"type": "cosine"}
    config["training"]["gradient_clip"] = None

    # ---- Imports (deferred to avoid top-level CUDA init) ----
    from src.mol_loader import MolLoader
    from src.networks.cycloformer_model import CycloFormerModule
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

    # Load pretrained backbone weights (partial load)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    pretrained_state = ckpt["state_dict"]
    model_state = modelmodule.model.state_dict()

    # Load only backbone weights (keys starting with "backbone.")
    loaded_keys = []
    for key in pretrained_state:
        if key.startswith("backbone.") and key in model_state:
            if pretrained_state[key].shape == model_state[key].shape:
                model_state[key] = pretrained_state[key]
                loaded_keys.append(key)

    if not loaded_keys:
        raise RuntimeError(
            f"No backbone weights loaded from {ckpt_path}. "
            "Check that the config matches the checkpoint architecture."
        )

    modelmodule.model.load_state_dict(model_state)

    # Freeze backbone
    for name, param in modelmodule.model.named_parameters():
        if name.startswith("backbone."):
            param.requires_grad = False

    modelmodule.model.to(device)

    # ---- Logging ----
    gnn_type = config["gnn"]["type"]
    log_base = _REPO_ROOT / paths_cfg["log_dir"] / "optuna" / f"{gnn_type}_ensemble"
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
        modelmodule.train_one_epoch(
            train_dataloader,
            epoch_idx,
            grad_scaler,
            callbacks,
            config,
        )

        if modelmodule.lr_scheduler is not None:
            modelmodule.lr_scheduler.step()

        eval_interval = tc.get("eval_interval", 1)
        if (eval_interval > 0 and (epoch_idx + 1) % eval_interval == 0) or (epoch_idx + 1 == max_epochs):
            val_dataloader = datamodule.val_dataloader()
            modelmodule.evaluate_one_epoch(val_dataloader, callbacks, config)
            callbacks["all_metrics"].on_validation_end(epoch_idx)
            callbacks["early_stopping"].on_validation_end(epoch_idx, callbacks["all_metrics"].last_mae)

            mae = callbacks["all_metrics"].last_mae
            if mae < best_mae:
                best_mae = mae

            trial.report(mae, epoch_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if callbacks["early_stopping"].early_stop:
            break

    for cb in callbacks.values():
        cb.on_fit_end()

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

    ckpt_path = _REPO_ROOT / args.checkpoint
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    gnn_type = base_config["gnn"]["type"]

    db_path = pathlib.Path(
        args.db or str(_REPO_ROOT / "experiments" / f"optuna_ensemble_{gnn_type}.db")
    )
    db_path.parent.mkdir(parents=True, exist_ok=True)

    study_name = args.study_name or f"{gnn_type}_ensemble"

    study = optuna.create_study(
        study_name=study_name,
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
        lambda trial: objective(trial, base_config, ckpt_path),
        n_trials=args.n_trials,
        callbacks=[trial_callback],
    )

    # ---- Summary ----
    print("\n" + "=" * 70)
    print("SWEEP COMPLETE")
    print("=" * 70)
    print(f"Study name      : {study_name}")
    print(f"Database        : {db_path}")
    print(f"Backbone        : {gnn_type} (frozen from {ckpt_path.name})")
    print(f"Total trials    : {len(study.trials)}")
    print(f"Best trial      : #{study.best_trial.number}")
    print(f"Best val MAE    : {study.best_value:.4f}")
    print(f"Best params     :")
    for k, v in study.best_params.items():
        print(f"  {k:40s} = {v}")
    print("=" * 70)


if __name__ == "__main__":
    main()
