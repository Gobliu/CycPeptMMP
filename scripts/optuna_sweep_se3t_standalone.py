"""Optuna hyperparameter sweep for EnsemFormer (SE3T standalone).

Usage:
    python scripts/optuna_sweep_se3t_standalone.py
    python scripts/optuna_sweep_se3t_standalone.py --n_trials 30
    python scripts/optuna_sweep_se3t_standalone.py --study_name my_study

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


def objective(trial, base_config: dict) -> float:
    """Train one trial and return best validation MAE."""
    import optuna

    # Deep-copy so each trial starts from scratch
    config = copy.deepcopy(base_config)

    # ---- Suggest hyperparameters ----
    lr = trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True)
    num_layers = trial.suggest_categorical("gnn.se3t.num_layers", [2, 3, 4])
    num_channels = trial.suggest_categorical("gnn.se3t.num_channels", [16, 32])
    num_degrees = trial.suggest_categorical("gnn.se3t.num_degrees", [2, 3, 4])

    d_gnn = num_degrees * num_channels

    # ---- Apply overrides ----
    config["training"]["learning_rate"] = lr
    config["training"]["weight_decay"] = 0.01
    config["training"]["loss"] = "l1"
    config["training"]["epochs"] = 200
    config["training"]["patience"] = 50
    config["training"]["gradient_clip"] = 1.0
    config["training"]["scheduler"]["type"] = "cosine"
    config["data"]["batch_size"] = 32
    config["data"]["rep_frame_only"] = True
    config["data"]["env"] = ["hexane"]
    config["gnn"]["type"] = "se3t"
    config["gnn"]["mode"] = "standalone"
    config["gnn"]["use_bond_type"] = False
    config["gnn"]["se3t"]["num_layers"] = num_layers
    config["gnn"]["se3t"]["num_channels"] = num_channels
    config["gnn"]["se3t"]["num_degrees"] = num_degrees
    config["gnn"]["se3t"]["num_heads"] = 8
    config["head"]["d_hidden"] = 64
    config["head"]["dropout"] = 0.1
    config["paths"]["cache_file"] = "data/full_hexane+water_noH.pt"

    # Conformer transformer d_model must match d_gnn
    config["conformer_transformer"]["d_model"] = d_gnn

    # ---- Imports (deferred to avoid top-level CUDA init) ----
    from src.mol_loader import MolLoader, get_conformer_selection_kwargs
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
        **get_conformer_selection_kwargs(data_cfg),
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
    training_cfg = config["training"]
    max_epochs = training_cfg["epochs"]

    modelmodule.configure_optimizers(config)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=training_cfg["amp"])
    train_dataloader = datamodule.train_dataloader()

    best_mae = float("inf")

    try:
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

            eval_interval = training_cfg.get("eval_interval", 1)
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

    except torch.cuda.OutOfMemoryError:
        logging.error(f"Trial {trial.number} OOM — skipping. Params: {trial.params}")
        raise optuna.TrialPruned()

    finally:
        del modelmodule, datamodule, grad_scaler
        torch.cuda.empty_cache()
        import gc
        gc.collect()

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

    parser = argparse.ArgumentParser(description="Optuna sweep for EnsemFormer (SE3T standalone)")
    parser.add_argument("--n_trials", type=int, default=30)
    parser.add_argument("--config", type=str, default=str(_REPO_ROOT / "config" / "se3t_standalone.yaml"))
    parser.add_argument("--db", type=str, default=str(_REPO_ROOT / "experiments" / "optuna_se3t.db"))
    parser.add_argument("--study_name", type=str, default="se3t_standalone")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        base_config = yaml.safe_load(f)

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
