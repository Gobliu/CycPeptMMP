"""EnsemFormer training entrypoint.

Usage:
    python scripts/main_train.py --config config/default.yaml
    python scripts/main_train.py --config config/my_exp.yaml
    torchrun --nproc_per_node=2 scripts/main_train.py --config config/my_exp.yaml
"""

import argparse
import logging
import os
import pathlib
import sys
import warnings

import torch
import torch.distributed as dist
import yaml

# Anchor the repo root using __file__ — no relative ../ strings
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.config_validation import validate_training_config


def _select_device(local_rank: int, is_distributed: bool) -> torch.device:
    """Pick a training device, falling back to CPU if the shared GPU is full."""
    if not torch.cuda.is_available():
        return torch.device("cpu")

    cuda_device = torch.device(f"cuda:{local_rank}")
    try:
        torch.cuda.set_device(cuda_device)
        if not is_distributed:
            min_free_gb = float(os.environ.get("ENSEMFORMER_MIN_FREE_CUDA_GB", "1.0"))
            free_bytes, _ = torch.cuda.mem_get_info()
            if free_bytes < min_free_gb * (1024 ** 3):
                logging.warning(
                    "Only %.2f GiB free on %s; falling back to CPU.",
                    free_bytes / (1024 ** 3),
                    cuda_device,
                )
                return torch.device("cpu")
        return cuda_device
    except RuntimeError as exc:
        if is_distributed:
            raise
        logging.warning("CUDA init failed on %s (%s); falling back to CPU.", cuda_device, exc)
        return torch.device("cpu")


def main():
    warnings.simplefilter("ignore", FutureWarning)
    torch.set_float32_matmul_precision("high")

    parser = argparse.ArgumentParser(description="EnsemFormer")
    parser.add_argument("--config", type=str, required=True)
    cli_args = parser.parse_args()

    with open(cli_args.config, "r") as f:
        config = yaml.safe_load(f)
    validate_training_config(config)

    from src.utils import (
        init_distributed,
        get_local_rank,
        print_parameters_count,
        get_next_version,
        seed_everything,
    )
    from src.mol_loader import MolLoader, get_conformer_selection_kwargs
    from src.networks.cycloformer_model import CycloFormerModule
    from src.trainer import Trainer
    from src.callbacks import EarlyStoppingCallback, AllMetricsCallback
    from src.loggers import CSVLogger, TensorBoardLogger, LoggerCollection

    is_distributed = init_distributed()
    local_rank = get_local_rank()
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    seed_everything(config["data"]["seed"])

    log_level = logging.CRITICAL if local_rank != 0 else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    logging.info("CLI command: %s", " ".join(sys.argv))
    logging.info(
        "Resolved config:\n%s", yaml.dump(config, default_flow_style=False, sort_keys=False)
    )

    device = _select_device(local_rank, is_distributed)

    # ------------------------------------------------------------------
    # DataModule
    # ------------------------------------------------------------------
    paths_cfg = config["paths"]
    data_cfg = config["data"]

    cache_file = paths_cfg["cache_file"]
    if cache_file is None:
        raise ValueError(
            "paths.cache_file is required in config. "
            "Run `python scripts/preprocess_trajectories.py` first, then set "
            "paths.cache_file to the output .pt path."
        )
    cache_file = str(_REPO_ROOT / cache_file)

    cfg_env = data_cfg["env"]
    env = cfg_env if isinstance(cfg_env, list) else [cfg_env]

    _bin_counts = data_cfg.get("bin_counts_file")
    datamodule = MolLoader(
        csv_path=_REPO_ROOT / paths_cfg["csv_path"],
        cache_file=cache_file,
        env=env,
        **get_conformer_selection_kwargs(data_cfg),
        rep_frame_only=data_cfg["rep_frame_only"],
        split=data_cfg["split"],
        batch_size=data_cfg["batch_size"],
        num_workers=data_cfg["num_workers"],
        balanced_sampling=data_cfg.get("balanced_sampling", "none") or "none",
        bin_counts_file=_REPO_ROOT / _bin_counts if _bin_counts else None,
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    modelmodule = CycloFormerModule.from_config(config, datamodule.d_atom, device, local_rank)

    modelmodule.model.to(device)

    if local_rank == 0:
        print_parameters_count(modelmodule.model)

    if is_distributed:
        from torch.nn.parallel import DistributedDataParallel
        modelmodule.model = DistributedDataParallel(  # type: ignore[assignment]
            modelmodule.model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
        )

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    training_cfg = config["training"]
    gnn_cfg = config["gnn"]
    log_base = _REPO_ROOT / paths_cfg["log_dir"] / gnn_cfg["type"]
    version = training_cfg.get("version") or get_next_version(log_base)
    log_dir = log_base / f"run_{version}"
    resuming = paths_cfg.get("load_checkpoint") is not None
    if not resuming and log_dir.exists() and any(log_dir.glob("*.pth")):
        raise FileExistsError(
            f"Run directory already contains checkpoints: {log_dir}\n"
            "Use a different 'training.version' or remove the old run first."
        )
    log_dir.mkdir(parents=True, exist_ok=True)

    saved_config_path = log_dir / "config.yaml"
    with open(saved_config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    logging.info("Config saved to %s", saved_config_path)

    logger = LoggerCollection([
        CSVLogger(log_dir / "logs" / "csv"),
        TensorBoardLogger(log_dir / "logs" / "tsb"),
    ])
    logger.log_hyperparams(config)

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    callbacks = {
        "early_stopping": EarlyStoppingCallback(
            patience=training_cfg["patience"],
            delta=training_cfg["delta"],
            direction="min",
        ),
        "all_metrics": AllMetricsCallback(logger, rescale_factor=1, prefix="valid"),
    }

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    trainer = Trainer(world_size, log_dir)
    trainer.fit(
        modelmodule,
        datamodule,
        max_epochs=training_cfg["epochs"],
        callbacks=callbacks,
        logger=logger,
        config=config,
    )

    # ------------------------------------------------------------------
    # Test
    # ------------------------------------------------------------------
    test_callbacks = {
        "early_stopping": EarlyStoppingCallback(patience=9999, delta=0.0, direction="max"),
        "all_metrics": AllMetricsCallback(logger, rescale_factor=1, prefix="test"),
    }
    metrics = trainer.test(modelmodule, datamodule, test_callbacks, config)
    logging.info(f"Test results: {metrics}")


if __name__ == "__main__":
    main()
