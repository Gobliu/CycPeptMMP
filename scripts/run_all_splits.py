"""Run training across all splits and save combined predictions.

Usage:
    python scripts/run_all_splits.py --config config/wuxi_nobond.yaml
    python scripts/run_all_splits.py --config config/wuxi_bond.yaml --splits 0 1 2 wuxi

Creates one run folder per split:
    experiments/egnn/run_{hash}_split{i}/

And a combined predictions CSV:
    experiments/egnn/{hash}_all_splits.csv
"""

import argparse
import copy
import hashlib
import json
import logging
import pathlib
import subprocess
import sys
import tempfile

import pandas as pd
import torch
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))


def config_hash(config: dict) -> str:
    """Hash the config dict excluding run-specific fields."""
    cfg = copy.deepcopy(config)
    # Remove run-specific fields
    cfg.get("training", {}).pop("version", None)
    cfg.get("paths", {}).pop("log_dir", None)
    cfg.get("paths", {}).pop("load_checkpoint", None)
    cfg.get("data", {}).pop("split", None)
    # Deterministic JSON string
    raw = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:8]


def run_training(config: dict, split, hash_str: str) -> pathlib.Path:
    """Run main_train.py for a single split. Returns the run directory."""
    cfg = copy.deepcopy(config)
    cfg["data"]["split"] = split
    split_tag = f"split{split}"
    cfg["training"]["version"] = f"{hash_str}_{split_tag}"

    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, dir=_REPO_ROOT / "config"
    )
    yaml.dump(cfg, tmp, default_flow_style=False, sort_keys=False)
    tmp.close()

    logging.info(f"Training {split_tag} ...")
    result = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "main_train.py"),
         "--config", tmp.name],
        capture_output=False,
        timeout=28800,
    )
    pathlib.Path(tmp.name).unlink()

    if result.returncode != 0:
        logging.error(f"Training failed for {split_tag} (exit code {result.returncode})")

    gnn_type = cfg["gnn"]["type"]
    run_dir = _REPO_ROOT / cfg["paths"]["log_dir"] / gnn_type / f"run_{hash_str}_{split_tag}"
    return run_dir


def collect_predictions(config: dict, run_dir: pathlib.Path, split, split_tag: str) -> pd.DataFrame:
    """Load best checkpoint and run inference on train/val/test."""
    from src.mol_loader import MolLoader, get_conformer_selection_kwargs
    from src.networks.cycloformer_model import CycloFormerModule

    cfg = copy.deepcopy(config)
    cfg["data"]["split"] = split

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    dm = MolLoader(
        csv_path=_REPO_ROOT / cfg["paths"]["csv_path"],
        cache_file=str(_REPO_ROOT / cfg["paths"]["cache_file"]),
        env=cfg["data"]["env"],
        **get_conformer_selection_kwargs(cfg["data"]),
        rep_frame_only=cfg["data"]["rep_frame_only"],
        split=cfg["data"]["split"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=0,
    )

    module = CycloFormerModule.from_config(cfg, dm.d_atom, device, 0)
    ckpt_path = run_dir / "best_epoch_ckpt.pth"
    ckpt = torch.load(ckpt_path, map_location=device)
    module.model.load_state_dict(ckpt["state_dict"])
    module.model.to(device)
    module.model.eval()

    rows = []
    for subset_name, dataloader in [
        ("train", dm.train_dataloader()),
        ("val", dm.val_dataloader()),
        ("test", dm.test_dataloader()),
    ]:
        with torch.no_grad():
            for batch in dataloader:
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        batch[k] = v.to(device)
                pred = module.model(batch)["pred"].squeeze().cpu()
                target = batch["target"].squeeze().cpu()
                ids = batch["CycPeptMPDB_ID"]
                pred_orig = dm.inverse_transform_label(pred)
                target_orig = dm.inverse_transform_label(target)
                if pred_orig.dim() == 0:
                    pred_orig = pred_orig.unsqueeze(0)
                    target_orig = target_orig.unsqueeze(0)
                for i in range(len(ids)):
                    rows.append({
                        "CycPeptMPDB_ID": ids[i],
                        "split": split_tag,
                        "subset": subset_name,
                        "target": target_orig[i].item(),
                        "prediction": pred_orig[i].item(),
                    })

    # Clean up GPU
    del module, dm
    torch.cuda.empty_cache()

    return pd.DataFrame(rows)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Run training across all splits")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--splits", nargs="+", default=None,
                        help="Splits to run. Default: 0-9 + wuxi")
    parser.add_argument("--start", type=int, default=0,
                        help="Start from this split index (only used with default splits)")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if args.splits is not None:
        splits = [int(s) if s.isdigit() else s for s in args.splits]
    else:
        splits = list(range(args.start, 10)) + ["wuxi"]

    hash_str = config_hash(config)
    logging.info(f"Config hash: {hash_str}")
    logging.info(f"Splits: {splits}")

    all_predictions = []

    for split in splits:
        split_tag = f"split{split}"
        run_dir = run_training(config, split, hash_str)

        if not (run_dir / "best_epoch_ckpt.pth").exists():
            logging.error(f"No checkpoint found for {split_tag}, skipping predictions")
            continue

        logging.info(f"Collecting predictions for {split_tag} ...")
        df = collect_predictions(config, run_dir, split, split_tag)
        all_predictions.append(df)
        logging.info(f"  {split_tag}: {len(df)} predictions")

    combined = pd.concat(all_predictions, ignore_index=True)
    gnn_type = config["gnn"]["type"]
    out_dir = _REPO_ROOT / config["paths"]["log_dir"] / gnn_type
    out_path = out_dir / f"{hash_str}_all_splits.csv"
    combined.to_csv(out_path, index=False)
    logging.info(f"Saved {len(combined)} predictions to {out_path}")

    # Print summary
    print("\n" + "=" * 70)
    print(f"Config hash: {hash_str}")
    print(f"Output: {out_path}")
    print(f"Total predictions: {len(combined)}")
    print("=" * 70)
    summary = combined.groupby(["split", "subset"]).apply(
        lambda g: pd.Series({
            "n": len(g),
            "MAE": (g["prediction"] - g["target"]).abs().mean(),
            "Pearson": g["prediction"].corr(g["target"]),
        })
    )
    print(summary.to_string())
    print("=" * 70)


if __name__ == "__main__":
    main()
