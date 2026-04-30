"""Run inference on the test set and save per-molecule predictions.

Edit CHECKPOINT and CONFIG below, then run:
    python scripts/predict_test_set.py
"""

import pathlib
import sys

import torch
import yaml

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT))

# ---- Edit these ----
CONFIG = REPO_ROOT / "experiments/painn/run_painn_ensemble_2env_split0/config.yaml"
CHECKPOINT = REPO_ROOT / "experiments/painn/run_painn_ensemble_2env_split0/best_epoch_ckpt.pth"
OUT_CSV = REPO_ROOT / "experiments/painn/run_painn_ensemble_2env_split0/test_predictions.csv"
# ---------------------


def main():
    import pandas as pd
    from src.mol_loader import MolLoader, get_conformer_selection_kwargs
    from src.networks.cycloformer_model import CycloFormerModule
    from src.trainer import load_state
    from src.callbacks import EarlyStoppingCallback, AllMetricsCallback

    with open(CONFIG) as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    paths_cfg = config["paths"]
    data_cfg = config["data"]
    cache_file = str(REPO_ROOT / paths_cfg["cache_file"])
    cfg_env = data_cfg["env"]
    env = cfg_env if isinstance(cfg_env, list) else [cfg_env]

    datamodule = MolLoader(
        csv_path=REPO_ROOT / paths_cfg["csv_path"],
        cache_file=cache_file,
        env=env,
        **get_conformer_selection_kwargs(data_cfg),
        rep_frame_only=data_cfg["rep_frame_only"],
        split=data_cfg["split"],
        batch_size=data_cfg["batch_size"],
        num_workers=data_cfg["num_workers"],
    )

    modelmodule = CycloFormerModule.from_config(config, datamodule.d_atom, device, 0)
    modelmodule.model.to(device)

    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    modelmodule.model.load_state_dict(ckpt["state_dict"])
    modelmodule.model.eval()

    test_loader = datamodule.test_dataloader()
    all_preds = []
    all_targets = []
    all_names = []

    with torch.inference_mode():
        for _, batch in enumerate(test_loader):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            out = modelmodule.forward(batch)
            all_preds.append(out["pred"].cpu())
            all_targets.append(batch["target"].cpu())
            if "CycPeptMPDB_ID" in batch:
                all_names.extend(batch["CycPeptMPDB_ID"])

    preds = torch.cat(all_preds).flatten().numpy()
    targets = torch.cat(all_targets).flatten().numpy()

    df = pd.DataFrame({
        "target": targets,
        "pred": preds,
        "error": abs(preds - targets),
    })
    if all_names:
        df.insert(0, "name", all_names)

    df = df.sort_values("error", ascending=False)
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(df)} predictions to {OUT_CSV}")
    print(f"\nTop 20 worst predictions:")
    print(df.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
