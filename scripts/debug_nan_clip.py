"""Test gradient clipping fix for EGNN Trial 4's NaN config.

Runs Trial 4's config WITH gradient_clip=1.0 and reports
loss/predictions/metrics over 20 epochs to see if training stabilizes.

Usage:
    conda run -n ensemformer python scripts/debug_nan_clip.py
"""

import pathlib
import sys
import warnings

import torch
import torch.nn as nn
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

warnings.simplefilter("ignore", FutureWarning)
warnings.simplefilter("ignore", UserWarning)

# ---- Load base config and apply Trial 4 overrides ----
with open(_REPO_ROOT / "config" / "default.yaml") as f:
    config = yaml.safe_load(f)

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--normalize", action="store_true")
args = parser.parse_args()

# Trial 13 best params
config["training"]["learning_rate"] = 0.001475303849008883
config["training"]["weight_decay"] = 0.006217946305980454
config["training"]["loss"] = "l1"
config["training"]["amp"] = False
config["training"]["gradient_clip"] = None
config["data"]["batch_size"] = 16
config["data"]["rep_frame_only"] = True
config["data"]["env"] = ["hexane"]
config["gnn"]["type"] = "egnn"
config["gnn"]["mode"] = "standalone"
config["gnn"]["egnn"]["hidden_nf"] = 128
config["gnn"]["egnn"]["n_layers"] = 3
config["gnn"]["egnn"]["attention"] = True
config["gnn"]["egnn"]["normalize"] = args.normalize
config["head"]["d_hidden"] = 128
config["head"]["dropout"] = 0.1921439360384039
config["paths"]["cache_file"] = "data/full_hexane+water_noH.pt"
config["conformer_transformer"]["d_model"] = 128

from src.mol_loader import MolLoader, get_conformer_selection_kwargs
from src.networks.cycloformer_model import CycloFormerModule
from src.callbacks import AllMetricsCallback
from src.loggers import LoggerCollection
from src.utils import seed_everything, to_device

seed_everything(config["data"]["seed"])
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

paths_cfg = config["paths"]
data_cfg = config["data"]
cache_file = str(_REPO_ROOT / paths_cfg["cache_file"])
env = data_cfg["env"] if isinstance(data_cfg["env"], list) else [data_cfg["env"]]

datamodule = MolLoader(
    csv_path=_REPO_ROOT / paths_cfg["csv_path"],
    cache_file=cache_file,
    env=env,
    **get_conformer_selection_kwargs(data_cfg),
    rep_frame_only=data_cfg["rep_frame_only"],
    split=data_cfg["split"],
    batch_size=data_cfg["batch_size"],
    num_workers=0,
)

modelmodule = CycloFormerModule.from_config(config, datamodule.d_atom, device, 0)
modelmodule.model.to(device)
modelmodule.configure_optimizers(config)

train_dl = datamodule.train_dataloader()
val_dl = datamodule.val_dataloader()

MAX_EPOCHS = 50

print("=" * 70)
norm_str = "normalize=True" if args.normalize else "normalize=False"
print(f"Trial 13 best params + {norm_str}")
print(f"Device: {device}")
print("=" * 70)

for epoch in range(MAX_EPOCHS):
    # ---- Train ----
    modelmodule.model.train()
    epoch_loss = 0.0
    n_nan_preds = 0
    pred_min_epoch = float("inf")
    pred_max_epoch = float("-inf")

    for step, batch in enumerate(train_dl):
        batch = to_device(batch, device)

        pred = modelmodule.forward(batch)["pred"]
        target = batch["target"]
        loss = modelmodule.loss_fn(pred.flatten(), target.flatten())

        has_nan = torch.isnan(pred).any().item() or torch.isinf(pred).any().item()
        if has_nan:
            n_nan_preds += 1

        if not has_nan:
            pred_min_epoch = min(pred_min_epoch, pred.min().item())
            pred_max_epoch = max(pred_max_epoch, pred.max().item())

        modelmodule.optimizer.zero_grad(set_to_none=True)
        loss.backward()

        modelmodule.optimizer.step()
        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(train_dl)

    # ---- Validate ----
    modelmodule.model.eval()
    val_preds = []
    val_targets = []
    with torch.inference_mode():
        for batch in val_dl:
            batch = to_device(batch, device)
            pred = modelmodule.forward(batch)["pred"]
            val_preds.append(pred.flatten())
            val_targets.append(batch["target"].flatten())

    val_preds = torch.cat(val_preds)
    val_targets = torch.cat(val_targets)

    val_mae = (val_preds - val_targets).abs().mean().item()
    val_has_nan = torch.isnan(val_preds).any().item()

    # Pearson r
    if not val_has_nan and val_preds.std() > 1e-6:
        vp = val_preds - val_preds.mean()
        vt = val_targets - val_targets.mean()
        pearson = (vp * vt).sum() / (vp.norm() * vt.norm() + 1e-8)
        pearson = pearson.item()
    else:
        pearson = float("nan")

    print(
        f"Epoch {epoch:2d} | train_loss={avg_loss:.4f} | "
        f"val_MAE={val_mae:.4f} | val_Pearson={pearson:.4f} | "
        f"pred_range=[{pred_min_epoch:.4f}, {pred_max_epoch:.4f}] | "
        f"nan_batches={n_nan_preds}"
    )

print("=" * 70)
print("Done.")
