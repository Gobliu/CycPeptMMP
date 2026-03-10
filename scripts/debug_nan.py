"""Diagnose NaN in EGNN training with Trial 4's Optuna config.

Usage:
    conda run -n ensemformer python scripts/debug_nan.py
"""

import pathlib
import sys
import logging
import warnings

import torch
import torch.nn as nn
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
warnings.simplefilter("ignore", FutureWarning)
warnings.simplefilter("ignore", UserWarning)


# ---- Load base config and apply Trial 4 overrides ----
with open(_REPO_ROOT / "config" / "default.yaml") as f:
    config = yaml.safe_load(f)

config["training"]["learning_rate"] = 0.003
config["training"]["weight_decay"] = 0.00088
config["training"]["loss"] = "l1"
config["training"]["silent"] = True
config["training"]["amp"] = False
config["training"]["gradient_clip"] = None
config["data"]["batch_size"] = 64
config["data"]["rep_frame_only"] = True
config["data"]["env"] = ["hexane"]
config["gnn"]["type"] = "egnn"
config["gnn"]["mode"] = "standalone"
config["gnn"]["egnn"]["hidden_nf"] = 256
config["gnn"]["egnn"]["n_layers"] = 5
config["gnn"]["egnn"]["attention"] = False
config["head"]["d_hidden"] = 64
config["head"]["dropout"] = 0.24
config["paths"]["cache_file"] = "data/thumbnail_traj_hexane+water_noH.pt"
config["conformer_transformer"]["d_model"] = 256

from src.mol_loader import MolLoader
from src.networks.cycloformer_model import CycloFormerModule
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
    n_conformers=data_cfg["n_conformers"],
    rep_frame_only=data_cfg["rep_frame_only"],
    split=data_cfg["split"],
    batch_size=data_cfg["batch_size"],
    num_workers=0,
)

modelmodule = CycloFormerModule.from_config(config, datamodule.d_atom, device, 0)
modelmodule.model.to(device)


# ---- NaN detection utilities ----
def has_bad(t):
    if t is None:
        return False
    return torch.isnan(t).any().item() or torch.isinf(t).any().item()


def describe_bad(name, t):
    nan_c = torch.isnan(t).sum().item()
    inf_c = torch.isinf(t).sum().item()
    valid = t[~torch.isnan(t) & ~torch.isinf(t)]
    vmin = valid.min().item() if valid.numel() > 0 else float('nan')
    vmax = valid.max().item() if valid.numel() > 0 else float('nan')
    return f"{name}: NaN={nan_c}, Inf={inf_c}, shape={list(t.shape)}, valid_range=[{vmin:.6g}, {vmax:.6g}]"


# ---- Forward hooks: only record the FIRST NaN layer ----
first_nan_layer = [None]  # mutable container


def make_hook(layer_name):
    def hook_fn(module, inp, out):
        if first_nan_layer[0] is not None:
            return  # already found
        tensors = []
        if isinstance(out, torch.Tensor):
            tensors.append(("output", out))
        elif isinstance(out, tuple):
            for i, x in enumerate(out):
                if isinstance(x, torch.Tensor):
                    tensors.append((f"output[{i}]", x))
        for label, t in tensors:
            if has_bad(t):
                first_nan_layer[0] = f"{layer_name}.{label}"
                return
    return hook_fn


hooks = []
for name, module in modelmodule.model.named_modules():
    if name:
        hooks.append(module.register_forward_hook(make_hook(name)))


# ---- Training loop ----
modelmodule.configure_optimizers(config)
train_dl = datamodule.train_dataloader()

MAX_EPOCHS = 5

print("=" * 70)
print("NaN Diagnostic: EGNN Trial 4")
print(f"lr=0.003, wd=0.00088, bs=64, hidden=256, layers=5, att=False")
print(f"Device: {device}, train_size={len(datamodule.ds_train)}")
print("=" * 70)

for epoch in range(MAX_EPOCHS):
    modelmodule.model.train()
    for step, batch in enumerate(train_dl):
        batch = to_device(batch, device)

        # Forward
        first_nan_layer[0] = None
        pred = modelmodule.forward(batch)
        target = batch["target"]
        loss = modelmodule.loss_fn(pred.flatten(), target.flatten())

        loss_val = loss.item() if not has_bad(loss) else "NaN/Inf"
        pred_min = pred.min().item() if not has_bad(pred) else "NaN"
        pred_max = pred.max().item() if not has_bad(pred) else "NaN"

        # Check for NaN in forward
        fwd_nan = has_bad(pred) or has_bad(loss) or first_nan_layer[0] is not None

        # Backward
        modelmodule.optimizer.zero_grad(set_to_none=True)
        if not has_bad(loss):
            loss.backward()

        # Check grads
        grad_nan = False
        grad_nan_layers = []
        max_grad_norm = 0.0
        max_grad_name = ""
        for pname, p in modelmodule.model.named_parameters():
            if p.grad is not None:
                gn = p.grad.norm().item()
                if gn > max_grad_norm:
                    max_grad_norm = gn
                    max_grad_name = pname
                if has_bad(p.grad):
                    grad_nan = True
                    grad_nan_layers.append(pname)

        # Check params before step
        param_nan_before = False
        for pname, p in modelmodule.model.named_parameters():
            if has_bad(p.data):
                param_nan_before = True
                break

        # Step
        if not has_bad(loss):
            modelmodule.optimizer.step()

        # Check params after step
        param_nan_after = False
        param_nan_after_layers = []
        for pname, p in modelmodule.model.named_parameters():
            if has_bad(p.data):
                param_nan_after = True
                param_nan_after_layers.append(pname)

        # Summary line
        status = "OK"
        if fwd_nan:
            status = "FWD_NAN"
        elif grad_nan:
            status = "GRAD_NAN"
        elif param_nan_after:
            status = "PARAM_NAN"

        print(f"E{epoch}S{step:02d} [{status:9s}] loss={loss_val:<12} "
              f"pred=[{pred_min}, {pred_max}] "
              f"max_grad={max_grad_norm:.3g} ({max_grad_name})")

        if status != "OK":
            print(f"\n{'='*70}")
            print(f"FIRST NaN at epoch={epoch}, step={step}, type={status}")
            print(f"{'='*70}")

            if first_nan_layer[0]:
                print(f"\nFirst NaN activation: {first_nan_layer[0]}")

            if grad_nan_layers:
                print(f"\nGrad NaN layers ({len(grad_nan_layers)}):")
                for gl in grad_nan_layers[:10]:
                    print(f"  {gl}")

            if param_nan_after_layers:
                print(f"\nParam NaN layers after step ({len(param_nan_after_layers)}):")
                for pl in param_nan_after_layers[:10]:
                    p = dict(modelmodule.model.named_parameters())[pl]
                    print(f"  {describe_bad(pl, p.data)}")

            # Dump all param stats at failure
            print(f"\nAll parameter stats:")
            for pname, p in modelmodule.model.named_parameters():
                d = p.data
                valid = d[~torch.isnan(d) & ~torch.isinf(d)]
                if valid.numel() > 0:
                    print(f"  {pname:55s} "
                          f"[{valid.min().item():+.4g}, {valid.max().item():+.4g}] "
                          f"std={valid.std().item():.4g} "
                          f"NaN={torch.isnan(d).sum().item()} Inf={torch.isinf(d).sum().item()}")
                else:
                    print(f"  {pname:55s} ALL NaN/Inf!")

            # Also check coord explosion in the batch
            if "coords" in batch:
                c = batch["coords"]
                print(f"\nInput coords range: [{c.min().item():.4g}, {c.max().item():.4g}]")

            for h in hooks:
                h.remove()
            sys.exit(1)

    if modelmodule.lr_scheduler is not None:
        modelmodule.lr_scheduler.step()
    print(f"--- End of epoch {epoch} ---")

for h in hooks:
    h.remove()

print(f"\nCompleted {MAX_EPOCHS} epochs with NO NaN detected.")
