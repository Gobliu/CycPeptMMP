"""Find peptides the model can't fit even during training.

For each split in a completed multi-split DMPNN run dir, loads the split's
best checkpoint, runs deterministic inference on the **TRAIN** subset of that
split, and records per-peptide prediction error. Aggregates across splits —
each peptide normally lands in TRAIN in 8-9 of 10 splits — to surface
peptides whose mean |train error| stays high regardless of which seed-split
they trained under.

Such peptides are candidates for:
  - label noise (PAMPA measurement inconsistent)
  - censored edges (P = -8 or -4, limit-of-detection)
  - intrinsic structural difficulty for the 2D topology representation

Usage:
    python scripts/train_residuals.py \\
        --config config/dmpnn_multitask_cw0p3.yaml \\
        --ckpt-suffix by_mae \\
        --device cpu
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Cache the 22 GB cache file across per-split loader rebuilds. Without this,
# torch.load is called 10x and dominates wallclock (~50 s each).
_CACHE = {}
_ORIG_LOAD = torch.load
def _cached_load(path, *args, **kwargs):
    key = str(path)
    if key in _CACHE:
        return _CACHE[key]
    result = _ORIG_LOAD(path, *args, **kwargs)
    if "CycPeptMPDB-4D" in key and key.endswith(".pt"):
        _CACHE[key] = result
    return result
torch.load = _cached_load

from src.mol_loader import MolLoader, get_conformer_selection_kwargs  # noqa: E402
from src.mol_dataset import conformer_collate_fn  # noqa: E402
from src.models_2d.dmpnn import DMPNN, DMPNNHead  # noqa: E402


def _resolve(p):
    q = Path(p)
    return q if q.is_absolute() else REPO_ROOT / q


class Model2D(torch.nn.Module):
    """Local minimal copy of scripts/train_2d.py's Model2D to avoid import side-effects."""
    def __init__(self, backbone, head_reg, head_cls):
        super().__init__()
        self.backbone = backbone
        self.head_reg = head_reg
        self.head_cls = head_cls

    def forward(self, batch):
        node_feat = batch["node_feat"][:, 0]
        bond_type = batch["bond_type"][:, 0]
        atom_mask = batch["atom_mask"]
        h = self.backbone(node_feat, bond_type, atom_mask)
        out = {"reg": self.head_reg(h)}
        if self.head_cls is not None:
            out["cls_logit"] = self.head_cls(h)
        return out


def build_model(cfg, d_atom, device):
    mcfg = cfg["model"]
    dmpnn_cfg = mcfg["dmpnn"]
    head_cfg = cfg["head"]
    backbone = DMPNN(
        d_atom=d_atom,
        n_bond_types=int(dmpnn_cfg["n_bond_types"]),
        d_hidden=int(dmpnn_cfg["d_hidden"]),
        depth=int(dmpnn_cfg["depth"]),
        dropout=float(dmpnn_cfg["dropout"]),
        d_out=int(dmpnn_cfg["d_out"]),
    )
    head_reg = DMPNNHead(
        d_in=int(dmpnn_cfg["d_out"]),
        d_hidden=int(head_cfg["d_hidden"]),
        dropout=float(head_cfg["dropout"]),
    )
    cls_head_cfg = head_cfg.get("cls")
    head_cls = None
    if cls_head_cfg is not None:
        head_cls = DMPNNHead(
            d_in=int(dmpnn_cfg["d_out"]),
            d_hidden=int(cls_head_cfg["d_hidden"]),
            dropout=float(cls_head_cfg["dropout"]),
        )
    return Model2D(backbone, head_reg, head_cls).to(device)


def collect_train_predictions(model, loader, device):
    model.eval()
    preds, targets, ids = [], [], []
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            out = model(batch)
            preds.append(out["reg"].flatten().cpu().numpy())
            targets.append(batch["target"].flatten().cpu().numpy())
            ids.extend(batch["CycPeptMPDB_ID"])
    return np.concatenate(preds), np.concatenate(targets), ids


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt-suffix", default="by_mae",
                        help="Load best_{suffix}.pth from each split run dir")
    parser.add_argument("--device", default="cpu",
                        help="Run on cpu by default to not contend with a running sweep.")
    parser.add_argument("--output", default=None)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    with Path(args.config).open() as f:
        cfg = yaml.safe_load(f)

    device = torch.device(args.device)
    split_list = cfg["data"]["split"]
    if not isinstance(split_list, list):
        split_list = [split_list]

    base_version = str(cfg["training"]["version"])
    log_dir = _resolve(cfg["paths"]["log_dir"])
    out_path = (Path(args.output) if args.output
                else log_dir / f"train_residuals_{base_version}_{args.ckpt_suffix}.csv")

    all_rows = []
    for s in split_list:
        split_dir = log_dir / f"run_{base_version}_split{s}"
        ckpt_file = split_dir / f"best_{args.ckpt_suffix}.pth"
        if not ckpt_file.exists():
            print(f"[skip split {s}] ckpt missing: {ckpt_file}", file=sys.stderr)
            continue
        print(f"=== split {s} ===", flush=True)

        dc = cfg["data"]
        env = dc["env"] if isinstance(dc["env"], list) else [dc["env"]]
        loader = MolLoader(
            csv_path=_resolve(cfg["paths"]["csv_path"]),
            cache_file=_resolve(cfg["paths"]["cache_file"]),
            env=env,
            **get_conformer_selection_kwargs(dc),
            rep_frame_only=dc["rep_frame_only"],
            split=s,
            batch_size=dc["batch_size"],
            num_workers=0,
            balanced_sampling="none",
            bin_counts_file=None,
        )

        model = build_model(cfg, loader.d_atom, device)
        ck = torch.load(ckpt_file, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])

        # Deterministic train-set pass (no shuffle, no DistributedSampler).
        train_dl = DataLoader(
            loader.ds_train, batch_size=dc["batch_size"], shuffle=False,
            num_workers=0, collate_fn=conformer_collate_fn, pin_memory=(device.type == "cuda"),
        )
        preds, targets, ids = collect_train_predictions(model, train_dl, device)

        df = pd.DataFrame({
            "CycPeptMPDB_ID": ids,
            "target_scaled": targets,
            "pred_scaled": preds,
        })
        df["abs_err_scaled"] = (df["pred_scaled"] - df["target_scaled"]).abs()
        df["target_pampa"] = df["target_scaled"].apply(loader.inverse_transform_label)
        df["pred_pampa"] = df["pred_scaled"].apply(loader.inverse_transform_label)
        df["split"] = s
        df["best_epoch"] = int(ck["epoch"])
        all_rows.append(df)
        print(f"  n_train={len(df)}  "
              f"mean |err|_scaled={df['abs_err_scaled'].mean():.4f}  "
              f"best_epoch={int(ck['epoch'])}", flush=True)

    if not all_rows:
        print("No checkpoints found. Exiting.", file=sys.stderr)
        return
    full = pd.concat(all_rows, ignore_index=True)
    # Raw per-split table for drill-down
    raw_path = out_path.with_name(out_path.stem + "_raw.csv")
    full.to_csv(raw_path, index=False)

    # Aggregate per peptide across splits in which it appeared in TRAIN.
    agg = full.groupby("CycPeptMPDB_ID").agg(
        n_train_splits=("split", "count"),
        target_pampa=("target_pampa", "first"),
        mean_abs_err_scaled=("abs_err_scaled", "mean"),
        std_abs_err_scaled=("abs_err_scaled", "std"),
        max_abs_err_scaled=("abs_err_scaled", "max"),
        mean_pred_pampa=("pred_pampa", "mean"),
    ).reset_index().sort_values("mean_abs_err_scaled", ascending=False)

    # Mark censored edges — PAMPA measurements saturated at -8 or -4 are
    # unreliable and will inflate "train error" artificially.
    agg["is_censored"] = (agg["target_pampa"] <= -7.99) | (agg["target_pampa"] >= -4.01)

    agg.to_csv(out_path, index=False)
    print(f"\nWrote per-peptide aggregate  →  {out_path}")
    print(f"Wrote raw per-split rows     →  {raw_path}")

    print(f"\nTop-{args.top_k} peptides by mean train |error| (scaled, higher = harder):")
    cols_show = ["CycPeptMPDB_ID", "target_pampa", "mean_pred_pampa",
                 "n_train_splits", "mean_abs_err_scaled", "std_abs_err_scaled",
                 "max_abs_err_scaled", "is_censored"]
    print(agg[cols_show].head(args.top_k).to_string(index=False,
                                                    float_format=lambda x: f"{x:.4f}"))

    print(f"\nCensoring breakdown of the top-{args.top_k} worst:")
    top = agg.head(args.top_k)
    print(f"  at P=-8 censor: {int(((top['target_pampa'] <= -7.99)).sum())}")
    print(f"  at P=-4 censor: {int(((top['target_pampa'] >= -4.01)).sum())}")
    print(f"  interior:       {int((~top['is_censored']).sum())}")


if __name__ == "__main__":
    main()
