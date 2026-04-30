"""Quantify train-set fit on PAMPA <= -8 peptides across DMPNN baseline splits.

Context
-------
Labels are clipped to [-8, -4] then scaled to [-1, 1]; so `target == -1.0`
covers every peptide whose raw PAMPA is <= -8 (the left-clamped bin). We
load each split's saved `best_epoch_ckpt.pth`, run inference on that split's
*train* subset, and look only at those clamped samples. The question is
"how badly does the model fit data it has already seen on the tail?".

Thresholds are stated in raw PAMPA units (pred rescaled back via
MolLoader.inverse_transform_label):
    err > 0.5   -> pred PAMPA > -7.5
    err > 1.0   -> pred PAMPA > -7.0
    err > 2.0   -> pred PAMPA > -6.0  (predicting the bulk)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.mol_dataset import conformer_collate_fn  # noqa: E402
from src.mol_loader import MolLoader, get_conformer_selection_kwargs  # noqa: E402
from src.models_2d.dmpnn import DMPNN, DMPNNHead  # noqa: E402

# Reuse the Model2D wrapper defined in train_2d.py (so state_dict keys match).
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from train_2d import Model2D  # noqa: E402


RUN_ROOT  = REPO_ROOT / "experiments" / "dmpnn"
SPLITS    = list(range(10))
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_loader(cfg: dict) -> MolLoader:
    dc = cfg["data"]
    env = dc["env"] if isinstance(dc["env"], list) else [dc["env"]]
    return MolLoader(
        csv_path=_resolve(cfg["paths"]["csv_path"]),
        cache_file=_resolve(cfg["paths"]["cache_file"]),
        env=env,
        **get_conformer_selection_kwargs(dc),
        rep_frame_only=dc["rep_frame_only"],
        split=dc["split"],
        batch_size=64,
        num_workers=0,
        balanced_sampling="none",
        bin_counts_file=None,
    )


def build_model(cfg: dict, d_atom: int) -> Model2D:
    dmpnn_cfg = cfg["model"]["dmpnn"]
    head_cfg  = cfg["head"]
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
    return Model2D(backbone, head_reg, head_cls=None)


def collect_train_preds(model: Model2D, ds_train, device) -> pd.DataFrame:
    """Run model over train subset (unshuffled, batched)."""
    dl = DataLoader(
        ds_train, batch_size=64, shuffle=False,
        collate_fn=conformer_collate_fn, num_workers=0,
    )
    model.eval()
    ids, preds, targets = [], [], []
    with torch.inference_mode():
        for batch in dl:
            node_feat = batch["node_feat"][:, 0].to(device)
            bond_type = batch["bond_type"][:, 0].to(device)
            atom_mask = batch["atom_mask"].to(device)
            h = model.backbone(node_feat, bond_type, atom_mask)
            p = model.head_reg(h).flatten().detach().cpu().numpy()
            t = batch["target"].flatten().detach().cpu().numpy()
            preds.append(p); targets.append(t); ids.extend(batch["CycPeptMPDB_ID"])
    return pd.DataFrame({
        "CycPeptMPDB_ID": ids,
        "target_scaled": np.concatenate(targets),
        "pred_scaled":   np.concatenate(preds),
    })


def analyze_split(split_idx: int, run_stem: str) -> tuple[dict, pd.DataFrame]:
    run_dir = RUN_ROOT / f"{run_stem}{split_idx}"
    cfg_path = run_dir / "config.yaml"
    ckpt_path = run_dir / "best_epoch_ckpt.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)

    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)
    # Multi-split config files list all 10; pin to this one for loader.
    cfg["data"]["split"] = split_idx

    loader = build_loader(cfg)
    model  = build_model(cfg, loader.d_atom).to(DEVICE)
    ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    # Legacy baseline checkpoints used `head.*`; current code uses `head_reg.*`.
    sd = ck["state_dict"]
    sd = {(k.replace("head.", "head_reg.", 1) if k.startswith("head.") else k): v
          for k, v in sd.items()}
    model.load_state_dict(sd)

    df = collect_train_preds(model, loader.ds_train, DEVICE)
    df["target_pampa"] = [loader.inverse_transform_label(x) for x in df["target_scaled"]]
    df["pred_pampa"]   = [loader.inverse_transform_label(x) for x in df["pred_scaled"]]
    df["split"] = split_idx

    # Slice to left-clamped samples: target_scaled == -1 -> raw PAMPA <= -8.
    tail = df[df["target_scaled"] == -1.0].copy()
    tail["abs_err_pampa"] = (tail["pred_pampa"] - tail["target_pampa"]).abs()
    # Clamped view: clip pred into [-8, -4] before computing error.
    # Matches how `clamp_eval` scored these runs at val/test time.
    tail["pred_pampa_clamped"] = tail["pred_pampa"].clip(-8.0, -4.0)
    tail["abs_err_pampa_clamped"] = (tail["pred_pampa_clamped"] - tail["target_pampa"]).abs()

    summary = {
        "split": split_idx,
        "best_epoch": int(ck.get("epoch", -1)),
        "n_train_total": len(df),
        "n_train_tail (raw PAMPA <= -8)": int(len(tail)),
        "mae_tail_pampa": float(tail["abs_err_pampa"].mean()),
        "mae_tail_pampa_CLAMPED": float(tail["abs_err_pampa_clamped"].mean()),
        "median_err_tail_pampa": float(tail["abs_err_pampa"].median()),
        "n_err_gt_0p5": int((tail["abs_err_pampa_clamped"] > 0.5).sum()),
        "n_err_gt_1p0": int((tail["abs_err_pampa_clamped"] > 1.0).sum()),
        "n_err_gt_2p0": int((tail["abs_err_pampa_clamped"] > 2.0).sum()),
        "n_pred_below_minus8":    int((tail["pred_pampa"] <= -8.0).sum()),
        "n_pred_above_minus6":    int((tail["pred_pampa"] > -6.0).sum()),
        "mean_pred_pampa_on_tail": float(tail["pred_pampa"].mean()),
    }
    return summary, tail


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--run-stem", default="run_dmpnn_baseline_split",
        help="Prefix of the split dirs under experiments/dmpnn/. "
             "e.g. run_dmpnn_censored_sqrt_depth1_split",
    )
    parser.add_argument(
        "--tag", default="baseline",
        help="Short tag for output filenames, e.g. 'baseline' or 'censored_sqrt'.",
    )
    args = parser.parse_args()

    out_csv = REPO_ROOT / "docs" / "experiments" / f"dmpnn_{args.tag}_train_fit_pampa_n8.csv"

    rows = []
    tails = []
    for s in SPLITS:
        print(f"\n=== split {s} ({args.run_stem}{s}) ===", flush=True)
        summary, tail = analyze_split(s, args.run_stem)
        for k, v in summary.items():
            print(f"  {k:>32s}: {v}")
        rows.append(summary)
        tails.append(tail)

    df_rows = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_rows.to_csv(out_csv, index=False)
    print(f"\nper-split summary saved -> {out_csv}")

    tails_all = pd.concat(tails, ignore_index=True)
    preds_out = out_csv.with_name(f"dmpnn_{args.tag}_train_fit_pampa_n8_predictions.csv")
    tails_all.to_csv(preds_out, index=False)
    print(f"per-peptide tail preds   -> {preds_out}")

    # Aggregate
    print("\n=== aggregate across 10 splits ===")
    agg = df_rows.drop(columns=["split", "best_epoch"]).agg(["mean", "sum"])
    print(agg.to_string())


def _resolve(p) -> Path:
    q = Path(p)
    return q if q.is_absolute() else REPO_ROOT / q


if __name__ == "__main__":
    main()
