"""Per-conformer prediction variation analysis across all CV splits.

For each peptide × each split checkpoint, treats each conformer as an
independent sample in a single batch, runs one forward pass, and records
pred_mean, pred_std, pred_range.

Usage:
    python scripts/predict_per_conformer.py \
        --config config/wuxi_bond.yaml \
        --run_dir experiments/egnn \
        --hash faea529c \
        --output experiments/egnn/per_conformer_faea529c.csv

Output CSV: one row per peptide, columns:
    CycPeptMPDB_ID, target,
    split0_pred_mean, split0_pred_std, split0_pred_range,
    split1_pred_mean, split1_pred_std, split1_pred_range,
    ...
    split9_pred_mean, split9_pred_std, split9_pred_range
"""

import argparse
import logging
import pathlib
import sys

import pandas as pd
import torch
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.mol_dataset import MolItem, conformer_collate_fn
from src.mol_loader import MolLoader
from src.networks.cycloformer_model import CycloFormerModule


def predict_per_conformer(molecules, module, inverse_fn, device):
    """Run per-conformer inference on all peptides.

    Returns dict mapping CycPeptMPDB_ID -> (pred_mean, pred_std, pred_range).
    """
    module.model.eval()
    results = {}

    with torch.no_grad():
        for mol in molecules:
            n_conf = mol.n_conformers
            singles = [
                MolItem(
                    node_feat=mol.node_feat,
                    adj=mol.adj,
                    bond_types=mol.bond_types,
                    conformers=[mol.conformers[j]],
                    label=mol.y,
                    label_cls=mol.y_cls,
                    CycPeptMPDB_ID=mol.CycPeptMPDB_ID,
                )
                for j in range(n_conf)
            ]
            batch = conformer_collate_fn(singles)
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)

            preds = module.model(batch)["pred"].squeeze(-1).cpu()  # (K,)
            if preds.dim() == 0:
                preds = preds.unsqueeze(0)
            preds_orig = torch.stack([inverse_fn(p) for p in preds])

            results[mol.CycPeptMPDB_ID] = (
                preds_orig.mean().item(),
                preds_orig.std().item(),
                (preds_orig.max() - preds_orig.min()).item(),
            )
    return results


def load_molecules(config):
    """Load all molecules from cache with all conformers."""
    cache_path = _REPO_ROOT / config["paths"]["cache_file"]
    logging.info(f"Loading cache: {cache_path}")
    data = torch.load(str(cache_path), weights_only=False)
    raw_molecules = data["molecules"]
    d_atom = data["d_atom"]
    cache_envs = data["envs"]
    selected_envs = config["data"]["env"] if config["data"]["env"] else cache_envs

    # Build a dummy loader for env selection and label transform
    loader_dummy = MolLoader.__new__(MolLoader)
    loader_dummy.LABEL_MIN = MolLoader.LABEL_MIN
    loader_dummy.LABEL_MAX = MolLoader.LABEL_MAX
    loader_dummy._rep_frame_only = False
    loader_dummy._n_conformers = None  # use all conformers in cache
    loader_dummy._envs = selected_envs

    molecules = []
    for m in raw_molecules:
        rep_frame_idxs = m.get("rep_frame_idxs")
        confs, _ = loader_dummy._select_env_conformers(m["envs"], selected_envs, rep_frame_idxs)
        label = loader_dummy._transform_label(m["label"])
        label_cls = MolLoader._transform_label_cls(m["label"])
        molecules.append(
            MolItem(
                node_feat=m["node_feat"],
                adj=m["adj"],
                bond_types=m["bond_types"],
                conformers=confs,
                label=label,
                label_cls=label_cls,
                CycPeptMPDB_ID=m["CycPeptMPDB_ID"],
            )
        )
    logging.info(f"Loaded {len(molecules)} peptides, {molecules[0].n_conformers} conformers each")
    return molecules, d_atom, loader_dummy.inverse_transform_label


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Per-conformer prediction variation across splits")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--run_dir", type=str, required=True,
                        help="Directory containing run_<hash>_split<i> folders")
    parser.add_argument("--hash", type=str, required=True,
                        help="Config hash used in run folder names")
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    molecules, d_atom, inverse_fn = load_molecules(config)

    # Build base dataframe: CycPeptMPDB_ID + target
    base_rows = []
    for mol in molecules:
        target_orig = inverse_fn(torch.tensor(mol.y)).item()
        base_rows.append({
            "CycPeptMPDB_ID": mol.CycPeptMPDB_ID,
            "target": target_orig,
        })
    df = pd.DataFrame(base_rows)

    run_dir = pathlib.Path(args.run_dir)

    for split_idx in range(10):
        split_tag = f"split{split_idx}"
        ckpt_path = run_dir / f"run_{args.hash}_{split_tag}" / "best_epoch_ckpt.pth"
        if not ckpt_path.exists():
            logging.error(f"Checkpoint not found: {ckpt_path}, skipping {split_tag}")
            continue

        logging.info(f"Loading checkpoint: {ckpt_path}")
        module = CycloFormerModule.from_config(config, d_atom, device, 0)
        ckpt = torch.load(ckpt_path, map_location=device)
        module.model.load_state_dict(ckpt["state_dict"])
        module.model.to(device)

        logging.info(f"Running per-conformer inference for {split_tag} ...")
        results = predict_per_conformer(molecules, module, inverse_fn, device)

        col_mean = f"{split_tag}_pred_mean"
        col_std = f"{split_tag}_pred_std"
        col_range = f"{split_tag}_pred_range"
        df[col_mean] = df["CycPeptMPDB_ID"].map(lambda pid: results[pid][0])
        df[col_std] = df["CycPeptMPDB_ID"].map(lambda pid: results[pid][1])
        df[col_range] = df["CycPeptMPDB_ID"].map(lambda pid: results[pid][2])

        del module
        torch.cuda.empty_cache()

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logging.info(f"Saved {len(df)} rows × {len(df.columns)} columns to {out_path}")

    # Summary
    std_cols = [c for c in df.columns if c.endswith("_pred_std")]
    range_cols = [c for c in df.columns if c.endswith("_pred_range")]
    print(f"\n{'='*60}")
    print(f"Per-conformer prediction variation ({len(df)} peptides, {len(std_cols)} splits)")
    print(f"  Mean pred_std  (across splits): {df[std_cols].mean().mean():.4f}")
    print(f"  Mean pred_range (across splits): {df[range_cols].mean().mean():.4f}")
    print(f"  Max pred_range  (any split):     {df[range_cols].max().max():.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
