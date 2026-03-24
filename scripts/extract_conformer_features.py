"""Extract per-conformer feature vectors and measure variation.

For each peptide, extracts EGNN backbone embeddings for each conformer
independently, then computes pairwise cosine similarity and L2 distance
between conformer feature vectors.

Usage:
    python scripts/extract_conformer_features.py \
        --config config/wuxi_bond.yaml \
        --run_dir experiments/egnn \
        --hash faea529c \
        --output experiments/egnn/feature_variation_faea529c.csv

Output CSV (one row per peptide):
    CycPeptMPDB_ID, target,
    split0_cosine_mean, split0_cosine_std, split0_l2_mean, split0_l2_std,
    ...
    split9_cosine_mean, split9_cosine_std, split9_l2_mean, split9_l2_std
"""

import argparse
import logging
import pathlib
import sys

import pandas as pd
import torch
import torch.nn.functional as F
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.mol_dataset import MolItem, conformer_collate_fn
from src.mol_loader import MolLoader
from src.networks.cycloformer_model import CycloFormerModule


def extract_feature_variation(molecules, module, device):
    """Extract per-conformer features and compute pairwise variation.

    Returns dict mapping CycPeptMPDB_ID -> (cosine_mean, cosine_std, l2_mean, l2_std).
    """
    core = getattr(module.model, "module", module.model)
    core.eval()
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
                    CycPeptMPDB_ID=mol.CycPeptMPDB_ID,
                )
                for j in range(n_conf)
            ]
            batch = conformer_collate_fn(singles)
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)

            # (K, 1, d_model) -> (K, d_model)
            features = core.extract_features(batch).squeeze(1)

            # Pairwise cosine similarity (upper triangle)
            feat_norm = F.normalize(features, dim=-1)
            cosine_matrix = feat_norm @ feat_norm.T  # (K, K)
            mask = torch.triu(torch.ones(n_conf, n_conf, dtype=torch.bool), diagonal=1)
            pairwise_cosine = cosine_matrix[mask]

            # Pairwise L2 distance
            diffs = features.unsqueeze(0) - features.unsqueeze(1)  # (K, K, d_model)
            l2_matrix = diffs.norm(dim=-1)  # (K, K)
            pairwise_l2 = l2_matrix[mask]

            results[mol.CycPeptMPDB_ID] = (
                pairwise_cosine.mean().item(),
                pairwise_cosine.std().item(),
                pairwise_l2.mean().item(),
                pairwise_l2.std().item(),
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

    loader_dummy = MolLoader.__new__(MolLoader)
    loader_dummy.LABEL_MIN = MolLoader.LABEL_MIN
    loader_dummy.LABEL_MAX = MolLoader.LABEL_MAX
    loader_dummy._rep_frame_only = False
    loader_dummy._n_conformers = None
    loader_dummy._envs = selected_envs

    molecules = []
    for m in raw_molecules:
        rep_frame_idxs = m.get("rep_frame_idxs")
        confs = loader_dummy._select_env_conformers(m["envs"], selected_envs, rep_frame_idxs)
        label = loader_dummy._transform_label(m["label"])
        molecules.append(
            MolItem(
                node_feat=m["node_feat"],
                adj=m["adj"],
                bond_types=m["bond_types"],
                conformers=confs,
                label=label,
                CycPeptMPDB_ID=m["CycPeptMPDB_ID"],
            )
        )
    logging.info(f"Loaded {len(molecules)} peptides, {molecules[0].n_conformers} conformers each")
    return molecules, d_atom, loader_dummy.inverse_transform_label


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Extract conformer feature variation")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--hash", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    molecules, d_atom, inverse_fn = load_molecules(config)

    # Build base dataframe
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

        logging.info(f"Extracting features for {split_tag} ...")
        results = extract_feature_variation(molecules, module, device)

        df[f"{split_tag}_cosine_mean"] = df["CycPeptMPDB_ID"].map(lambda pid: results[pid][0])
        df[f"{split_tag}_cosine_std"] = df["CycPeptMPDB_ID"].map(lambda pid: results[pid][1])
        df[f"{split_tag}_l2_mean"] = df["CycPeptMPDB_ID"].map(lambda pid: results[pid][2])
        df[f"{split_tag}_l2_std"] = df["CycPeptMPDB_ID"].map(lambda pid: results[pid][3])

        del module
        torch.cuda.empty_cache()

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logging.info(f"Saved {len(df)} rows × {len(df.columns)} columns to {out_path}")

    # Summary
    cosine_cols = [c for c in df.columns if c.endswith("_cosine_mean")]
    l2_cols = [c for c in df.columns if c.endswith("_l2_mean")]
    print(f"\n{'='*60}")
    print(f"Feature variation ({len(df)} peptides, {len(cosine_cols)} splits)")
    print(f"  Mean pairwise cosine sim:  {df[cosine_cols].mean().mean():.4f}")
    print(f"  Mean pairwise L2 dist:     {df[l2_cols].mean().mean():.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
