"""Investigate intra-peptide conformer feature diversity with BatchNorm.

For each peptide, extracts backbone features for all K conformers, measures
pairwise cosine similarity among them (intra-peptide diversity), then applies
BatchNorm across realistic mini-batches and measures again.

Tests whether BatchNorm applied to mini-batches of peptides increases the
diversity of conformer tokens within the same peptide.

Usage:
    python scripts/investigate_conformer_diversity.py \
        --config experiments/egnn/run_faea529c_split0/config.yaml \
        --run_dir experiments/egnn --run_prefix run_faea529c \
        --n_peptides 100 --batch_sizes 8,16
"""

import argparse
import logging
import pathlib
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import torch.nn.functional as F

from src.mol_dataset import MolItem, conformer_collate_fn
from src.mol_loader import MolLoader
from src.networks.cycloformer_model import CycloFormerModule

_PAMPA_THRESHOLD_NORM = 0.0


def measure_pairwise_similarity(features):
    """Compute pairwise cosine similarity and L2 distance statistics.

    Args:
        features: tensor(N, d_model)

    Returns:
        dict with cosine and L2 stats (mean, std, min, max), or None if N < 2
    """
    n = features.shape[0]
    if n < 2:
        return None

    mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)

    feat_norm = F.normalize(features, dim=-1)
    cosine_matrix = feat_norm @ feat_norm.mT if features.ndim > 2 else feat_norm @ feat_norm.T
    pairwise_cosine = cosine_matrix[mask]

    diffs = features.unsqueeze(0) - features.unsqueeze(1)
    l2_matrix = diffs.norm(dim=-1)
    pairwise_l2 = l2_matrix[mask]

    return {
        "cosine_mean": pairwise_cosine.mean().item(),
        "cosine_std": pairwise_cosine.std().item(),
        "cosine_min": pairwise_cosine.min().item(),
        "cosine_max": pairwise_cosine.max().item(),
        "l2_mean": pairwise_l2.mean().item(),
        "l2_std": pairwise_l2.std().item(),
        "l2_min": pairwise_l2.min().item(),
        "l2_max": pairwise_l2.max().item(),
    }


def load_all_conformer_molecules(config):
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
    n_conf = config["data"].get("total_conformers")
    loader_dummy._n_conformers = n_conf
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
    return molecules, d_atom


def stratified_subsample(molecules, n_per_group, seed):
    """Pick n_per_group permeable + n_per_group impermeable by ground truth label."""
    perm = [m for m in molecules if m.y > _PAMPA_THRESHOLD_NORM]
    imperm = [m for m in molecules if m.y <= _PAMPA_THRESHOLD_NORM]
    random.seed(seed)
    perm_sample = random.sample(perm, min(n_per_group, len(perm)))
    imperm_sample = random.sample(imperm, min(n_per_group, len(imperm)))
    logging.info(
        f"Stratified subsample: {len(perm_sample)} perm + {len(imperm_sample)} imperm "
        f"(from {len(perm)} + {len(imperm)} total)"
    )
    return perm_sample + imperm_sample


def extract_per_conformer_features(molecules, module, device):
    """Extract per-conformer features for each peptide.

    Returns dict: {CycPeptMPDB_ID: tensor(K, d_model)}
    """
    core = getattr(module.model, "module", module.model)
    core.eval()
    result = {}

    with torch.no_grad():
        for mol in molecules:
            # Create single-conformer MolItems and batch them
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
                for j in range(mol.n_conformers)
            ]
            batch = conformer_collate_fn(singles)
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)

            # (K, 1, d_model) -> (K, d_model)
            features = core.extract_features(batch).squeeze(1)
            result[mol.CycPeptMPDB_ID] = features.cpu()

    return result


def measure_intra_peptide_similarity(features_dict):
    """Measure mean intra-peptide pairwise cosine similarity.

    Args:
        features_dict: {peptide_id: tensor(K, d_model)}

    Returns:
        mean cosine similarity across all peptides, std across peptides
    """
    cosines = []
    for pid, feat in features_dict.items():
        stats = measure_pairwise_similarity(feat)
        if stats is not None:
            cosines.append(stats["cosine_mean"])
    return np.mean(cosines), np.std(cosines)


def measure_inter_peptide_similarity(features_dict):
    """Measure inter-peptide cosine similarity using mean conformer features.

    For each peptide, computes the centroid of its K conformer features,
    then measures pairwise cosine similarity between peptide centroids.

    Args:
        features_dict: {peptide_id: tensor(K, d_model)}

    Returns:
        mean cosine similarity across peptide pairs, std
    """
    centroids = torch.stack([feat.mean(dim=0) for feat in features_dict.values()])  # (N, d_model)
    stats = measure_pairwise_similarity(centroids)
    if stats is None:
        return float("nan"), float("nan")
    return stats["cosine_mean"], stats["cosine_std"]


def apply_bn_mini_batches(features_dict, batch_size, seed):
    """Apply BatchNorm in mini-batches of peptides, return BN'd features per peptide.

    Groups peptides into mini-batches of `batch_size`. For each mini-batch,
    pools all conformers into (batch_size × K, d_model), applies BN, then
    splits back per peptide.

    Args:
        features_dict: {peptide_id: tensor(K, d_model)}
        batch_size: number of peptides per mini-batch
        seed: random seed for shuffling

    Returns:
        dict: {peptide_id: tensor(K, d_model)} after BN
    """
    pids = list(features_dict.keys())
    random.seed(seed)
    random.shuffle(pids)

    d_model = next(iter(features_dict.values())).shape[1]
    bn = nn.BatchNorm1d(d_model)
    bn.train()

    bn_features = {}
    for i in range(0, len(pids), batch_size):
        batch_pids = pids[i:i + batch_size]
        if len(batch_pids) < 2:
            # BN needs at least 2 samples; skip incomplete mini-batch
            continue
        # Stack all conformers from this mini-batch
        batch_feats = [features_dict[pid] for pid in batch_pids]
        k_per_peptide = [f.shape[0] for f in batch_feats]
        pooled = torch.cat(batch_feats, dim=0)  # (sum(K_i), d_model)

        with torch.no_grad():
            normed = bn(pooled)

        # Split back per peptide
        offset = 0
        for pid, k in zip(batch_pids, k_per_peptide):
            bn_features[pid] = normed[offset:offset + k].detach()
            offset += k

    return bn_features


def analyze_one_split(molecules_sub, config, d_atom, ckpt_path, device, batch_sizes):
    """Load checkpoint, extract features, measure intra-peptide diversity."""
    module = CycloFormerModule.from_config(config, d_atom, device, 0)
    ckpt = torch.load(ckpt_path, map_location=device)
    module.model.load_state_dict(ckpt["state_dict"])
    module.model.to(device)

    features_dict = extract_per_conformer_features(molecules_sub, module, device)

    # Raw similarity
    raw_intra_mean, raw_intra_std = measure_intra_peptide_similarity(features_dict)
    raw_inter_mean, raw_inter_std = measure_inter_peptide_similarity(features_dict)

    # BN similarity for each batch size
    bn_results = {}
    for bs in batch_sizes:
        bn_features = apply_bn_mini_batches(features_dict, bs, seed=42)
        bn_intra_mean, bn_intra_std = measure_intra_peptide_similarity(bn_features)
        bn_inter_mean, bn_inter_std = measure_inter_peptide_similarity(bn_features)
        bn_results[bs] = {
            "intra": (bn_intra_mean, bn_intra_std),
            "inter": (bn_inter_mean, bn_inter_std),
        }

    del module
    torch.cuda.empty_cache()

    return {
        "raw_intra": (raw_intra_mean, raw_intra_std),
        "raw_inter": (raw_inter_mean, raw_inter_std),
        "bn": bn_results,
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Intra-peptide conformer diversity with BatchNorm")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--run_prefix", type=str, required=True,
                        help="Directory prefix before _split{i}, e.g. 'run_faea529c' or 'run_cpmp_best'")

    parser.add_argument("--n_peptides", type=int, required=True)
    parser.add_argument("--batch_sizes", type=str, required=True, help="Comma-separated, e.g. 8,16")
    args = parser.parse_args()

    batch_sizes = [int(x) for x in args.batch_sizes.split(",")]

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    molecules, d_atom = load_all_conformer_molecules(config)
    n_per_group = args.n_peptides // 2
    molecules_sub = stratified_subsample(molecules, n_per_group, seed=42)

    run_dir = pathlib.Path(args.run_dir)
    all_split_results = []

    for split_idx in range(10):
        split_tag = f"split{split_idx}"
        ckpt_path = run_dir / f"{args.run_prefix}_{split_tag}" / "best_epoch_ckpt.pth"
        if not ckpt_path.exists():
            logging.error(f"Checkpoint not found: {ckpt_path}, skipping")
            continue

        logging.info(f"Analyzing {split_tag} ...")
        result = analyze_one_split(molecules_sub, config, d_atom, ckpt_path, device, batch_sizes)
        all_split_results.append(result)

    # Print per-split table
    n_splits = len(all_split_results)
    n_conf = molecules_sub[0].n_conformers
    print(f"\n{'='*120}")
    print(f"Conformer cosine similarity ({n_splits} splits, prefix: {args.run_prefix})")
    print(f"Peptides: {len(molecules_sub)}, Conformers/peptide: {n_conf}")
    print(f"{'='*120}")

    # Intra-peptide table
    bn_intra_hdrs = "".join(f" | BN(bs={bs}) intra" for bs in batch_sizes)
    intra_header = f"{'Split':<8} | {'Raw intra':>14}{bn_intra_hdrs}"
    sep = "-" * len(intra_header)
    print(f"\nIntra-peptide (conformers of same peptide):")
    print(sep)
    print(intra_header)
    print(sep)
    for i, r in enumerate(all_split_results):
        raw_str = f"{r['raw_intra'][0]:>14.4f}"
        bn_strs = "".join(f" | {r['bn'][bs]['intra'][0]:>14.4f}" for bs in batch_sizes)
        print(f"split{i:<3} | {raw_str}{bn_strs}")
    print(sep)

    # Inter-peptide table
    bn_inter_hdrs = "".join(f" | BN(bs={bs}) inter" for bs in batch_sizes)
    inter_header = f"{'Split':<8} | {'Raw inter':>14}{bn_inter_hdrs}"
    sep2 = "-" * len(inter_header)
    print(f"\nInter-peptide (centroids of different peptides):")
    print(sep2)
    print(inter_header)
    print(sep2)
    for i, r in enumerate(all_split_results):
        raw_str = f"{r['raw_inter'][0]:>14.4f}"
        bn_strs = "".join(f" | {r['bn'][bs]['inter'][0]:>14.4f}" for bs in batch_sizes)
        print(f"split{i:<3} | {raw_str}{bn_strs}")
    print(sep2)

    # Aggregate across splits
    print(f"\nAggregate (mean ± std across {n_splits} splits):")
    print(f"{'':>20} | {'Intra-peptide':>18} | {'Inter-peptide':>18}")
    print("-" * 62)
    raw_intra = [r["raw_intra"][0] for r in all_split_results]
    raw_inter = [r["raw_inter"][0] for r in all_split_results]
    print(f"{'Raw':<20} | {np.mean(raw_intra):>7.4f} ± {np.std(raw_intra):<7.4f} | {np.mean(raw_inter):>7.4f} ± {np.std(raw_inter):<7.4f}")
    for bs in batch_sizes:
        bn_intra = [r["bn"][bs]["intra"][0] for r in all_split_results]
        bn_inter = [r["bn"][bs]["inter"][0] for r in all_split_results]
        print(f"{'BN(bs=' + str(bs) + ')':<20} | {np.mean(bn_intra):>7.4f} ± {np.std(bn_intra):<7.4f} | {np.mean(bn_inter):>7.4f} ± {np.std(bn_inter):<7.4f}")


if __name__ == "__main__":
    main()
