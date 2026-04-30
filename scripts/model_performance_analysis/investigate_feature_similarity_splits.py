"""Investigate feature similarity across multiple CV splits.

Subsamples 500 peptides once (250 permeable + 250 impermeable by ground truth
PAMPA, threshold -6), then extracts backbone features from each split's
checkpoint and measures pairwise similarity. Reports per-split results and
mean ± std across splits.

Usage:
    python scripts/investigate_feature_similarity_splits.py \
        --config experiments/egnn/run_faea529c_split0/config.yaml \
        --run_dir experiments/egnn \
        --run_prefix run_faea529c \
        --n_per_group 250
"""

import argparse
import logging
import pathlib
import random
import sys

import torch
import torch.nn as nn
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from scripts.extract_conformer_features import (
    extract_repframe_features,
    load_repframe_molecules,
)
from scripts.investigate_feature_similarity import (
    apply_norm_layers,
    measure_cross_similarity,
    measure_pairwise_similarity,
    norm_to_pampa,
)
from src.mol_loader import MolLoader
from src.networks.cycloformer_model import CycloFormerModule

# Normalized PAMPA threshold: -6 maps to 0.0
_PAMPA_THRESHOLD_NORM = 0.0


def stratified_subsample(molecules, n_per_group, seed):
    """Pick n_per_group permeable + n_per_group impermeable by ground truth label."""
    perm = [m for m in molecules if m.y > _PAMPA_THRESHOLD_NORM]
    imperm = [m for m in molecules if m.y <= _PAMPA_THRESHOLD_NORM]

    random.seed(seed)
    perm_sample = random.sample(perm, min(n_per_group, len(perm)))
    imperm_sample = random.sample(imperm, min(n_per_group, len(imperm)))

    logging.info(
        f"Stratified subsample: {len(perm_sample)} permeable + "
        f"{len(imperm_sample)} impermeable (from {len(perm)} + {len(imperm)} total)"
    )
    return perm_sample + imperm_sample


def analyze_one_split(molecules_sub, config, d_atom, ckpt_path, device):
    """Load checkpoint, extract features, measure similarity.

    Returns dict with raw and batchnorm similarity stats.
    """
    module = CycloFormerModule.from_config(config, d_atom, device, 0)
    ckpt = torch.load(ckpt_path, map_location=device)
    module.model.load_state_dict(ckpt["state_dict"])
    module.model.to(device)

    features, predictions, labels, peptide_ids = extract_repframe_features(
        molecules_sub, module, device
    )

    # Group by ground truth label
    perm_mask = labels > _PAMPA_THRESHOLD_NORM
    imperm_mask = ~perm_mask
    feat_perm = features[perm_mask]
    feat_imperm = features[imperm_mask]

    raw_results = {
        "perm_perm": measure_pairwise_similarity(feat_perm),
        "imperm_imperm": measure_pairwise_similarity(feat_imperm),
        "perm_imperm": measure_cross_similarity(feat_perm, feat_imperm),
        "overall": measure_pairwise_similarity(features),
    }

    # BatchNorm
    with torch.no_grad():
        normed = apply_norm_layers(features)
    bn_feat = normed["BatchNorm1d"]
    bn_perm = bn_feat[perm_mask]
    bn_imperm = bn_feat[imperm_mask]

    bn_results = {
        "perm_perm": measure_pairwise_similarity(bn_perm),
        "imperm_imperm": measure_pairwise_similarity(bn_imperm),
        "perm_imperm": measure_cross_similarity(bn_perm, bn_imperm),
        "overall": measure_pairwise_similarity(bn_feat),
    }

    del module
    torch.cuda.empty_cache()

    return {"raw": raw_results, "bn": bn_results}


def aggregate_results(all_split_results):
    """Compute mean ± std across splits for each metric."""
    import numpy as np

    agg = {}
    for norm_key in ["raw", "bn"]:
        agg[norm_key] = {}
        for group_key in ["overall", "perm_perm", "imperm_imperm", "perm_imperm"]:
            cosines = [r[norm_key][group_key]["cosine_mean"] for r in all_split_results]
            l2s = [r[norm_key][group_key]["l2_mean"] for r in all_split_results]
            agg[norm_key][group_key] = {
                "cosine_mean": np.mean(cosines),
                "cosine_std": np.std(cosines),
                "l2_mean": np.mean(l2s),
                "l2_std": np.std(l2s),
            }
    return agg


def print_split_table(split_results):
    """Print per-split cosine means."""
    header = f"{'Split':<8} | {'Raw Overall':>12} | {'Raw P↔P':>10} | {'Raw I↔I':>10} | {'Raw P↔I':>10} | {'BN Overall':>12} | {'BN P↔P':>10} | {'BN I↔I':>10} | {'BN P↔I':>10}"
    sep = "-" * len(header)
    print(f"\n{sep}")
    print(header)
    print(sep)
    for i, r in enumerate(split_results):
        print(
            f"split{i:<3} | "
            f"{r['raw']['overall']['cosine_mean']:>12.4f} | "
            f"{r['raw']['perm_perm']['cosine_mean']:>10.4f} | "
            f"{r['raw']['imperm_imperm']['cosine_mean']:>10.4f} | "
            f"{r['raw']['perm_imperm']['cosine_mean']:>10.4f} | "
            f"{r['bn']['overall']['cosine_mean']:>12.4f} | "
            f"{r['bn']['perm_perm']['cosine_mean']:>10.4f} | "
            f"{r['bn']['imperm_imperm']['cosine_mean']:>10.4f} | "
            f"{r['bn']['perm_imperm']['cosine_mean']:>10.4f}"
        )
    print(sep)


def print_aggregate_table(agg):
    """Print mean ± std across splits."""
    header = f"{'Norm':<12} | {'Group':<16} | {'Cosine mean ± std':>22} | {'L2 mean ± std':>22}"
    sep = "-" * len(header)
    print(f"\n{sep}")
    print(header)
    print(sep)
    labels = {
        "overall": "Overall",
        "perm_perm": "Perm ↔ Perm",
        "imperm_imperm": "Imperm ↔ Imperm",
        "perm_imperm": "Perm ↔ Imperm",
    }
    for norm_key, norm_label in [("raw", "Raw"), ("bn", "BatchNorm")]:
        for group_key, group_label in labels.items():
            s = agg[norm_key][group_key]
            print(
                f"{norm_label:<12} | {group_label:<16} | "
                f"{s['cosine_mean']:>8.4f} ± {s['cosine_std']:<8.4f} | "
                f"{s['l2_mean']:>8.4f} ± {s['l2_std']:<8.4f}"
            )
        print(sep)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Feature similarity across CV splits")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--run_prefix", type=str, required=True,
                        help="Directory prefix before _split{i}, e.g. 'run_faea529c' or 'run_cpmp_best'")
    parser.add_argument("--n_per_group", type=int, required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    molecules, d_atom = load_repframe_molecules(config)
    molecules_sub = stratified_subsample(molecules, args.n_per_group, seed=42)

    run_dir = pathlib.Path(args.run_dir)
    all_split_results = []

    for split_idx in range(10):
        split_tag = f"split{split_idx}"
        ckpt_path = run_dir / f"{args.run_prefix}_{split_tag}" / "best_epoch_ckpt.pth"
        if not ckpt_path.exists():
            logging.error(f"Checkpoint not found: {ckpt_path}, skipping")
            continue

        logging.info(f"Analyzing {split_tag} ...")
        result = analyze_one_split(molecules_sub, config, d_atom, ckpt_path, device)
        all_split_results.append(result)

    print(f"\n{'='*80}")
    print(f"Feature similarity across {len(all_split_results)} splits (prefix: {args.run_prefix})")
    print(f"Peptides: {len(molecules_sub)} ({args.n_per_group} perm + {args.n_per_group} imperm by ground truth)")
    print(f"{'='*80}")

    print_split_table(all_split_results)

    agg = aggregate_results(all_split_results)
    print_aggregate_table(agg)


if __name__ == "__main__":
    main()
