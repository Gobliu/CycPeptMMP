"""Investigate feature diversity under different normalization layers.

Loads pre-extracted backbone features, measures pairwise cosine similarity
and L2 distance. Two analyses:
1. Overall: raw vs BatchNorm vs LayerNorm
2. Group-wise: split peptides into predicted-permeable / predicted-impermeable
   (PAMPA threshold = -6) and measure within-group and between-group similarity.

Usage:
    python scripts/investigate_feature_similarity.py \
        --input experiments/egnn/repframe_features_faea529c.pt \
        --n_peptides 500
"""

import argparse
import pathlib

import torch
import torch.nn as nn
import torch.nn.functional as F

# PAMPA normalization: label = (PAMPA - mid) / half_range
# mid = (-8 + -4) / 2 = -6, half_range = 2
# PAMPA = label * 2 + (-6)
# Threshold PAMPA = -6 corresponds to normalized label = 0
_PAMPA_THRESHOLD_NORM = 0.0
_PAMPA_MID = -6.0
_PAMPA_HALF_RANGE = 2.0


def norm_to_pampa(norm_val):
    return norm_val * _PAMPA_HALF_RANGE + _PAMPA_MID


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
    cosine_matrix = feat_norm @ feat_norm.T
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


def measure_cross_similarity(features_a, features_b):
    """Compute pairwise cosine similarity and L2 distance between two groups.

    Args:
        features_a: tensor(Na, d_model)
        features_b: tensor(Nb, d_model)

    Returns:
        dict with cosine and L2 stats (mean, std, min, max)
    """
    norm_a = F.normalize(features_a, dim=-1)
    norm_b = F.normalize(features_b, dim=-1)
    cosine_matrix = norm_a @ norm_b.T  # (Na, Nb)
    pairwise_cosine = cosine_matrix.flatten()

    diffs = features_a.unsqueeze(1) - features_b.unsqueeze(0)  # (Na, Nb, d_model)
    l2_matrix = diffs.norm(dim=-1)
    pairwise_l2 = l2_matrix.flatten()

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


def apply_norm_layers(features):
    """Apply each normalization layer to features and return results."""
    d_model = features.shape[1]

    bn = nn.BatchNorm1d(d_model)
    bn.train()
    bn_out = bn(features)

    ln = nn.LayerNorm(d_model)
    ln_out = ln(features)

    return {
        "BatchNorm1d": bn_out.detach(),
        "LayerNorm": ln_out.detach(),
    }


def print_table(title, results):
    """Print a formatted similarity table."""
    header = (
        f"{'Method':<24} | {'Cosine mean±std':>20} | "
        f"{'Cosine [min,max]':>20} | {'L2 mean±std':>20} | {'L2 [min,max]':>20}"
    )
    sep = "-" * len(header)
    print(f"\n{title}")
    print(sep)
    print(header)
    print(sep)
    for name, s in results.items():
        if s is None:
            print(f"{name:<24} |  (too few samples)")
            continue
        print(
            f"{name:<24} | "
            f"{s['cosine_mean']:>8.4f} ± {s['cosine_std']:<8.4f} | "
            f"[{s['cosine_min']:.4f}, {s['cosine_max']:.4f}] | "
            f"{s['l2_mean']:>8.4f} ± {s['l2_std']:<8.4f} | "
            f"[{s['l2_min']:.4f}, {s['l2_max']:.4f}]"
        )
    print(sep)


def main():
    parser = argparse.ArgumentParser(description="Investigate feature similarity")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--n_peptides", type=int, required=True)
    args = parser.parse_args()

    input_path = pathlib.Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    data = torch.load(input_path, weights_only=False)
    features = data["features"]       # (N, d_model)
    predictions = data["predictions"]  # (N,)
    labels = data["labels"]            # (N,)
    n_total = features.shape[0]
    d_model = features.shape[1]

    # Stratified sampling: n_peptides/2 from each group (permeable / impermeable)
    torch.manual_seed(42)
    all_perm_idx = (predictions > _PAMPA_THRESHOLD_NORM).nonzero(as_tuple=True)[0]
    all_imperm_idx = (predictions <= _PAMPA_THRESHOLD_NORM).nonzero(as_tuple=True)[0]
    n_per_group = min(args.n_peptides // 2, len(all_perm_idx), len(all_imperm_idx))
    perm_idx = all_perm_idx[torch.randperm(len(all_perm_idx))[:n_per_group]]
    imperm_idx = all_imperm_idx[torch.randperm(len(all_imperm_idx))[:n_per_group]]
    idx = torch.cat([perm_idx, imperm_idx])
    features_sub = features[idx]
    predictions_sub = predictions[idx]
    labels_sub = labels[idx]

    print(f"Loaded {n_total} peptides, d_model={d_model}")
    print(f"  Total permeable (pred PAMPA > -6): {len(all_perm_idx)}")
    print(f"  Total impermeable (pred PAMPA ≤ -6): {len(all_imperm_idx)}")
    print(f"Stratified subsample: {n_per_group} permeable + {n_per_group} impermeable = {len(idx)}")
    print(f"Label range (PAMPA): [{norm_to_pampa(labels_sub.min()):.2f}, {norm_to_pampa(labels_sub.max()):.2f}]")
    print(f"Pred  range (PAMPA): [{norm_to_pampa(predictions_sub.min()):.2f}, {norm_to_pampa(predictions_sub.max()):.2f}]")

    # ========== Part 1: Overall similarity with normalization ==========
    overall_results = {"Raw": measure_pairwise_similarity(features_sub)}
    with torch.no_grad():
        normed = apply_norm_layers(features_sub)
    for name, feat in normed.items():
        overall_results[name] = measure_pairwise_similarity(feat)

    print_table("PART 1: Overall similarity (raw vs normalization)", overall_results)

    # ========== Part 2: Group-wise similarity by predicted PAMPA ==========
    perm_mask = predictions_sub > _PAMPA_THRESHOLD_NORM
    imperm_mask = ~perm_mask
    n_perm = perm_mask.sum().item()
    n_imperm = imperm_mask.sum().item()

    print(f"\nPAMPA threshold: {_PAMPA_MID} (normalized: {_PAMPA_THRESHOLD_NORM})")
    print(f"Predicted permeable:   {n_perm} peptides")
    print(f"Predicted impermeable: {n_imperm} peptides")

    # Raw features group-wise
    feat_perm = features_sub[perm_mask]
    feat_imperm = features_sub[imperm_mask]
    raw_group = {
        "Perm ↔ Perm": measure_pairwise_similarity(feat_perm),
        "Imperm ↔ Imperm": measure_pairwise_similarity(feat_imperm),
    }
    if n_perm > 0 and n_imperm > 0:
        raw_group["Perm ↔ Imperm"] = measure_cross_similarity(feat_perm, feat_imperm)
    print_table("PART 2a: Group-wise similarity — Raw features", raw_group)

    # BatchNorm features group-wise
    bn_features = normed["BatchNorm1d"]
    bn_perm = bn_features[perm_mask]
    bn_imperm = bn_features[imperm_mask]
    bn_group = {
        "Perm ↔ Perm": measure_pairwise_similarity(bn_perm),
        "Imperm ↔ Imperm": measure_pairwise_similarity(bn_imperm),
    }
    if n_perm > 0 and n_imperm > 0:
        bn_group["Perm ↔ Imperm"] = measure_cross_similarity(bn_perm, bn_imperm)
    print_table("PART 2b: Group-wise similarity — After BatchNorm", bn_group)


if __name__ == "__main__":
    main()
