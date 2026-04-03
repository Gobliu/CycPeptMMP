"""Merge per-frame descriptors into an existing conformer cache.

Takes a conformer cache (.pt from preprocess_trajectories.py) and a
descriptor cache (.pt from per-frame preprocessing), and produces a new
cache with per-frame auxiliary targets attached to each molecule.

Molecules missing from the descriptor cache are dropped. Normalization
stats (mean, std) are computed over the entire dataset and stored in the
cache for use at training time.

Usage:
    python scripts/merge_descriptors.py \
        --conformer data/CycPeptMPDB-4D_hexane+water_noH.pt \
        --descriptors data/per_frame_descriptors.pt \
        --output data/CycPeptMPDB-4D_hexane+water_noH_aux.pt
"""

import argparse
import gc
import logging
import pathlib
import sys

import numpy as np
import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))


def get_args():
    parser = argparse.ArgumentParser(description="Merge per-frame descriptors into conformer cache")
    parser.add_argument("--conformer", required=True, help="Path to conformer cache .pt")
    parser.add_argument("--descriptors", required=True, help="Path to descriptor cache .pt")
    parser.add_argument("--output", required=True, help="Output path for merged cache .pt")
    return parser.parse_args()


def compute_normalization_stats(molecules, envs, feature_names):
    """Compute per-feature mean and std across all molecules and frames.

    Returns dict mapping feature_name -> {"mean": float, "std": float}.
    """
    accumulators = {f: [] for f in feature_names}

    for mol in molecules:
        for env in envs:
            aux = mol["aux_targets"][env]
            for i, feat in enumerate(feature_names):
                accumulators[feat].append(aux[:, i])

    stats = {}
    for feat in feature_names:
        all_vals = np.concatenate(accumulators[feat])
        stats[feat] = {"mean": float(np.mean(all_vals)), "std": float(np.std(all_vals))}
    return stats


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = get_args()

    logging.info(f"Loading conformer cache: {args.conformer}")
    conf_cache = torch.load(args.conformer, weights_only=False)

    logging.info(f"Loading descriptor cache: {args.descriptors}")
    desc_cache = torch.load(args.descriptors, weights_only=False)

    metadata = desc_cache["metadata"]
    feature_names = list(metadata.keys())
    envs = conf_cache["envs"]
    logging.info(f"Features: {feature_names}")
    logging.info(f"Envs: {envs}")

    # Build descriptor lookup (skip metadata key)
    desc_ids = {mid for mid in desc_cache if mid != "metadata"}
    logging.info(f"Descriptor cache: {len(desc_ids)} molecules")
    logging.info(f"Conformer cache: {len(conf_cache['molecules'])} molecules")

    merged_molecules = []
    skipped = []

    for mol in conf_cache["molecules"]:
        cpmp_id = mol["CycPeptMPDB_ID"]
        if cpmp_id not in desc_ids:
            skipped.append(cpmp_id)
            continue

        desc_mol = desc_cache[cpmp_id]

        # Build aux_targets: dict[env] -> np.array (N_frames, N_features)
        aux_targets = {}
        valid = True
        for env in envs:
            if env not in desc_mol:
                skipped.append(cpmp_id)
                valid = False
                break

            n_conf_frames = len(mol["envs"][env])
            arrays = []
            for feat in feature_names:
                arr = desc_mol[env][feat]
                if len(arr) != n_conf_frames:
                    logging.warning(
                        f"Frame count mismatch for {cpmp_id} {env} {feat}: "
                        f"conformer={n_conf_frames}, descriptor={len(arr)}. Skipping."
                    )
                    valid = False
                    break
                arrays.append(arr)

            if not valid:
                break
            aux_targets[env] = np.stack(arrays, axis=1).astype(np.float32)  # (N_frames, N_features)

        if not valid:
            continue

        mol["aux_targets"] = aux_targets
        merged_molecules.append(mol)

    logging.info(f"Merged: {len(merged_molecules)} molecules, skipped: {len(skipped)}")

    # Compute normalization stats
    logging.info("Computing normalization stats ...")
    norm_stats = compute_normalization_stats(merged_molecules, envs, feature_names)
    for feat, stats in norm_stats.items():
        logging.info(f"  {feat}: mean={stats['mean']:.4f}, std={stats['std']:.4f}")

    # Build output cache
    output = {
        "molecules": merged_molecules,
        "d_atom": conf_cache["d_atom"],
        "envs": envs,
        "aux_metadata": metadata,
        "aux_feature_names": feature_names,
        "aux_norm_stats": norm_stats,
    }

    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logging.info(f"Saving merged cache to {output_path} ...")
    torch.save(output, output_path, _use_new_zipfile_serialization=False)

    del output, merged_molecules, conf_cache, desc_cache
    gc.collect()

    size_mb = output_path.stat().st_size / 1024 / 1024
    logging.info(f"Done. Output: {output_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
