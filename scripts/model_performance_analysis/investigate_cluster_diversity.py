"""Investigate feature diversity using cluster-representative conformers only.

Parses GROMOS clustering logs to identify middle structures per cluster,
extracts backbone features for only those conformers, and measures
intra-peptide and inter-peptide cosine similarity. Compares with
all-conformer baseline.

Usage:
    python scripts/investigate_cluster_diversity.py \
        --config experiments/egnn/run_faea529c_split0/config.yaml \
        --run_dir experiments/egnn --hash faea529c \
        --n_peptides 100 \
        --log_dir /home/liuw/GitHub/Data/CycPeptMPDB_4D/Water/Logs
"""

import argparse
import logging
import pathlib
import random
import re
import sys

import numpy as np
import torch
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from scripts.model_performance_analysis.investigate_conformer_diversity import (
    extract_per_conformer_features,
    measure_inter_peptide_similarity,
    measure_intra_peptide_similarity,
)
from src.mol_dataset import MolItem, conformer_collate_fn
from src.mol_loader import MolLoader
from src.networks.cycloformer_model import CycloFormerModule

_PAMPA_THRESHOLD_NORM = 0.0
_T0_PS = 20300.0
_DT_PS = 300.0


def time_ns_to_frame(time_ns):
    """Convert time in ns to 1-based frame index."""
    return round((time_ns * 1000 - _T0_PS) / _DT_PS) + 1


def parse_cluster_log(log_path):
    """Parse a GROMOS clustering log file, return list of middle structure times (ns).

    Returns:
        list of float: middle structure time in ns for each cluster
    """
    middle_times = []
    with open(log_path) as f:
        for line in f:
            # Match cluster lines like: "  1 |  42  0.094 |     32 .078 |"
            # or singleton lines like: " 12 |   1       |   29.6      |"
            m = re.match(r'\s*\d+\s*\|\s*\d+\s+[\d.]*\s*\|\s+([\d.]+)\s', line)
            if m:
                middle_times.append(float(m.group(1)))
    return middle_times


def parse_cluster_stats(log_path):
    """Parse cluster count and sizes from log."""
    n_clusters = None
    avg_rmsd = None
    with open(log_path) as f:
        for line in f:
            m = re.match(r'Found (\d+) clusters', line)
            if m:
                n_clusters = int(m.group(1))
            m = re.match(r'Average RMSD is ([\d.]+)', line)
            if m:
                avg_rmsd = float(m.group(1))
    return n_clusters, avg_rmsd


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
    loader_dummy._n_conformers = None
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
    # Also store source info for log file lookup
    csv_path = _REPO_ROOT / config["paths"]["csv_path"]
    import pandas as pd
    df = pd.read_csv(csv_path)
    source_map = {str(r.CycPeptMPDB_ID): str(r.Source) for _, r in df.iterrows()}

    logging.info(f"Loaded {len(molecules)} peptides, {molecules[0].n_conformers} conformers each")
    return molecules, d_atom, source_map


def build_cluster_middle_molecules(molecules, source_map, log_dir):
    """For each molecule, select only cluster-middle conformers.

    Returns:
        cluster_molecules: list of MolItem with only cluster-middle conformers
        cluster_counts: dict {CycPeptMPDB_ID: n_clusters}
        skipped: list of skipped IDs (no log file found)
    """
    log_dir = pathlib.Path(log_dir)
    cluster_molecules = []
    cluster_counts = {}
    skipped = []

    for mol in molecules:
        pid = mol.CycPeptMPDB_ID
        source = source_map.get(pid)
        if source is None:
            skipped.append(pid)
            continue

        log_path = log_dir / f"{source}_{pid}_H2O.log"
        if not log_path.exists():
            skipped.append(pid)
            continue

        middle_times = parse_cluster_log(log_path)
        if not middle_times:
            skipped.append(pid)
            continue

        # Convert times to 0-based conformer indices
        frame_indices = []
        for t in middle_times:
            frame_1based = time_ns_to_frame(t)
            frame_0based = frame_1based - 1
            if 0 <= frame_0based < mol.n_conformers:
                frame_indices.append(frame_0based)

        if len(frame_indices) < 2:
            skipped.append(pid)
            continue

        cluster_confs = [mol.conformers[i] for i in frame_indices]
        cluster_molecules.append(
            MolItem(
                node_feat=mol.node_feat,
                adj=mol.adj,
                bond_types=mol.bond_types,
                conformers=cluster_confs,
                label=mol.y,
                label_cls=mol.y_cls,
                CycPeptMPDB_ID=mol.CycPeptMPDB_ID,
            )
        )
        cluster_counts[pid] = len(frame_indices)

    return cluster_molecules, cluster_counts, skipped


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


def analyze_one_split(all_conf_mols, cluster_mols, config, d_atom, ckpt_path, device):
    """Load checkpoint, extract features for both all-conformer and cluster-middle sets."""
    module = CycloFormerModule.from_config(config, d_atom, device, 0)
    ckpt = torch.load(ckpt_path, map_location=device)
    module.model.load_state_dict(ckpt["state_dict"])
    module.model.to(device)

    all_features = extract_per_conformer_features(all_conf_mols, module, device)
    all_intra_mean, all_intra_std = measure_intra_peptide_similarity(all_features)
    all_inter_mean, all_inter_std = measure_inter_peptide_similarity(all_features)

    cluster_features = extract_per_conformer_features(cluster_mols, module, device)
    cl_intra_mean, cl_intra_std = measure_intra_peptide_similarity(cluster_features)
    cl_inter_mean, cl_inter_std = measure_inter_peptide_similarity(cluster_features)

    del module
    torch.cuda.empty_cache()

    return {
        "all_intra": (all_intra_mean, all_intra_std),
        "all_inter": (all_inter_mean, all_inter_std),
        "cluster_intra": (cl_intra_mean, cl_intra_std),
        "cluster_inter": (cl_inter_mean, cl_inter_std),
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Feature diversity with cluster-representative conformers")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--hash", type=str, required=True)
    parser.add_argument("--n_peptides", type=int, required=True)
    parser.add_argument("--log_dir", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    molecules, d_atom, source_map = load_all_conformer_molecules(config)

    # Build cluster-middle molecules for all peptides first
    cluster_molecules, cluster_counts, skipped = build_cluster_middle_molecules(
        molecules, source_map, args.log_dir
    )
    logging.info(f"Cluster middles built for {len(cluster_molecules)} peptides, {len(skipped)} skipped")

    if cluster_counts:
        counts = list(cluster_counts.values())
        logging.info(
            f"Clusters per peptide: mean={np.mean(counts):.1f} ± {np.std(counts):.1f}, "
            f"min={min(counts)}, max={max(counts)}"
        )

    # Stratified subsample — only use peptides that have cluster data
    cluster_pids = {m.CycPeptMPDB_ID for m in cluster_molecules}
    eligible_all = [m for m in molecules if m.CycPeptMPDB_ID in cluster_pids]

    n_per_group = args.n_peptides // 2
    all_conf_sub = stratified_subsample(eligible_all, n_per_group, seed=42)
    sub_pids = {m.CycPeptMPDB_ID for m in all_conf_sub}
    cluster_sub = [m for m in cluster_molecules if m.CycPeptMPDB_ID in sub_pids]

    # Sort both lists by ID for consistency
    all_conf_sub.sort(key=lambda m: m.CycPeptMPDB_ID)
    cluster_sub.sort(key=lambda m: m.CycPeptMPDB_ID)

    sub_counts = [cluster_counts[m.CycPeptMPDB_ID] for m in cluster_sub]
    logging.info(
        f"Subsampled {len(all_conf_sub)} peptides, "
        f"cluster middles per peptide: {np.mean(sub_counts):.1f} ± {np.std(sub_counts):.1f}"
    )

    run_dir = pathlib.Path(args.run_dir)
    all_split_results = []

    for split_idx in range(10):
        split_tag = f"split{split_idx}"
        ckpt_path = run_dir / f"run_{args.hash}_{split_tag}" / "best_epoch_ckpt.pth"
        if not ckpt_path.exists():
            logging.error(f"Checkpoint not found: {ckpt_path}, skipping")
            continue

        logging.info(f"Analyzing {split_tag} ...")
        result = analyze_one_split(all_conf_sub, cluster_sub, config, d_atom, ckpt_path, device)
        all_split_results.append(result)

    # Print per-split table
    n_splits = len(all_split_results)
    print(f"\n{'='*100}")
    print(f"Cluster-representative conformer diversity ({n_splits} splits, hash: {args.hash})")
    print(f"Peptides: {len(all_conf_sub)}, All conformers: {all_conf_sub[0].n_conformers}, "
          f"Cluster middles: {np.mean(sub_counts):.1f} ± {np.std(sub_counts):.1f}")
    print(f"{'='*100}")

    header = f"{'Split':<8} | {'All intra':>12} | {'Clust intra':>12} | {'All inter':>12} | {'Clust inter':>12}"
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)
    for i, r in enumerate(all_split_results):
        print(
            f"split{i:<3} | "
            f"{r['all_intra'][0]:>12.4f} | "
            f"{r['cluster_intra'][0]:>12.4f} | "
            f"{r['all_inter'][0]:>12.4f} | "
            f"{r['cluster_inter'][0]:>12.4f}"
        )
    print(sep)

    # Aggregate
    print(f"\nAggregate (mean ± std across {n_splits} splits):")
    print(f"{'':>20} | {'Intra-peptide':>18} | {'Inter-peptide':>18}")
    print("-" * 62)
    for key, label in [("all", "All 100 conf"), ("cluster", "Cluster middles")]:
        intra = [r[f"{key}_intra"][0] for r in all_split_results]
        inter = [r[f"{key}_inter"][0] for r in all_split_results]
        print(f"{label:<20} | {np.mean(intra):>7.4f} ± {np.std(intra):<7.4f} | {np.mean(inter):>7.4f} ± {np.std(inter):<7.4f}")


if __name__ == "__main__":
    main()
