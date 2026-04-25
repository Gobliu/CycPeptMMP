"""Benchmark a backbone on the thumbnail dataset.

Runs a few forward+backward passes on 10 molecules, reports wall time,
peak GPU memory, and system RAM usage.

Usage:
    python scripts/bench_backbone.py --backbone dimenet --batch_size 4
    python scripts/bench_backbone.py --backbone painn --batch_size 8
"""

import argparse
import pathlib
import sys
import time

import psutil
import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.mol_dataset import MolItem, conformer_collate_fn
from src.mol_loader import MolLoader


def load_thumb_molecules(cache_path, env, n_conformers):
    """Load thumbnail molecules from cache."""
    data = torch.load(str(cache_path), weights_only=False)
    raw_molecules = data["molecules"]
    d_atom = data["d_atom"]
    cache_envs = data["envs"]

    loader_dummy = MolLoader.__new__(MolLoader)
    loader_dummy.LABEL_MIN = MolLoader.LABEL_MIN
    loader_dummy.LABEL_MAX = MolLoader.LABEL_MAX
    loader_dummy._rep_frame_only = False
    loader_dummy._n_conformers = n_conformers
    loader_dummy._envs = env

    molecules = []
    for m in raw_molecules:
        rep_frame_idxs = m.get("rep_frame_idxs")
        confs, _ = loader_dummy._select_env_conformers(
            m["envs"], env, rep_frame_idxs
        )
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
    return molecules, d_atom


def build_backbone(backbone_type, d_atom, device):
    """Build backbone and return (model, encode_fn)."""
    if backbone_type == "dimenet":
        from src.networks.dimenet_backbone import DimeNetPPBackbone
        model = DimeNetPPBackbone(
            d_atom=d_atom, hidden_channels=128, out_channels=128,
            num_blocks=1, int_emb_size=64, basis_emb_size=8,
            out_emb_channels=128, num_spherical=7, num_radial=6,
            cutoff=5.0, max_num_neighbors=32, num_output_layers=1,
        )
    elif backbone_type == "painn":
        from src.networks.painn_backbone import PaiNNBackbone
        model = PaiNNBackbone(
            d_atom=d_atom, hidden_nf=128, n_layers=3,
            n_rbf=20, cutoff=5.0,
        )
    elif backbone_type == "gemnet":
        from src.networks.gemnet_backbone import GemNetTBackbone
        model = GemNetTBackbone(
            d_atom=d_atom, emb_size_atom=128, num_blocks=4,
            cutoff=5.0, max_neighbors=50,
        )
    else:
        raise ValueError(f"Unknown backbone: {backbone_type}")

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Backbone: {backbone_type}, params: {n_params:,}")
    return model


def run_bench(model, backbone_type, molecules, batch_size, n_conformers, device):
    """Run forward+backward passes and collect timing/memory stats."""
    # Build batches
    batches = []
    for i in range(0, len(molecules), batch_size):
        batch_mols = molecules[i:i + batch_size]
        batch = conformer_collate_fn(batch_mols)
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)
        batches.append(batch)

    # Warmup
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()

    # Forward+backward timing
    times = []
    for batch in batches:
        node_feat = batch["node_feat"]
        coords = batch["coords"]
        atom_mask = batch["atom_mask"]
        B, N_conf, N_atoms, F = node_feat.shape

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        h_flat = node_feat.view(B * N_conf * N_atoms, F)
        x_flat = coords.view(B * N_conf * N_atoms, 3)

        if backbone_type in ("dimenet", "gemnet"):
            # Build batch index, strip padding
            graph_id = torch.arange(B * N_conf, device=device)
            batch_idx = graph_id.repeat_interleave(N_atoms)
            node_valid = atom_mask.unsqueeze(1).expand(-1, N_conf, -1).reshape(B * N_conf * N_atoms)
            valid_indices = node_valid.nonzero(as_tuple=True)[0]
            h_valid = h_flat[valid_indices]
            x_valid = x_flat[valid_indices]
            batch_valid = batch_idx[valid_indices]
            out = model(h_valid, x_valid, batch=batch_valid)
        else:
            # PaiNN: uses edges from adjacency
            edges_i = batch["edges"][0]
            edges_j = batch["edges"][1]
            out = model(h_flat, x_flat, [edges_i, edges_j])

        loss = out.sum()
        loss.backward()

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append(t1 - t0)

    peak_gpu_mb = torch.cuda.max_memory_allocated(device) / 1024**2
    ram_mb = psutil.Process().memory_info().rss / 1024**2

    return times, peak_gpu_mb, ram_mb


def main():
    parser = argparse.ArgumentParser(description="Benchmark backbone")
    parser.add_argument("--backbone", type=str, required=True,
                        choices=["dimenet", "painn", "gemnet"])
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--n_conformers", type=int, default=50)
    args = parser.parse_args()

    cache_path = _REPO_ROOT / "data" / "thumb_hexane+water_noH.pt"
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    molecules, d_atom = load_thumb_molecules(
        cache_path, env=["hexane"], n_conformers=args.n_conformers,
    )
    print(f"Loaded {len(molecules)} molecules, "
          f"{molecules[0].n_conformers} conformers each, "
          f"batch_size={args.batch_size}")

    model = build_backbone(args.backbone, d_atom, device)
    times, peak_gpu_mb, ram_mb = run_bench(
        model, args.backbone, molecules, args.batch_size,
        args.n_conformers, device,
    )

    print(f"\n{'='*50}")
    print(f"Backbone:       {args.backbone}")
    print(f"Batch size:     {args.batch_size}")
    print(f"Conformers:     {args.n_conformers}")
    print(f"Batches:        {len(times)}")
    print(f"Time/batch:     {sum(times)/len(times):.2f}s  (total: {sum(times):.2f}s)")
    print(f"Peak GPU mem:   {peak_gpu_mb:.0f} MB")
    print(f"System RAM:     {ram_mb:.0f} MB")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
