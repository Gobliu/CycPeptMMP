"""Dry run: load model + data, run a few batches, report time/memory."""

import time
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parent.parent


def main():
    config_path = REPO / "config" / "se3t_standalone.yaml"
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # ---- dataset ----
    from src.mol_loader import MolLoader, get_conformer_selection_kwargs

    dm = MolLoader(
        csv_path=cfg["paths"]["csv_path"],
        cache_file=cfg["paths"]["cache_file"],
        env=cfg["data"]["env"],
        **get_conformer_selection_kwargs(cfg["data"]),
        rep_frame_only=cfg["data"]["rep_frame_only"],
        split=cfg["data"]["split"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
    )
    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()
    n_train = len(dm.ds_train)
    n_val = len(dm.ds_val)
    n_batches = len(train_loader)
    print(f"Train samples: {n_train}  |  Val samples: {n_val}  |  Train batches: {n_batches}")

    # ---- model ----
    from src.networks.cycloformer_model import CycloFormerModule

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_module = CycloFormerModule.from_config(cfg, d_atom=dm.d_atom, device=device, local_rank=0)
    model_module.model.to(device)

    param_count = sum(p.numel() for p in model_module.model.parameters())
    print(f"Parameters: {param_count:,}")

    optimizer = torch.optim.AdamW(
        model_module.model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    loss_fn = torch.nn.L1Loss()

    # ---- warmup + measure ----
    torch.cuda.reset_peak_memory_stats(device)
    import psutil, os

    process = psutil.Process(os.getpid())
    ram_before = process.memory_info().rss / 1024**3

    model_module.model.train()
    batch_times = []
    for i, batch in enumerate(train_loader):
        t0 = time.perf_counter()

        gpu_batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        y = gpu_batch["target"]

        optimizer.zero_grad()
        pred = model_module.model(gpu_batch)["pred"]
        loss = loss_fn(pred.squeeze(), y)
        loss.backward()
        optimizer.step()

        dt = time.perf_counter() - t0
        batch_times.append(dt)

        gpu_mem = torch.cuda.max_memory_allocated(device) / 1024**3
        print(f"  batch {i+1}/{n_batches}  loss={loss.item():.4f}  time={dt:.2f}s  peak_gpu={gpu_mem:.2f} GB")

        if i >= 4:  # 5 batches is enough
            break

    ram_after = process.memory_info().rss / 1024**3
    gpu_peak = torch.cuda.max_memory_allocated(device) / 1024**3

    avg_time = sum(batch_times[1:]) / len(batch_times[1:])  # skip first (warmup)
    epoch_est = avg_time * n_batches
    total_est_hrs = epoch_est * cfg["training"]["epochs"] / 3600

    print("\n=== Resource Summary ===")
    print(f"GPU peak memory:   {gpu_peak:.2f} GB  (of 32 GB)")
    print(f"RAM usage:         {ram_after:.1f} GB  (delta {ram_after - ram_before:+.1f} GB)")
    print(f"Avg batch time:    {avg_time:.2f} s  (excluding warmup)")
    print(f"Est. per epoch:    {epoch_est:.0f} s  ({epoch_est/60:.1f} min)")
    print(f"Est. {cfg['training']['epochs']} epochs:  {total_est_hrs:.1f} h  (before early stopping)")


if __name__ == "__main__":
    main()
