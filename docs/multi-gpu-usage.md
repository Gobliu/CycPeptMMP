# Multi-GPU Training

This project supports Distributed Data Parallel (DDP) through `scripts/main_train.py`.

## Single GPU
```bash
python scripts/main_train.py --config config/default.yaml
```

## Multi-GPU (DDP via torchrun)
```bash
torchrun --nproc_per_node=2 scripts/main_train.py --config config/default.yaml
```

## Select Specific GPUs
```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/main_train.py --config config/default.yaml
```

## Notes
- `--config` is required in both single-GPU and DDP runs.
- The script initializes DDP automatically via `src.utils.init_distributed`.
- Effective global batch size scales with GPU count (`batch_size` per process).
- Checkpoints are saved under `experiments/<gnn_type>/run_<n>/`.
