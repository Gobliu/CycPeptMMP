#!/bin/bash
# PaiNN cutoff/RBF sweep on split 0 — run sequentially on GPU 0
# Usage: nohup bash scripts/run_painn_sweep.sh > logs/painn_sweep.log 2>&1 &
# cutoff5 already completed (MAE 0.198, r=0.672), running remaining 3

source ~/miniforge3/etc/profile.d/conda.sh
conda activate ensemformer

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

echo "=== PaiNN sweep (remaining) started at $(date) ==="

for config in \
    /tmp/painn_cutoff8_rbf32.yaml \
    /tmp/painn_cutoff10_rbf40.yaml \
    /tmp/painn_cutoff12_rbf64.yaml; do
    name=$(basename "$config" .yaml)
    echo ""
    echo "=== Running $name at $(date) ==="
    CUDA_VISIBLE_DEVICES=0 python scripts/main_train.py --config "$config"
    echo "=== Finished $name at $(date) ==="
done

echo ""
echo "=== All runs completed at $(date) ==="
