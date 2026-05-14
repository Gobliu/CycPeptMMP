#!/usr/bin/env bash
# Bockus-target R2: chemprop pool6 with 50/50 Bockus/others balanced (rep ~75x).
set -euo pipefail
REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
CSV_BASE="/home/liuw/GitHub/Data/CycPeptMPDB_4D/length6_bockus_target_pool6_balanced50_perfold"
OUT_BASE="$REPO_ROOT/experiments/chemprop_bockus_target_pool6_balanced50_fair_hf128_ep2000"
mkdir -p "$OUT_BASE"
source /home/liuw/miniforge3/etc/profile.d/conda.sh && conda activate chemprop
EPOCHS=2000; PATIENCE=200; BATCH_SIZE=50; SEED=42
echo "===== chemprop Bockus-target pool6 balanced50 (R2) started: $(date -Is) ====="
for i in {0..9}; do
    OUT="$OUT_BASE/fold${i}"
    [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && { echo "fold $i: skip"; continue; }
    mkdir -p "$OUT"
    chemprop train -i "$CSV_BASE/fold${i}.csv" -s SMILES --target-columns PAMPA_norm \
        --splits-column "bockus_fold_${i}" -t regression --loss mse \
        --message-hidden-dim 128 --depth 3 --dropout 0.0 --aggregation norm \
        -o "$OUT" --epochs "$EPOCHS" --patience "$PATIENCE" -b "$BATCH_SIZE" \
        --warmup-epochs 2 --init-lr 1.0e-4 --max-lr 1.0e-3 --final-lr 1.0e-4 \
        --metrics rmse mae r2 --tracking-metric mae \
        --pytorch-seed "$SEED" --data-seed "$SEED"
    echo "[$(date -Is)] fold $i finished"
done
echo "===== finished: $(date -Is) ====="
