#!/usr/bin/env bash
# Bockus-target R4: chemprop pool6 with 6-dim source one-hot.
set -euo pipefail
REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
DATA_CSV="/home/liuw/GitHub/Data/CycPeptMPDB_4D/length6_bockus_target_pool6_srcfeat.csv"
OUT_BASE="$REPO_ROOT/experiments/chemprop_bockus_target_pool6_srcfeat_fair_hf128_ep2000"
mkdir -p "$OUT_BASE"
source /home/liuw/miniforge3/etc/profile.d/conda.sh && conda activate chemprop
EPOCHS=2000; PATIENCE=200; BATCH_SIZE=50; SEED=42
echo "===== chemprop Bockus-target pool6 srcfeat (R4) started: $(date -Is) ====="
for i in {0..9}; do
    OUT="$OUT_BASE/fold${i}"
    [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && { echo "fold $i: skip"; continue; }
    mkdir -p "$OUT"
    chemprop train -i "$DATA_CSV" -s SMILES --target-columns PAMPA_norm \
        --descriptors-columns src_2020_Townsend src_2016_Furukawa src_2015_Wang src_2018_Naylor src_2022_Taechalertpaisarn src_2015_Bockus \
        --splits-column "bockus_fold_${i}" -t regression --loss mse \
        --message-hidden-dim 128 --depth 3 --dropout 0.0 --aggregation norm \
        -o "$OUT" --epochs "$EPOCHS" --patience "$PATIENCE" -b "$BATCH_SIZE" \
        --warmup-epochs 2 --init-lr 1.0e-4 --max-lr 1.0e-3 --final-lr 1.0e-4 \
        --metrics rmse mae r2 --tracking-metric mae \
        --pytorch-seed "$SEED" --data-seed "$SEED"
    echo "[$(date -Is)] fold $i finished"
done
echo "===== finished: $(date -Is) ====="
