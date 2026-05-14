#!/usr/bin/env bash
# Taechalertpaisarn-target Round 0: chemprop single-peptide on
# Taechalertpaisarn-only (n=50 post-SUI-dedup), 10-fold CV stratified by
# PAMPA quartile.
#
# Output: experiments/chemprop_baseline_taechalertpaisarn_only_fold10_fair_hf128_ep2000/fold<k>/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
DATA_CSV="/home/liuw/GitHub/Data/CycPeptMPDB_4D/taechalertpaisarn_only.csv"
OUT_BASE="$REPO_ROOT/experiments/chemprop_baseline_taechalertpaisarn_only_fold10_fair_hf128_ep2000"
mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

EPOCHS=2000; PATIENCE=200; BATCH_SIZE=50; SEED=42

echo "===== chemprop Tec-only 10-fold CV (Round 0) started: $(date -Is) ====="
for i in {0..9}; do
    OUT="$OUT_BASE/fold${i}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] fold $i: skipping"; continue
    fi
    mkdir -p "$OUT"
    echo "===== [$(date -Is)] fold $i ====="
    chemprop train -i "$DATA_CSV" -s SMILES --target-columns PAMPA_norm \
        --splits-column "tec_fold_${i}" -t regression --loss mse \
        --message-hidden-dim 128 --depth 3 --dropout 0.0 --aggregation norm \
        -o "$OUT" --epochs "$EPOCHS" --patience "$PATIENCE" -b "$BATCH_SIZE" \
        --warmup-epochs 2 --init-lr 1.0e-4 --max-lr 1.0e-3 --final-lr 1.0e-4 \
        --metrics rmse mae r2 --tracking-metric mae \
        --pytorch-seed "$SEED" --data-seed "$SEED"
    echo "[$(date -Is)] fold $i finished"
done
echo "===== chemprop Tec-only finished: $(date -Is) ====="
