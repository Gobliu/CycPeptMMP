#!/usr/bin/env bash
# Chemprop CLI single-peptide regression on Naylor-only (n=54), proper
# 10-fold CV stratified by PAMPA quartile (each peptide in test exactly
# once). Same fair-sweep hp as the Kelly-only ep=2000 baseline.
# Uses naylor_fold_k columns (not strat_split_k).
#
# Output: experiments/chemprop_baseline_naylor_only_fold10_fair_hf128_ep2000/fold<k>/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
DATA_CSV="/home/liuw/GitHub/Data/CycPeptMPDB_4D/naylor_only.csv"
OUT_BASE="$REPO_ROOT/experiments/chemprop_baseline_naylor_only_fold10_fair_hf128_ep2000"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

EPOCHS=2000
PATIENCE=200
BATCH_SIZE=50
SEED=42

echo "===== chemprop Naylor-only 10-fold CV baseline started: $(date -Is) ====="
echo "PID=$$  PPID=$PPID"
for i in {0..9}; do
    OUT="$OUT_BASE/fold${i}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] fold $i: output dir exists; skipping"
        continue
    fi
    mkdir -p "$OUT"
    echo
    echo "===== [$(date -Is)] fold $i =====  output: $OUT"
    chemprop train \
        -i "$DATA_CSV" \
        -s SMILES \
        --target-columns PAMPA_norm \
        --splits-column "naylor_fold_${i}" \
        -t regression \
        --loss mse \
        --message-hidden-dim 128 \
        --depth 3 \
        --dropout 0.0 \
        --aggregation norm \
        -o "$OUT" \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        -b "$BATCH_SIZE" \
        --warmup-epochs 2 \
        --init-lr 1.0e-4 \
        --max-lr 1.0e-3 \
        --final-lr 1.0e-4 \
        --metrics rmse mae r2 \
        --tracking-metric mae \
        --pytorch-seed "$SEED" \
        --data-seed "$SEED"
    echo "[$(date -Is)] fold $i finished"
done

echo
echo "===== chemprop Naylor-only 10-fold CV baseline finished: $(date -Is) ====="
