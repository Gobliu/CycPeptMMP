#!/usr/bin/env bash
# Naylor-target experiment Round 1: chemprop single-peptide on the
# length-6 4-source pool (Townsend-6mer 1041 + Furukawa 670 + Wang 62 +
# Naylor 54 = 1,827 peptides). Vanilla uniform sampling (no source
# balancing, no source feature). Same fair-sweep hp as Kelly-only ep=2000.
#
# Splits: naylor_fold_k columns (proper 10-fold CV on Naylor; all
# non-Naylor rows are forced to "train"). Each Naylor peptide in test
# exactly once across the 10 folds.
#
# Output: experiments/chemprop_naylor_target_pool4_vanilla_fair_hf128_ep2000/fold<k>/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
DATA_CSV="/home/liuw/GitHub/Data/CycPeptMPDB_4D/length6_naylor_target_pool4.csv"
OUT_BASE="$REPO_ROOT/experiments/chemprop_naylor_target_pool4_vanilla_fair_hf128_ep2000"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

EPOCHS=2000
PATIENCE=200
BATCH_SIZE=50
SEED=42

echo "===== chemprop Naylor-target pool4 vanilla (Round 1) started: $(date -Is) ====="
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
echo "===== chemprop Naylor-target pool4 vanilla (Round 1) finished: $(date -Is) ====="
