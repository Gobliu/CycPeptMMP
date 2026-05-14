#!/usr/bin/env bash
# Chemprop CLI single-peptide regression on Naylor-only (n=54) at hf=128
# with ep=2000 / patience=200 (val MAE). Same fair-sweep hp as the
# Kelly-only ep=2000 baseline. 10 strat_split folds (43/5/6 train/val/test).
#
# Output: experiments/chemprop_baseline_naylor_only_fair_hf128_ep2000/split<k>/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
DATA_CSV="/home/liuw/GitHub/Data/CycPeptMPDB_4D/naylor_only.csv"
OUT_BASE="$REPO_ROOT/experiments/chemprop_baseline_naylor_only_fair_hf128_ep2000"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

EPOCHS=2000
PATIENCE=200
BATCH_SIZE=50
SEED=42

echo "===== chemprop Naylor-only regression baseline (fair-sweep ep=2000, hf=128) started: $(date -Is) ====="
echo "PID=$$  PPID=$PPID"
for i in {0..9}; do
    OUT="$OUT_BASE/split${i}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] split $i: output dir exists; skipping"
        continue
    fi
    mkdir -p "$OUT"
    echo
    echo "===== [$(date -Is)] split $i =====  output: $OUT"
    chemprop train \
        -i "$DATA_CSV" \
        -s SMILES \
        --target-columns PAMPA_norm \
        --splits-column "strat_split_${i}" \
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
    echo "[$(date -Is)] split $i finished"
done

echo
echo "===== chemprop Naylor-only regression baseline (fair-sweep ep=2000, hf=128) finished: $(date -Is) ====="
