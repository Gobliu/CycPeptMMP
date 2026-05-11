#!/usr/bin/env bash
# Chemprop CLI single-peptide regression on multi-source
# CycPeptMPDB-4D_postWuXi.csv (5142 peptides: Kelly + Wang + Naylor +
# Furukawa + Townsend) at hf=128 with fair-sweep ep=2000 hp identical
# to the Kelly-only fair-sweep ep=2000 run (bs=50, max_lr=1e-3,
# final_lr=1e-4, no grad clip, warmup=2, depth=3, dropout=0,
# aggregation=norm). 10 strat_split_k folds.
#
# Output: experiments/chemprop_baseline_multisource_fair_hf128_ep2000/split<k>/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
DATA_CSV="/home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D_postWuXi.csv"
OUT_BASE="$REPO_ROOT/experiments/chemprop_baseline_multisource_fair_hf128_ep2000"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

EPOCHS=2000
PATIENCE=200
BATCH_SIZE=50
SEED=42

echo "===== chemprop multi-source baseline (fair-sweep ep=2000, hf=128) started: $(date -Is) ====="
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
echo "===== chemprop multi-source baseline (fair-sweep ep=2000, hf=128) finished: $(date -Is) ====="
