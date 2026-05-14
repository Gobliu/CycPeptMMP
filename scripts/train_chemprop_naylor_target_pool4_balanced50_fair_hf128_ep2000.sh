#!/usr/bin/env bash
# Naylor-target experiment Round 2: chemprop single-peptide on the
# length-6 4-source pool with 50/50 Naylor/others balanced sampling.
# Balancing implemented by row replication: each Naylor train row is
# replicated 40-41x to match the non-Naylor train count, giving
# ~49.9% Naylor per uniformly-sampled batch.
#
# Per-fold CSVs in
#   data/CycPeptMPDB_4D/length6_naylor_target_pool4_balanced50_perfold/fold{k}.csv
# Val/test peptides unchanged from Round 1 (naylor_fold_k columns).
#
# Output: experiments/chemprop_naylor_target_pool4_balanced50_fair_hf128_ep2000/fold<k>/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
CSV_BASE="/home/liuw/GitHub/Data/CycPeptMPDB_4D/length6_naylor_target_pool4_balanced50_perfold"
OUT_BASE="$REPO_ROOT/experiments/chemprop_naylor_target_pool4_balanced50_fair_hf128_ep2000"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

EPOCHS=2000
PATIENCE=200
BATCH_SIZE=50
SEED=42

echo "===== chemprop Naylor-target pool4 balanced50 (Round 2) started: $(date -Is) ====="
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
        -i "$CSV_BASE/fold${i}.csv" \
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
echo "===== chemprop Naylor-target pool4 balanced50 (Round 2) finished: $(date -Is) ====="
