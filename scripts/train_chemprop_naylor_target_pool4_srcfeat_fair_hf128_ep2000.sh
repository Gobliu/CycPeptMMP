#!/usr/bin/env bash
# Naylor-target experiment Round 4: chemprop single-peptide on length-6
# 4-source pool with 4-dim source-as-one-hot feature concatenated to the
# molecule fingerprint (after D-MPNN, before head). Vanilla uniform
# sampling (no balancing) — the ablation tests whether source-conditioning
# alone is enough to recover the Naylor-only floor, independent of any
# sampler tricks.
#
# Source feature columns (added in length6_naylor_target_pool4_srcfeat.csv):
#   src_2020_Townsend, src_2016_Furukawa, src_2015_Wang, src_2018_Naylor
#
# Output: experiments/chemprop_naylor_target_pool4_srcfeat_fair_hf128_ep2000/fold<k>/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
DATA_CSV="/home/liuw/GitHub/Data/CycPeptMPDB_4D/length6_naylor_target_pool4_srcfeat.csv"
OUT_BASE="$REPO_ROOT/experiments/chemprop_naylor_target_pool4_srcfeat_fair_hf128_ep2000"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

EPOCHS=2000
PATIENCE=200
BATCH_SIZE=50
SEED=42

echo "===== chemprop Naylor-target pool4 srcfeat (Round 4) started: $(date -Is) ====="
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
        --descriptors-columns src_2020_Townsend src_2016_Furukawa src_2015_Wang src_2018_Naylor \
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
echo "===== chemprop Naylor-target pool4 srcfeat (Round 4) finished: $(date -Is) ====="
