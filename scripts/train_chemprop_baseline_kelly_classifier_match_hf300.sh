#!/usr/bin/env bash
# Same as train_chemprop_baseline_kelly_classifier_match.sh but with
# encoder hidden_dim raised from 128 -> 300. Tests whether the chemprop CLI
# baseline at hf=300 (matching the OLD optimal baseline's encoder width)
# but otherwise classifier-matched hp (500 epochs, patience 100, bs 128,
# warmup-cosine LR 1.4e-3, grad-clip 1.0, strat_split_<k>) closes the gap
# to the OLD optimal baseline (hf=300, default Adam, 2000 epochs, bs 50,
# kelly_split_<k>) and to the matched-hp hf=128 baseline.
#
# Output: experiments/chemprop_baseline_kelly_classifier_match_hf300/split<i>/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
DATA_CSV="/home/liuw/GitHub/Data/CycPeptMPDB_4D/kelly_canonical.csv"
OUT_BASE="$REPO_ROOT/experiments/chemprop_baseline_kelly_classifier_match_hf300"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

EPOCHS=500
PATIENCE=100
BATCH_SIZE=128
SEED=42

echo "===== chemprop Kelly-only regression baseline (classifier-matched, hf=300) started: $(date -Is) ====="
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
        --message-hidden-dim 300 \
        --depth 3 \
        --dropout 0.0 \
        --aggregation norm \
        -o "$OUT" \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        -b "$BATCH_SIZE" \
        --grad-clip 1.0 \
        --warmup-epochs 2 \
        --init-lr 1.0e-4 \
        --max-lr 1.4e-3 \
        --final-lr 1.0e-7 \
        --metrics rmse mae r2 \
        --tracking-metric mae \
        --pytorch-seed "$SEED" \
        --data-seed "$SEED"
    echo "[$(date -Is)] split $i finished"
done

echo
echo "===== chemprop Kelly-only regression baseline (hf=300) finished: $(date -Is) ====="
