#!/usr/bin/env bash
# OLD optimal chemprop CLI baseline hp (hf=300, 2000 epochs, patience 200,
# bs=50, default Adam, no grad-clip) BUT swap kelly_split_<k> -> strat_split_<k>.
#
# Isolates the split-column effect: OLD baseline got R2_test F1 ≈ 0.687
# under kelly_split_<k>; if F1 stays ~0.687 with strat_split_<k>, then split
# definition doesn't matter and the matched-hp hf=300 (F1 ≈ 0.556) gap of
# ~0.13 was driven entirely by training schedule (2000 vs 500 epochs,
# bs=50 vs 128, default Adam vs classifier-LR + grad-clip).
#
# Output: experiments/chemprop_baseline_kelly_strat_split/split<i>/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
DATA_CSV="/home/liuw/GitHub/Data/CycPeptMPDB_4D/kelly_canonical.csv"
OUT_BASE="$REPO_ROOT/experiments/chemprop_baseline_kelly_old_match_hf300"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

EPOCHS=2000
PATIENCE=200
BATCH_SIZE=50
SEED=42

echo "===== chemprop OLD-hp + strat_split started: $(date -Is) ====="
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
        --metrics rmse mae r2 \
        --tracking-metric mae \
        --pytorch-seed "$SEED" \
        --data-seed "$SEED"
    echo "[$(date -Is)] split $i finished"
done

echo
echo "===== chemprop OLD-hp + strat_split finished: $(date -Is) ====="
