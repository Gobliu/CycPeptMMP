#!/usr/bin/env bash
# Train chemprop 2.x on CycPeptMPDB-4D PAMPA across all 10 stratified splits.
#
# - Uses the chemprop conda env (chemprop 2.2.3).
# - Splits taken from columns strat_split_0 .. strat_split_9 (values
#   train/val/test) of the canonical CycPeptMPDB-4D.csv.
# - Architecture: chemprop defaults (depth=3, message_hidden_dim=300).
# - Training loss: MAE (matches the homemade DMPNN config and the test
#   metric reported in the per-split summaries).
# - Training duration: epochs 2000, patience 200, batch size 50.
# - Best checkpoint (best.pt) and test_predictions.csv are saved by chemprop
#   into each split<i>/model_0/ subdirectory automatically.
#
# Launch in background:
#   nohup bash scripts/train_chemprop_all_splits.sh \
#       > experiments/chemprop/baseline_repeat/run.log 2>&1 &

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
DATA_CSV="/home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv"
OUT_BASE="$REPO_ROOT/experiments/chemprop/baseline_repeat"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

EPOCHS=2000
PATIENCE=200
BATCH_SIZE=50
SEED=42

echo "===== chemprop multi-split run started: $(date -Is) ====="
for i in {0..9}; do
    OUT="$OUT_BASE/split${i}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] split $i: output dir $OUT already exists and is non-empty; skipping"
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
        --loss mae \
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
echo "===== chemprop multi-split run finished: $(date -Is) ====="
