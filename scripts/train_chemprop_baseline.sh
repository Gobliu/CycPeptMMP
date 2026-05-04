#!/usr/bin/env bash
# Single-peptide PAMPA regression baseline via chemprop's own CLI.
#
# Trains chemprop 2.2.3 on Kelly across all 10 connectivity-aware splits
# (kelly_split_0..kelly_split_9 in kelly_data_split.csv). The model is
# the standard chemprop pipeline: BondMessagePassing (D-MPNN) + mean
# aggregation + RegressionFFN, trained with MAE loss on PAMPA_norm. No
# pair structure, no swap aug, no siamese head — this is the
# direct-regression benchmark to compare against the matched-molecular-
# pair-graph siamese-F approach.
#
# Inputs:
#   - Kelly peptide table with kelly_split_<k> columns + SMILES + PAMPA_norm
#   - Same chemprop conda env (chemprop 2.2.3) as the main pair-graph run
#
# Hyperparameters intentionally match the pair-graph siamese-F encoder
# (encoder.{hidden_dim 300, depth 3, dropout 0.0, aggregation norm,
# batch_norm false}; loss MSE) so the only difference between this
# benchmark and the pair model is the pair structure itself, not the
# encoder. Training schedule (epochs 2000, patience 200, batch 50, seed
# 42) stays at the chemprop CLI's traditional values — chemprop is fast
# on Kelly so a big patience is cheap.
#
# Output: experiments/chemprop_baseline/split<i>/model_0/ — chemprop
# writes best.pt + test_predictions.csv per split automatically.
#
# Launch in background:
#   nohup bash scripts/train_chemprop_baseline.sh \
#       > experiments/chemprop_baseline/run.log 2>&1 &

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
DATA_CSV="/home/liuw/GitHub/Data/CycPeptMPDB_4D/kelly_data_split.csv"
OUT_BASE="$REPO_ROOT/experiments/chemprop_baseline"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

EPOCHS=2000
PATIENCE=200
BATCH_SIZE=50
SEED=42

echo "===== chemprop baseline run started: $(date -Is) ====="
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
        --splits-column "kelly_split_${i}" \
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
echo "===== chemprop baseline run finished: $(date -Is) ====="
