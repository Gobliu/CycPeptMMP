#!/usr/bin/env bash
# Single-peptide PAMPA regression baseline via chemprop's CLI -- MULTI-SOURCE.
#
# Trains chemprop 2.2.3 on the unified 5-source dataset
# (CycPeptMPDB-4D_postWuXi.csv, 5142 rows: Kelly + Townsend + Furukawa +
# Naylor + Wang) across all 10 stratified splits (strat_split_0..9).
# This is the direct-regression sibling of the unified pair-graph
# siamese-F model trained in scripts/train_pair_graph_all_splits.sh; it
# runs over the SAME splits and the SAME peptides so the per-pair MAE
# comparison after evaluation isolates "pair structure" vs
# "single-peptide regression".
#
# Encoder hp matched to the unified pair-graph siamese-F encoder
# (chemprop2d block in config/matched_molecular_pair_graph.yaml):
#   hidden_dim 128, depth 3, dropout 0, aggregation norm.
# Chemprop's default RegressionFFN (1-hidden-layer h=300 + ReLU) is
# kept as the per-peptide head -- it's the canonical chemprop pipeline.
#
# Training schedule (epochs 2000, patience 200, batch 50, seed 42)
# matches scripts/train_chemprop_baseline.sh -- chemprop is fast and
# the dataset is small enough that a big patience is cheap.
#
# Output: experiments/chemprop_baseline_multisource_hf128/split<i>/ --
# chemprop writes best.pt + test_predictions.csv per split automatically.
#
# Run env: chemprop (chemprop 2.2.3 + torch 2.11)
# Launch detached for the full sweep:
#   nohup bash scripts/train_chemprop_baseline_multisource.sh \
#       > experiments/chemprop_baseline_multisource_hf128/run.log 2>&1 &
#   disown

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
DATA_CSV="/home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D_postWuXi.csv"
OUT_BASE="$REPO_ROOT/experiments/chemprop_baseline_multisource_hf128"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

EPOCHS=2000
PATIENCE=200
BATCH_SIZE=50
SEED=42

echo "===== chemprop multi-source baseline run started: $(date -Is) ====="
echo "data:   $DATA_CSV"
echo "output: $OUT_BASE"
echo "encoder hp: hidden_dim=128 depth=3 dropout=0 aggregation=norm"
echo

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
        --loss mse \
        --message-hidden-dim 128 \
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
echo "===== chemprop multi-source baseline run finished: $(date -Is) ====="
