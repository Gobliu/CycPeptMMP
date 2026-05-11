#!/usr/bin/env bash
# Chemprop CLI single-peptide PAMPA regression baseline — Kelly only,
# matched to scripts/train_pair_graph_all_splits.sh's classifier sweep
# hyperparameters as closely as the chemprop CLI permits.
#
# Goal: a regression baseline whose only intentional difference from the
# pair-graph classifier (running in parallel, output dir
# experiments/mmp_graph_classifier_kelly/) is the training objective:
#   - chemprop here:  MSE on per-peptide PAMPA_norm
#   - pair classifier: BCE on Φ(Δ_meas / σ_Δ) for paired Δy
# At inference the chemprop output Δ_pred = pred(A) − pred(B) is converted
# to P(POS|A,B) via Φ(Δ_pred / 0.336) so both land in the same probability
# space for F1 / 3-class accuracy comparison.
#
# Hyperparameters matched: hf=128, depth=3, dropout=0, aggregation=norm,
# batch_size=128, epochs=500, patience=100, grad_clip=1.0, seed=42,
# strat_split_<k>. LR schedule approximates the classifier's cosine
# (1.4e-3 → ~0): warmup-epochs 2, init_lr 1e-4, max_lr 1.4e-3, final_lr 1e-7.
#
# Asymmetries that chemprop CLI does NOT expose (document in any paper
# comparison):
#   - optimizer: chemprop CLI uses Adam; the classifier uses AdamW.
#   - weight_decay: chemprop CLI has no flag; the classifier uses 1e-4.
#
# Output: experiments/chemprop_baseline_kelly_classifier_match/split<i>/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
DATA_CSV="/home/liuw/GitHub/Data/CycPeptMPDB_4D/kelly_canonical.csv"
OUT_BASE="$REPO_ROOT/experiments/chemprop_baseline_kelly_classifier_match_hf128"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

EPOCHS=500
PATIENCE=100
BATCH_SIZE=128
SEED=42

echo "===== chemprop Kelly-only regression baseline (classifier-matched) started: $(date -Is) ====="
echo "data:   $DATA_CSV"
echo "output: $OUT_BASE"

for i in {0..9}; do
    OUT="$OUT_BASE/split${i}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] split $i: output dir $OUT exists and is non-empty; skipping"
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
echo "===== chemprop Kelly-only regression baseline finished: $(date -Is) ====="
