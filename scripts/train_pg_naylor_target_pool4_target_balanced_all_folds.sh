#!/usr/bin/env bash
# Naylor-target experiment Round 3 (target-balanced): pair-graph siamese-F
# (chemprop2d backbone) on length-6 4-source pool with node_balanced_uniform
# sampler. Half of each batch is sampled node-uniformly from Naylor
# peptides, half from non-Naylor — direct analog of cp pool4 balanced50.
# 10 folds, Naylor 10-fold CV.
#
# Output: experiments/pg_naylor_target_pool4_target_balanced_fair_hf128_ep500/fold<k>/run_0/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
TEMPLATE_CFG="$REPO_ROOT/config/matched_molecular_pair_graph_naylor_target_pool4_target_balanced.yaml"
OUT_BASE="$REPO_ROOT/experiments/pg_naylor_target_pool4_target_balanced_fair_hf128_ep500"
EXPERIMENTS_DIR_REL="experiments/pg_naylor_target_pool4_target_balanced_fair_hf128_ep500"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop  # chemprop2d backbone needs chemprop env

echo "===== pg Naylor-target pool4 node_balanced_uniform (Round 3 balanced) started: $(date -Is) ====="
echo "PID=$$  PPID=$PPID"

for k in $(seq 0 9); do
    OUT="$OUT_BASE/fold${k}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] fold $k: output dir exists; skipping"
        continue
    fi
    mkdir -p "$OUT"

    TMP_CFG=$(mktemp -t "pg_naylor_target_pool4_balanced_fold${k}_XXXXXX.yaml")
    sed -E \
        -e "s|^( *split_k:).*$|\1 ${k}|" \
        -e "s|^( *experiments_dir:).*$|\1 ${EXPERIMENTS_DIR_REL}/fold${k}|" \
        "$TEMPLATE_CFG" > "$TMP_CFG"

    echo
    echo "===== [$(date -Is)] fold $k =====  output: $OUT  cfg: $TMP_CFG"
    python "$REPO_ROOT/scripts/main_train_matched_molecular_pair_graph.py" \
        --config "$TMP_CFG" < /dev/null

    rm -f "$TMP_CFG"
    echo "[$(date -Is)] fold $k finished"
done

echo
echo "===== pg Naylor-target pool4 node_balanced_uniform (Round 3 balanced) finished: $(date -Is) ====="
