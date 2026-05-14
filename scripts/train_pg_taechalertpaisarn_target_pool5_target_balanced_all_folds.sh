#!/usr/bin/env bash
# Taechalertpaisarn-target Round 3: pair-graph siamese-F on length-6
# 5-source pool with node_balanced_uniform sampler. 10 folds.

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
TEMPLATE_CFG="$REPO_ROOT/config/matched_molecular_pair_graph_taechalertpaisarn_target_pool5_target_balanced.yaml"
OUT_BASE="$REPO_ROOT/experiments/pg_taechalertpaisarn_target_pool5_target_balanced_fair_hf128_ep500"
EXPERIMENTS_DIR_REL="experiments/pg_taechalertpaisarn_target_pool5_target_balanced_fair_hf128_ep500"
mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop  # chemprop2d backbone needs chemprop env

echo "===== pg Tec-target pool5 node_balanced_uniform (Round 3) started: $(date -Is) ====="
for k in $(seq 0 9); do
    OUT="$OUT_BASE/fold${k}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] fold $k: skipping"; continue
    fi
    mkdir -p "$OUT"
    TMP_CFG=$(mktemp -t "pg_tec_pool5_fold${k}_XXXXXX.yaml")
    sed -E \
        -e "s|^( *split_k:).*$|\1 ${k}|" \
        -e "s|^( *experiments_dir:).*$|\1 ${EXPERIMENTS_DIR_REL}/fold${k}|" \
        "$TEMPLATE_CFG" > "$TMP_CFG"
    echo "===== [$(date -Is)] fold $k =====  output: $OUT  cfg: $TMP_CFG"
    python "$REPO_ROOT/scripts/main_train_matched_molecular_pair_graph.py" \
        --config "$TMP_CFG" < /dev/null
    rm -f "$TMP_CFG"
    echo "[$(date -Is)] fold $k finished"
done
echo "===== finished: $(date -Is) ====="
