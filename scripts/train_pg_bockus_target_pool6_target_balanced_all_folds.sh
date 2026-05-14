#!/usr/bin/env bash
# Bockus-target R3: pg pool6 with node_balanced_uniform sampler.
set -euo pipefail
REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
TEMPLATE_CFG="$REPO_ROOT/config/matched_molecular_pair_graph_bockus_target_pool6_target_balanced.yaml"
OUT_BASE="$REPO_ROOT/experiments/pg_bockus_target_pool6_target_balanced_fair_hf128_ep500"
EXPERIMENTS_DIR_REL="experiments/pg_bockus_target_pool6_target_balanced_fair_hf128_ep500"
mkdir -p "$OUT_BASE"
source /home/liuw/miniforge3/etc/profile.d/conda.sh && conda activate chemprop

echo "===== pg Bockus-target pool6 (R3) started: $(date -Is) ====="
for k in $(seq 0 9); do
    OUT="$OUT_BASE/fold${k}"
    [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && { echo "fold $k: skip"; continue; }
    mkdir -p "$OUT"
    TMP_CFG=$(mktemp -t "pg_bockus_pool6_fold${k}_XXXXXX.yaml")
    sed -E \
        -e "s|^( *split_k:).*$|\1 ${k}|" \
        -e "s|^( *experiments_dir:).*$|\1 ${EXPERIMENTS_DIR_REL}/fold${k}|" \
        "$TEMPLATE_CFG" > "$TMP_CFG"
    echo "===== [$(date -Is)] fold $k =====  cfg: $TMP_CFG"
    python "$REPO_ROOT/scripts/main_train_matched_molecular_pair_graph.py" \
        --config "$TMP_CFG" < /dev/null
    rm -f "$TMP_CFG"
    echo "[$(date -Is)] fold $k finished"
done
echo "===== finished: $(date -Is) ====="
