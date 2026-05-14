#!/usr/bin/env bash
# Pair-graph chemprop2d multi-source with node_uniform sampler and noclip
# training pair filter (drops both-clipped + one-clipped pairs). Tests
# whether removing clipping-contaminated training supervision reduces
# pg's |Δy| under-prediction bias (especially on Wang).
#
# Same hp as the existing mmp_graph_multisource_fair_hf128_nodeuniform_cutoff3
# run, just with filtered PKLs.

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
TEMPLATE_CFG="$REPO_ROOT/config/matched_molecular_pair_graph_multisource_fair_hf128_nodeuniform_cutoff3_noclip.yaml"
OUT_BASE="$REPO_ROOT/experiments/mmp_graph_multisource_fair_hf128_nodeuniform_cutoff3_noclip"
EXPERIMENTS_DIR_REL="experiments/mmp_graph_multisource_fair_hf128_nodeuniform_cutoff3_noclip"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop  # chemprop2d backbone

echo "===== pg multisource node_uniform cutoff=3 NOCLIP (10-split) started: $(date -Is) ====="
for k in $(seq 0 9); do
    OUT="$OUT_BASE/split${k}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] split $k: skipping"; continue
    fi
    mkdir -p "$OUT"
    TMP_CFG=$(mktemp -t "pg_multisource_noclip_split${k}_XXXXXX.yaml")
    sed -E \
        -e "s|^( *split_k:).*$|\1 ${k}|" \
        -e "s|^( *experiments_dir:).*$|\1 ${EXPERIMENTS_DIR_REL}/split${k}|" \
        "$TEMPLATE_CFG" > "$TMP_CFG"
    echo "===== [$(date -Is)] split $k =====  cfg: $TMP_CFG"
    python "$REPO_ROOT/scripts/main_train_matched_molecular_pair_graph.py" \
        --config "$TMP_CFG" < /dev/null
    rm -f "$TMP_CFG"
    echo "[$(date -Is)] split $k finished"
done

echo
echo "===== pg multisource node_uniform cutoff=3 NOCLIP finished: $(date -Is) ====="
