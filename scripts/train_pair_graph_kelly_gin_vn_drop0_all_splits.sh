#!/usr/bin/env bash
# Pair-graph siamese-F with GIN-VN backbone (dropout=0.0) on Kelly-only,
# across 10 strat splits. Ablation vs the OGB-default dropout=0.5 pair-
# graph GIN-VN sweep — isolates the architectural contribution from the
# regularization contribution.
#
# Run env: ensemformer (PyG + ogb; no chemprop).
#
# Output: experiments/mmp_graph_kelly_gin_vn_drop0/split<k>/run_<n>/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
TEMPLATE_CFG="$REPO_ROOT/config/matched_molecular_pair_graph_kelly_gin_vn_drop0.yaml"
OUT_BASE="$REPO_ROOT/experiments/mmp_graph_kelly_gin_vn_drop0"
EXPERIMENTS_DIR_REL="experiments/mmp_graph_kelly_gin_vn_drop0"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate ensemformer

echo "===== pair-graph GIN-VN-drop0 Kelly 10-split run started: $(date -Is) ====="
echo "PID=$$  PPID=$PPID"

for k in $(seq 0 9); do
    OUT="$OUT_BASE/split${k}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] split $k: output dir exists; skipping"
        continue
    fi
    mkdir -p "$OUT"

    TMP_CFG=$(mktemp -t "mmp_graph_gin_vn_drop0_split${k}_XXXXXX.yaml")
    sed -E \
        -e "s|^( *split_k:).*$|\1 ${k}|" \
        -e "s|^( *experiments_dir:).*$|\1 ${EXPERIMENTS_DIR_REL}/split${k}|" \
        "$TEMPLATE_CFG" > "$TMP_CFG"

    echo
    echo "===== [$(date -Is)] split $k =====  output: $OUT  cfg: $TMP_CFG"
    python "$REPO_ROOT/scripts/main_train_matched_molecular_pair_graph.py" \
        --config "$TMP_CFG" < /dev/null

    rm -f "$TMP_CFG"
    echo "[$(date -Is)] split $k finished"
done

echo
echo "===== pair-graph GIN-VN-drop0 Kelly 10-split run finished: $(date -Is) ====="
