#!/usr/bin/env bash
# Train the matched-molecular-pair-graph siamese-F model across all 10
# Kelly folds (kelly_split_0 .. kelly_split_9).
#
# For each fold k, generates a temp copy of
# config/matched_molecular_pair_graph.yaml with:
#   data.fold_k             = k
#   paths.experiments_dir   = experiments/mmp_graph/fold<k>
# and invokes scripts/main_train_matched_molecular_pair_graph.py.
#
# Resume-safe: a fold whose output dir already exists and is non-empty
# is skipped. To force re-training a fold, `rm -rf
# experiments/mmp_graph/fold<k>` first.
#
# Run in the chemprop conda env. Wall-time estimate: ~15 min/fold at
# 3 s/epoch with early stopping in the 200-300 epoch range; ~2.5 h total.
#
# Launch detached for a full multi-fold sweep:
#   nohup bash scripts/train_pair_graph_all_folds.sh \
#       > experiments/mmp_graph/all_folds_run.log 2>&1 &
#   disown

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
TEMPLATE_CFG="$REPO_ROOT/config/matched_molecular_pair_graph.yaml"
OUT_BASE="$REPO_ROOT/experiments/mmp_graph"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

echo "===== pair-graph multi-fold run started: $(date -Is) ====="

for k in {0..9}; do
    OUT="$OUT_BASE/fold${k}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] fold $k: $OUT exists and is non-empty; skipping"
        continue
    fi
    mkdir -p "$OUT"

    # Per-fold config: only fold_k and experiments_dir change; everything
    # else inherited from the template (encoder, head, training schedule,
    # paths.split_csv, paths.graph_pkl).
    TMP_CFG=$(mktemp -t "mmp_graph_fold${k}_XXXXXX.yaml")
    sed -E \
        -e "s|^( *fold_k:).*$|\1 ${k}|" \
        -e "s|^( *experiments_dir:).*$|\1 experiments/mmp_graph/fold${k}|" \
        "$TEMPLATE_CFG" > "$TMP_CFG"

    echo
    echo "===== [$(date -Is)] fold $k =====  output: $OUT  cfg: $TMP_CFG"
    python "$REPO_ROOT/scripts/main_train_matched_molecular_pair_graph.py" \
        --config "$TMP_CFG" < /dev/null

    rm -f "$TMP_CFG"
    echo "[$(date -Is)] fold $k finished"
done

echo
echo "===== pair-graph multi-fold run finished: $(date -Is) ====="
