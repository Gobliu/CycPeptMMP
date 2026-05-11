#!/usr/bin/env bash
# Train the matched-molecular-pair-graph siamese-F model across all 10
# Kelly splits (kelly_split_0 .. kelly_split_9).
#
# For each split k, generates a temp copy of
# config/matched_molecular_pair_graph.yaml with:
#   data.split_k            = k
#   paths.experiments_dir   = experiments/mmp_graph/split<k>
# and invokes scripts/main_train_matched_molecular_pair_graph.py.
#
# Resume-safe: a split whose output dir already exists and is non-empty
# is skipped. To force re-training a split, `rm -rf
# experiments/mmp_graph/split<k>` first.
#
# Run in the env matching backbone.kind in the template config:
#   kind == chemprop2d -> conda activate chemprop
#   kind == painn3d    -> conda activate ensemformer
#
# Wall-time estimate: ~15 min/split at 3 s/epoch with early stopping in
# the 200-300 epoch range; ~2.5 h total for 10 splits.
#
# Launch detached for a full multi-split sweep:
#   nohup bash scripts/train_pair_graph_all_splits.sh \
#       > experiments/mmp_graph/all_splits_run.log 2>&1 &
#   disown

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
TEMPLATE_CFG="${TEMPLATE_CFG:-$REPO_ROOT/config/matched_molecular_pair_graph.yaml}"
OUT_BASE="${OUT_BASE:-$REPO_ROOT/experiments/mmp_graph}"
EXPERIMENTS_DIR_REL="${EXPERIMENTS_DIR_REL:-experiments/mmp_graph}"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
# Default to chemprop env; override via CONDA_ENV=ensemformer for painn3d runs.
conda activate "${CONDA_ENV:-chemprop}"

echo "===== pair-graph multi-split run started: $(date -Is) ====="
echo "conda env: ${CONDA_ENV:-chemprop}"

for k in $(seq "${START_K:-0}" 9); do
    OUT="$OUT_BASE/split${k}"
    # No resume-skip: the train script auto-versions the per-run subdir
    # ($OUT/run_<n>) and refuses to clobber an existing checkpoint, so each
    # invocation lands cleanly in a fresh run_<n> alongside any prior runs.
    mkdir -p "$OUT"

    # Per-split config: only split_k and experiments_dir change; everything
    # else inherited from the template (backbone, head, training schedule,
    # paths.split_csv, paths.graph_pkl, paths.cache_pt).
    TMP_CFG=$(mktemp -t "mmp_graph_split${k}_XXXXXX.yaml")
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
echo "===== pair-graph multi-split run finished: $(date -Is) ====="
