#!/usr/bin/env bash
# Pair-graph siamese-F regression at hf=128 on Kelly-only across 10
# strat_splits using fair-sweep hp (ep=500, pat=100, bs=50, max_lr=1e-3,
# final_lr=1e-4, no grad clip, swap_aug, balance_by_zone). Matches the
# chemprop fair-sweep hp so the two methods share a single training budget.
#
# Per split, generates a temp copy of
# config/matched_molecular_pair_graph_kelly_fair_hf128.yaml with:
#   data.split_k          = k
#   paths.experiments_dir = experiments/mmp_graph_kelly_fair_hf128/split<k>
#
# Output: experiments/mmp_graph_kelly_fair_hf128/split<k>/run_<n>/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
TEMPLATE_CFG="$REPO_ROOT/config/matched_molecular_pair_graph_kelly_fair_hf128.yaml"
OUT_BASE="$REPO_ROOT/experiments/mmp_graph_kelly_fair_hf128"
EXPERIMENTS_DIR_REL="experiments/mmp_graph_kelly_fair_hf128"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

echo "===== pair-graph Kelly fair-sweep (hf=128) multi-split run started: $(date -Is) ====="

for k in $(seq 0 9); do
    OUT="$OUT_BASE/split${k}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] split $k: output dir exists; skipping"
        continue
    fi
    mkdir -p "$OUT"

    TMP_CFG=$(mktemp -t "mmp_graph_fair_hf128_split${k}_XXXXXX.yaml")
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
echo "===== pair-graph Kelly fair-sweep (hf=128) multi-split run finished: $(date -Is) ====="
