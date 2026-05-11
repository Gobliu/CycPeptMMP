#!/usr/bin/env bash
# Pair-graph siamese-F regression with AttentiveFP backbone on Kelly-only
# across 10 strat splits. Same training-budget hp as the chemprop2d-backbone
# fair-sweep ep=2000 (matched_molecular_pair_graph_kelly_fair_hf128_ep2000),
# so AttentiveFP vs chemprop2d as the per-peptide encoder is hp-fair.
#
# Run env: ensemformer (PyG + ogb; no chemprop).
#
# Output: experiments/mmp_graph_kelly_attentivefp/split<k>/run_<n>/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
TEMPLATE_CFG="$REPO_ROOT/config/matched_molecular_pair_graph_kelly_attentivefp.yaml"
OUT_BASE="$REPO_ROOT/experiments/mmp_graph_kelly_attentivefp"
EXPERIMENTS_DIR_REL="experiments/mmp_graph_kelly_attentivefp"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate ensemformer

echo "===== pair-graph AttentiveFP-backbone Kelly 10-split run started: $(date -Is) ====="
echo "PID=$$  PPID=$PPID"

for k in $(seq 0 9); do
    OUT="$OUT_BASE/split${k}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] split $k: output dir exists; skipping"
        continue
    fi
    mkdir -p "$OUT"

    TMP_CFG=$(mktemp -t "mmp_graph_attentivefp_split${k}_XXXXXX.yaml")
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
echo "===== pair-graph AttentiveFP-backbone Kelly 10-split run finished: $(date -Is) ====="
