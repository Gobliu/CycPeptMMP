#!/usr/bin/env bash
# Pair-graph siamese-F regression with the AttentiveFP per-peptide encoder
# on the multi-source pool with the noclip training-pair filter, across 10
# strat splits. Backbone counterpart to the chemprop2d noclip 10-split run
# (train_pair_graph_multisource_nodeuniform_cutoff3_noclip_all_splits.sh).
#
# Diffs from the chemprop2d noclip runner:
#   - template config -> attentivefp variant
#   - output dir -> mmp_graph_multisource_attentivefp_nodeuniform_cutoff3_noclip
#   - conda env  -> ensemformer (PyG + ogb; no chemprop)
#
# Output: experiments/mmp_graph_multisource_attentivefp_nodeuniform_cutoff3_noclip/split<k>/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
TEMPLATE_CFG="$REPO_ROOT/config/matched_molecular_pair_graph_multisource_attentivefp_nodeuniform_cutoff3_noclip.yaml"
OUT_BASE="$REPO_ROOT/experiments/mmp_graph_multisource_attentivefp_nodeuniform_cutoff3_noclip"
EXPERIMENTS_DIR_REL="experiments/mmp_graph_multisource_attentivefp_nodeuniform_cutoff3_noclip"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate ensemformer  # AttentiveFP backbone (PyG)

echo "===== pg multisource attentivefp cutoff=3 NOCLIP (10-split) started: $(date -Is) ====="
for k in $(seq 0 9); do
    OUT="$OUT_BASE/split${k}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] split $k: skipping"; continue
    fi
    mkdir -p "$OUT"
    TMP_CFG=$(mktemp -t "pg_multisource_attentivefp_noclip_split${k}_XXXXXX.yaml")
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
echo "===== pg multisource attentivefp cutoff=3 NOCLIP finished: $(date -Is) ====="
