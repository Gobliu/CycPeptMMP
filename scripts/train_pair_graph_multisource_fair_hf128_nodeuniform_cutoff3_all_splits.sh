#!/usr/bin/env bash
# Pair-graph siamese-F regression at hf=128 on multi-source CycPeptMPDB-4D
# across 10 strat_splits, fair-sweep ep=500 / pat=100 hp, with:
#   - uniform pair_dist_cutoff=3 across all 5 sources (no per-source
#     tightening — degree imbalance is corrected by the sampler instead);
#   - training.sampler=node_uniform — per-peptide-uniform edge draw,
#     equalises backbone exposure across peptides regardless of source-
#     degree imbalance.
#
# Output: experiments/mmp_graph_multisource_fair_hf128_nodeuniform_cutoff3/split<k>/run_<n>/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
TEMPLATE_CFG="$REPO_ROOT/config/matched_molecular_pair_graph_multisource_fair_hf128_nodeuniform_cutoff3.yaml"
OUT_BASE="$REPO_ROOT/experiments/mmp_graph_multisource_fair_hf128_nodeuniform_cutoff3"
EXPERIMENTS_DIR_REL="experiments/mmp_graph_multisource_fair_hf128_nodeuniform_cutoff3"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

echo "===== pair-graph multi-source fair-sweep ep=500 nodeuniform cutoff=3 (hf=128) started: $(date -Is) ====="
echo "PID=$$  PPID=$PPID"

for k in $(seq 0 9); do
    OUT="$OUT_BASE/split${k}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] split $k: output dir exists; skipping"
        continue
    fi
    mkdir -p "$OUT"

    TMP_CFG=$(mktemp -t "mmp_graph_ms_nu_co3_split${k}_XXXXXX.yaml")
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
echo "===== pair-graph multi-source fair-sweep ep=500 nodeuniform cutoff=3 (hf=128) finished: $(date -Is) ====="
