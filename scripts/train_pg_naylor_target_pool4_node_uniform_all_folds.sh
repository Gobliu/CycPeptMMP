#!/usr/bin/env bash
# Naylor-target experiment Round 3: pair-graph siamese-F (chemprop2d
# backbone) on length-6 4-source pool with node_uniform sampler. 10
# folds, Naylor 10-fold CV (each Naylor peptide in test exactly once),
# all non-Naylor peptides forced to "train".
#
# Pool: Townsend-6mer 1041 + Furukawa 670 + Wang 62 + Naylor 54 = 1,827.
# Town. PKL filtered to 6-mer in /home/liuw/GitHub/Data/CycPeptMPDB_4D/townsend_6mer_pair_graph.pkl
#
# Output: experiments/pg_naylor_target_pool4_node_uniform_fair_hf128_ep500/fold<k>/run_0/
# Run env: ensemformer  (PyG + ogb is fine; chemprop2d backbone needs chemprop env actually)

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
TEMPLATE_CFG="$REPO_ROOT/config/matched_molecular_pair_graph_naylor_target_pool4_node_uniform.yaml"
OUT_BASE="$REPO_ROOT/experiments/pg_naylor_target_pool4_node_uniform_fair_hf128_ep500"
EXPERIMENTS_DIR_REL="experiments/pg_naylor_target_pool4_node_uniform_fair_hf128_ep500"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate chemprop  # chemprop2d backbone

echo "===== pg Naylor-target pool4 node_uniform (Round 3) started: $(date -Is) ====="
echo "PID=$$  PPID=$PPID"

for k in $(seq 0 9); do
    OUT="$OUT_BASE/fold${k}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] fold $k: output dir exists; skipping"
        continue
    fi
    mkdir -p "$OUT"

    TMP_CFG=$(mktemp -t "pg_naylor_target_pool4_fold${k}_XXXXXX.yaml")
    sed -E \
        -e "s|^( *split_k:).*$|\1 ${k}|" \
        -e "s|^( *experiments_dir:).*$|\1 ${EXPERIMENTS_DIR_REL}/fold${k}|" \
        "$TEMPLATE_CFG" > "$TMP_CFG"

    echo
    echo "===== [$(date -Is)] fold $k =====  output: $OUT  cfg: $TMP_CFG"
    python "$REPO_ROOT/scripts/main_train_matched_molecular_pair_graph.py" \
        --config "$TMP_CFG" < /dev/null

    rm -f "$TMP_CFG"
    echo "[$(date -Is)] fold $k finished"
done

echo
echo "===== pg Naylor-target pool4 node_uniform (Round 3) finished: $(date -Is) ====="
