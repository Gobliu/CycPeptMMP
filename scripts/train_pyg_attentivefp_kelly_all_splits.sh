#!/usr/bin/env bash
# Train AttentiveFP single-peptide PAMPA_norm regression on Kelly-only
# across all 10 strat_split_k splits. Hyperparameters live in the
# template config; this wrapper only varies data.split_k and
# paths.experiments_dir per split. MARCEL-style training budget
# (ep=2000, pat=200 on val MAE) — longer than the chemprop / pair-graph
# fair-sweep (ep=500, pat=100), at user request.
#
# Run env: ensemformer (has PyG 2.7 + ogb).
#
# Output: experiments/pyg_baseline_kelly_attentivefp/split<k>/run_0/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
TEMPLATE_CFG="$REPO_ROOT/config/pyg_baseline_kelly_attentivefp.yaml"
OUT_BASE="$REPO_ROOT/experiments/pyg_baseline_kelly_attentivefp"
EXPERIMENTS_DIR_REL="experiments/pyg_baseline_kelly_attentivefp"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate ensemformer

echo "===== AttentiveFP Kelly 10-split run started: $(date -Is) ====="

for k in $(seq 0 9); do
    OUT="$OUT_BASE/split${k}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] split $k: output dir exists; skipping"
        continue
    fi
    mkdir -p "$OUT"

    TMP_CFG=$(mktemp -t "pyg_attentivefp_split${k}_XXXXXX.yaml")
    sed -E \
        -e "s|^( *split_k:).*$|\1 ${k}|" \
        -e "s|^( *experiments_dir:).*$|\1 ${EXPERIMENTS_DIR_REL}/split${k}|" \
        "$TEMPLATE_CFG" > "$TMP_CFG"

    echo
    echo "===== [$(date -Is)] split $k =====  output: $OUT  cfg: $TMP_CFG"
    python "$REPO_ROOT/scripts/main_train_pyg_baseline.py" --config "$TMP_CFG" < /dev/null

    rm -f "$TMP_CFG"
    echo "[$(date -Is)] split $k finished"
done

echo
echo "===== AttentiveFP Kelly 10-split run finished: $(date -Is) ====="
