#!/usr/bin/env bash
# Train GIN-VN single-peptide PAMPA_norm regression on Kelly-only
# across 10 strat splits, with dropout=0.0 (ablation vs OGB default
# dropout=0.5). All other hp identical to the dropout=0.5 sweep.
#
# Run env: ensemformer (PyG 2.7 + ogb).
#
# Output: experiments/pyg_baseline_kelly_gin_vn_drop0/split<k>/run_0/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
TEMPLATE_CFG="$REPO_ROOT/config/pyg_baseline_kelly_gin_vn_drop0.yaml"
OUT_BASE="$REPO_ROOT/experiments/pyg_baseline_kelly_gin_vn_drop0"
EXPERIMENTS_DIR_REL="experiments/pyg_baseline_kelly_gin_vn_drop0"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate ensemformer

echo "===== GIN-VN(dropout=0) Kelly 10-split run started: $(date -Is) ====="
echo "PID=$$  PPID=$PPID"

for k in $(seq 0 9); do
    OUT="$OUT_BASE/split${k}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] split $k: output dir exists; skipping"
        continue
    fi
    mkdir -p "$OUT"

    TMP_CFG=$(mktemp -t "pyg_gin_vn_drop0_split${k}_XXXXXX.yaml")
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
echo "===== GIN-VN(dropout=0) Kelly 10-split run finished: $(date -Is) ====="
