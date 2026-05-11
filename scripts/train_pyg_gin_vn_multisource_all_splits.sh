#!/usr/bin/env bash
# Train GIN-VN single-peptide PAMPA_norm regression on multi-source
# CycPeptMPDB-4D_postWuXi.csv (5142 peptides), 10 strat_split_k folds.
# Same hp as Kelly-only GIN-VN sweep (dropout=0.5, OGB defaults).
#
# Run env: ensemformer (PyG 2.7 + ogb).
#
# Output: experiments/pyg_baseline_multisource_gin_vn/split<k>/run_0/

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"
TEMPLATE_CFG="$REPO_ROOT/config/pyg_baseline_multisource_gin_vn.yaml"
OUT_BASE="$REPO_ROOT/experiments/pyg_baseline_multisource_gin_vn"
EXPERIMENTS_DIR_REL="experiments/pyg_baseline_multisource_gin_vn"

mkdir -p "$OUT_BASE"

source /home/liuw/miniforge3/etc/profile.d/conda.sh
conda activate ensemformer

echo "===== GIN-VN multisource 10-split run started: $(date -Is) ====="
echo "PID=$$  PPID=$PPID"

for k in $(seq 0 9); do
    OUT="$OUT_BASE/split${k}"
    if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
        echo "[$(date -Is)] split $k: output dir exists; skipping"
        continue
    fi
    mkdir -p "$OUT"

    TMP_CFG=$(mktemp -t "pyg_gin_vn_ms_split${k}_XXXXXX.yaml")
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
echo "===== GIN-VN multisource 10-split run finished: $(date -Is) ====="
