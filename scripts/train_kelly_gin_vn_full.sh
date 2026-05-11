#!/usr/bin/env bash
# Run GIN-VN single-peptide 10-split, then pair-graph GIN-VN 10-split,
# sequentially. Designed to be launched detached via setsid + nohup so
# both sweeps survive SSH disconnect.

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"

echo "===== Kelly GIN-VN full run started: $(date -Is) ====="
echo "PID=$$  PPID=$PPID"

bash "$REPO_ROOT/scripts/train_pyg_gin_vn_kelly_all_splits.sh"
bash "$REPO_ROOT/scripts/train_pair_graph_kelly_gin_vn_all_splits.sh"

echo
echo "===== Kelly GIN-VN full run finished: $(date -Is) ====="
