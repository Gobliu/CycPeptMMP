#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
PYTHON_BIN="/home/liuw/miniforge3/envs/mmp-unified/bin/python"

mkdir -p experiments/single_graphgps_lr3e4_7sources experiments/pair_graphgps_lr3e4_7sources

echo "[$(date)] === 1. STARTING SINGLE GRAPHGPS (LR 3e-4) 10-SPLIT SWEEP ==="
"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/single_2d_graphgps_lr3e4.yaml

echo "[$(date)] === 2. STARTING PAIR GRAPHGPS (LR 3e-4) 10-SPLIT SWEEP ==="
"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/pair_2d_graphgps_lr3e4.yaml

echo "[$(date)] === ALL GRAPHGPS (LR 3e-4) 10-SPLIT SWEEPS COMPLETED SUCCESSFULLY! ==="
