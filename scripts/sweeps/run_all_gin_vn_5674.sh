#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
PYTHON_BIN="/home/liuw/miniforge3/envs/mmp-unified/bin/python"

mkdir -p experiments/single_gin_vn_7sources_5674_h1024_cos1000 experiments/pair_gin_vn_7sources_5674_h1024_cos1000

echo "[$(date)] === 1. STARTING SINGLE GIN-VN (5674) 10-SPLIT SWEEP ==="
"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/single_2d_gin_vn_5674_h1024.yaml

echo "[$(date)] === 2. STARTING PAIR GIN-VN (5674) 10-SPLIT SWEEP ==="
"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/pair_2d_gin_vn_5674_h1024.yaml

echo "[$(date)] === ALL GIN-VN 5674 (SINGLE + PAIR) 10-SPLIT SWEEPS COMPLETED SUCCESSFULLY! ==="
