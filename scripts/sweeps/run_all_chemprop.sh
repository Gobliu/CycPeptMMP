#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
PYTHON_BIN="/home/liuw/miniforge3/envs/mmp-unified/bin/python"

mkdir -p experiments/single_chemprop2d_7sources experiments/pair_chemprop2d_7sources

echo "[$(date)] === 1. STARTING SINGLE CHEMPROP 10-SPLIT SWEEP ==="
"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/single_2d_chemprop.yaml

echo "[$(date)] === 2. STARTING PAIR CHEMPROP 10-SPLIT SWEEP ==="
"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/pair_2d_chemprop.yaml

echo "[$(date)] === ALL CHEMPROP (SINGLE + PAIR) 10-SPLIT SWEEPS COMPLETED SUCCESSFULLY! ==="
