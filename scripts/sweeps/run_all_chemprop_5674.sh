#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
PYTHON_BIN="/home/liuw/miniforge3/envs/mmp-unified/bin/python"

mkdir -p experiments/single_chemprop2d_7sources_5674_h1024_cos1000 experiments/pair_chemprop2d_7sources_5674_h1024_cos1000

echo "[$(date)] === 1. STARTING SINGLE CHEMPROP (5674) 10-SPLIT SWEEP ==="
"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/single_2d_chemprop_5674_h1024_cos1000.yaml

echo "[$(date)] === 2. STARTING PAIR CHEMPROP (5674) 10-SPLIT SWEEP ==="
"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/pair_2d_chemprop_5674_h1024_cos1000.yaml

echo "[$(date)] === ALL CHEMPROP 5674 (SINGLE + PAIR) 10-SPLIT SWEEPS COMPLETED SUCCESSFULLY! ==="
