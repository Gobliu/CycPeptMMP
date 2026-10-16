#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
PYTHON_BIN="/home/liuw/miniforge3/envs/mmp-unified/bin/python"

mkdir -p experiments/single_chemprop2d_lr3e4_7sources_5674_h1024_cos1000 experiments/pair_chemprop2d_lr3e4_7sources_5674_h1024_cos1000

echo "[$(date)] === 1. STARTING SINGLE CHEMPROP (LR 3e-4, 5674) SPLIT-0 PILOT ==="
"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/single_2d_chemprop_lr3e4_5674_h1024_cos1000.yaml

echo "[$(date)] === 2. STARTING PAIR CHEMPROP (LR 3e-4, 5674) SPLIT-0 PILOT ==="
"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/pair_2d_chemprop_lr3e4_5674_h1024_cos1000.yaml

echo "[$(date)] === CHEMPROP LR 3e-4 5674 SPLIT-0 PILOT (SINGLE + PAIR) COMPLETED SUCCESSFULLY! ==="
