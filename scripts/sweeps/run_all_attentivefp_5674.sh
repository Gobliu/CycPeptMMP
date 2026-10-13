#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
PYTHON_BIN="/home/liuw/miniforge3/envs/mmp-unified/bin/python"

mkdir -p experiments/single_attentivefp_lr3e4_7sources_5674_h1024_cos1000 experiments/pair_attentivefp_lr3e4_7sources_5674_h1024_cos1000

echo "[$(date)] === 1. STARTING SINGLE ATTENTIVEFP (5674) 10-SPLIT SWEEP ==="
"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/single_2d_attentivefp_lr3e4_5674_h1024.yaml

echo "[$(date)] === 2. STARTING PAIR ATTENTIVEFP (5674) 10-SPLIT SWEEP ==="
"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/pair_2d_attentivefp_lr3e4_5674_h1024.yaml

echo "[$(date)] === ALL ATTENTIVEFP 5674 (SINGLE + PAIR) 10-SPLIT SWEEPS COMPLETED SUCCESSFULLY! ==="
