#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
PYTHON_BIN="/home/liuw/miniforge3/envs/mmp-unified/bin/python"

mkdir -p experiments/single_gin_vn_lr3e4_7sources_5674_h1024_cos1000 experiments/pair_gin_vn_lr3e4_7sources_5674_h1024_cos1000

# GIN-VN is the fourth backbone checked at the reduced learning rate, after
# AttentiveFP, GraphGPS and Chemprop. Both modes peak before the schedule
# reaches its floor at epoch 1,000 -- single at epoch 343 to 718, pair at 804 to
# 1,595 -- which is the same symptom that justified 3e-4 for AttentiveFP.
# Selection stays on validation MAE.
#
# Safe to rerun: run_sweep.py skips any split whose train.log records
# "Done. Best ", so relaunching after an interruption resumes where it stopped.
echo "[$(date)] === 1. STARTING SINGLE GIN-VN (LR 3e-4, 5674) 10-SPLIT SWEEP ==="
"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/single_2d_gin_vn_lr3e4_5674_h1024.yaml

echo "[$(date)] === 2. STARTING PAIR GIN-VN (LR 3e-4, 5674) 10-SPLIT SWEEP ==="
"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/pair_2d_gin_vn_lr3e4_5674_h1024.yaml

echo "[$(date)] === ALL GIN-VN LR 3e-4 5674 (SINGLE + PAIR) 10-SPLIT SWEEPS COMPLETED SUCCESSFULLY! ==="
