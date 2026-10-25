#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
PYTHON_BIN="/home/liuw/miniforge3/envs/mmp-unified/bin/python"

mkdir -p experiments/pair_pna_lr3e4_7sources_5674_h1024_cos1000 experiments/single_pna_lr3e4_7sources_5674_h1024_cos1000

# PNA is the last backbone to be checked at the reduced learning rate. Pair mode
# runs first because it is the mode that gained from 3e-4 on Chemprop and
# AttentiveFP, and the mode whose small-source row is the near miss here
# (+0.053 log Papp, 8 of 10 splits, p = 0.064). Single mode follows.
#
# Pair mode is the long job: 101 h at 1e-3, and the 8000-epoch cap allows up to
# 219 h at the measured 9.87 s/epoch.
#
# Safe to rerun: run_sweep.py skips any split whose train.log records
# "Done. Best ", so relaunching after an interruption resumes where it stopped.
echo "[$(date)] === 1. STARTING PAIR PNA (LR 3e-4, 5674, 8000-ep cap) 10-SPLIT SWEEP ==="
"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/pair_2d_pna_lr3e4_5674_h1024.yaml

echo "[$(date)] === 2. STARTING SINGLE PNA (LR 3e-4, 5674, 8000-ep cap) 10-SPLIT SWEEP ==="
"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/single_2d_pna_lr3e4_5674_h1024.yaml

echo "[$(date)] === ALL PNA LR 3e-4 5674 (PAIR + SINGLE) 10-SPLIT SWEEPS COMPLETED SUCCESSFULLY! ==="
