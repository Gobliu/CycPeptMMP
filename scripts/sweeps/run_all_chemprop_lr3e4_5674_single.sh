#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
PYTHON_BIN="/home/liuw/miniforge3/envs/mmp-unified/bin/python"

mkdir -p experiments/single_chemprop2d_lr3e4_7sources_5674_h1024_cos1000

# Split 0 already finished as the pilot; run_sweep.py skips any split whose
# train.log records "Done. Best ", so this picks up at split 1 and then reruns
# inference and perf_metrics.csv over all ten splits. Completing single mode
# makes the lr3e-4 arm a matched pair with pair_2d_chemprop_lr3e4_5674, so the
# single-versus-pair comparison can be read at both learning rates.
echo "[$(date)] === STARTING SINGLE CHEMPROP (LR 3e-4, 5674) SPLITS 1-9 ==="
"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/single_2d_chemprop_lr3e4_5674_h1024_cos1000.yaml

echo "[$(date)] === SINGLE CHEMPROP LR 3e-4 5674 ALL 10 SPLITS COMPLETED SUCCESSFULLY! ==="
