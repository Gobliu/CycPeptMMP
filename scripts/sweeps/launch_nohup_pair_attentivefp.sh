#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="/home/liuw/miniforge3/envs/mmp-unified/bin/python"
CONFIG="$REPO_ROOT/config/sweeps/pair_2d_attentivefp.yaml"
LOG_DIR="$REPO_ROOT/experiments/pair_attentivefp_7sources"

mkdir -p "$LOG_DIR"
echo "[$(date)] Starting Pair AttentiveFP 10-Split Sweep in background..." >> "$LOG_DIR/nohup_run.log"

exec "$PYTHON_BIN" "$REPO_ROOT/scripts/run_sweep.py" --config "$CONFIG" >> "$LOG_DIR/nohup_run.log" 2>&1
