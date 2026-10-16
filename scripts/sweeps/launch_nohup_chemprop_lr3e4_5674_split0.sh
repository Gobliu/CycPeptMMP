#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="$REPO_ROOT/experiments"
mkdir -p "$LOG_DIR"

echo "[$(date)] Starting Chemprop LR 3e-4 5674 (Single + Pair) split-0 pilot in background..." >> "$LOG_DIR/chemprop_lr3e4_5674_split0.log"
exec "$REPO_ROOT/scripts/sweeps/run_all_chemprop_lr3e4_5674_split0.sh" >> "$LOG_DIR/chemprop_lr3e4_5674_split0.log" 2>&1
