#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="$REPO_ROOT/experiments"
mkdir -p "$LOG_DIR"

echo "[$(date)] Starting Chemprop LR 3e-4 5674 pair-mode splits 1-9 in background..." >> "$LOG_DIR/chemprop_lr3e4_5674_pair.log"
exec "$REPO_ROOT/scripts/sweeps/run_all_chemprop_lr3e4_5674_pair.sh" >> "$LOG_DIR/chemprop_lr3e4_5674_pair.log" 2>&1
