#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="$REPO_ROOT/experiments"
mkdir -p "$LOG_DIR"

echo "[$(date)] Starting GIN-VN 5674 (Single + Pair) 10-Split Sweeps in background..." >> "$LOG_DIR/gin_vn_5674_sweeps.log"
exec "$REPO_ROOT/scripts/sweeps/run_all_gin_vn_5674.sh" >> "$LOG_DIR/gin_vn_5674_sweeps.log" 2>&1
