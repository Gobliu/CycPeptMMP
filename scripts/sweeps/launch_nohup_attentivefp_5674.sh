#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="$REPO_ROOT/experiments"
mkdir -p "$LOG_DIR"

echo "[$(date)] Starting AttentiveFP 5674 (Single + Pair) 10-Split Sweeps in background..." >> "$LOG_DIR/attentivefp_5674_sweeps.log"
exec "$REPO_ROOT/scripts/sweeps/run_all_attentivefp_5674.sh" >> "$LOG_DIR/attentivefp_5674_sweeps.log" 2>&1
