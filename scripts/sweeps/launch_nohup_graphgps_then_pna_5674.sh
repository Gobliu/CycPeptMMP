#!/usr/bin/env bash
set -e

# One GPU, so the two backbones run back to back rather than side by side.
# GraphGPS goes first because it is the shorter of the two.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="$REPO_ROOT/experiments"
mkdir -p "$LOG_DIR"

echo "[$(date)] Starting GraphGPS 5674 (single + pair) in background..." >> "$LOG_DIR/graphgps_5674.log"
"$REPO_ROOT/scripts/sweeps/run_all_graphgps_5674.sh" >> "$LOG_DIR/graphgps_5674.log" 2>&1

echo "[$(date)] Starting PNA 5674 (single + pair) in background..." >> "$LOG_DIR/pna_5674.log"
exec "$REPO_ROOT/scripts/sweeps/run_all_pna_5674.sh" >> "$LOG_DIR/pna_5674.log" 2>&1
