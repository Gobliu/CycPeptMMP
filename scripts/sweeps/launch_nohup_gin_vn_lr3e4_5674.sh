#!/usr/bin/env bash
set -e

# setsid puts the sweep in its own session, so closing the terminal that started
# it, or killing that terminal's process group, cannot reach the training.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="$REPO_ROOT/experiments"
mkdir -p "$LOG_DIR"

echo "[$(date)] Starting GIN-VN LR 3e-4 5674 (single + pair) detached..." >> "$LOG_DIR/gin_vn_lr3e4_5674.log"
exec setsid nohup "$REPO_ROOT/scripts/sweeps/run_all_gin_vn_lr3e4_5674.sh" \
    >> "$LOG_DIR/gin_vn_lr3e4_5674.log" 2>&1 < /dev/null
