#!/usr/bin/env bash
# Wrapper that runs the chemprop and pair-graph Kelly fair-sweep (hf=128)
# 10-split sweeps sequentially on the single GPU. Designed to be launched
# detached via setsid + nohup so it survives SSH disconnect.
#
# Usage:
#   setsid nohup bash scripts/train_kelly_fair_hf128_full.sh \
#       > /home/liuw/GitHub/EnsemFormer/experiments/kelly_fair_hf128_full.log 2>&1 < /dev/null &
#   disown

set -euo pipefail

REPO_ROOT="/home/liuw/GitHub/EnsemFormer"

echo "===== Kelly fair-sweep (hf=128) full run started: $(date -Is) ====="
echo "PID=$$  PPID=$PPID"

bash "$REPO_ROOT/scripts/train_chemprop_baseline_kelly_fair_hf128.sh"

bash "$REPO_ROOT/scripts/train_pair_graph_kelly_fair_hf128_all_splits.sh"

echo
echo "===== Kelly fair-sweep (hf=128) full run finished: $(date -Is) ====="
