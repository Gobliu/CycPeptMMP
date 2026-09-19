#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
PYTHON_BIN="/home/liuw/miniforge3/envs/mmp-unified/bin/python"

"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/pair_2d_chemprop_h1024.yaml
