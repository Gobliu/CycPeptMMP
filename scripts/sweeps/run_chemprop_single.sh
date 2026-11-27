#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
PYTHON_BIN="${PYTHON:-python}"

"$PYTHON_BIN" scripts/run_sweep.py --config config/sweeps/single_2d_chemprop_lr3e4_5674_h1024_cos1000.yaml "$@"
