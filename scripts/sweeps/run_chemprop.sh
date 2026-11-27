#!/usr/bin/env bash
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== 1/2 Running Chemprop (Single Mode) ==="
"$DIR/run_chemprop_single.sh" "$@"

echo "=== 2/2 Running Chemprop (Pair Mode) ==="
"$DIR/run_chemprop_pair.sh" "$@"
