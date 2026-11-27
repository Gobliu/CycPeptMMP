#!/usr/bin/env bash
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== 1/2 Running AttentiveFP (Single Mode) ==="
"$DIR/run_attentivefp_single.sh" "$@"

echo "=== 2/2 Running AttentiveFP (Pair Mode) ==="
"$DIR/run_attentivefp_pair.sh" "$@"
