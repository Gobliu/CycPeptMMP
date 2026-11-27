#!/usr/bin/env bash
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== 1/2 Running PNA (Single Mode) ==="
"$DIR/run_pna_single.sh" "$@"

echo "=== 2/2 Running PNA (Pair Mode) ==="
"$DIR/run_pna_pair.sh" "$@"
