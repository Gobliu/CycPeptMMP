#!/usr/bin/env bash
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== 1/2 Running GIN-VN (Single Mode) ==="
"$DIR/run_gin_vn_single.sh" "$@"

echo "=== 2/2 Running GIN-VN (Pair Mode) ==="
"$DIR/run_gin_vn_pair.sh" "$@"
