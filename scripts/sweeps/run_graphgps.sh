#!/usr/bin/env bash
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== 1/2 Running GraphGPS (Single Mode) ==="
"$DIR/run_graphgps_single.sh" "$@"

echo "=== 2/2 Running GraphGPS (Pair Mode) ==="
"$DIR/run_graphgps_pair.sh" "$@"
