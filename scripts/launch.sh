#!/usr/bin/env bash
# Launch a run in its own process group with a PID file. Kill ONLY via stop.sh <name>.
# Usage: launch.sh <name> <script> [args...]
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
NAME="${1:?name}"; shift
mkdir -p "$BS/work/runs"
setsid "$@" > "$BS/work/runs/$NAME.log" 2>&1 &
PID=$!
echo "$PID" > "$BS/work/runs/$NAME.pid"
echo "launched $NAME pgid=$PID log=work/runs/$NAME.log"