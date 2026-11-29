#!/usr/bin/env bash
# Stop a run by process group ONLY (never pattern-match cmdline on a shared box).
# Usage: stop.sh <name>
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
NAME="${1:?name}"
F="$BS/work/runs/$NAME.pid"
if [ ! -f "$F" ]; then echo "no pid file for $NAME"; exit 1; fi
PGID=$(cat "$F")
if kill -0 -- "-$PGID" 2>/dev/null; then
  kill -- "-$PGID" && echo "stopped group $PGID ($NAME)"
else
  echo "group $PGID ($NAME) not running"
fi
rm -f "$F"