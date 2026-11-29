#!/usr/bin/env bash
# After 1.7B pipeline completes: honest bench + agentic passport.
set -uo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
for i in $(seq 1 180); do
  if grep -q "PIPELINE COMPLETE" "$BS/pipeline-17b.log" 2>/dev/null; then
    echo "=== bench 1.7B ==="
    bash "$BS/bench.sh" Qwen3-1.7B 8192 1
    echo "=== passport 1.7B ==="
    "$BS/.venv/bin/python" "$BS/passport.py" "$BS/work/Qwen3-1.7B" "$BS/work/tool-tasks.jsonl"
    echo "=== 17B BENCH+PASSPORT COMPLETE ==="
    exit 0
  fi
  if grep -qE "Traceback|DEVIATIONS" "$BS/pipeline-17b.log" 2>/dev/null; then
    echo "pipeline failed; aborting bench chain"; exit 1
  fi
  sleep 15
done
echo TIMEOUT; exit 1