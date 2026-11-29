#!/usr/bin/env bash
# After 8B pipeline completes: bench + passport + divergence on GPU 2.
set -uo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
for i in $(seq 1 360); do
  if grep -q "PIPELINE COMPLETE" "$BS/work/runs/pipe8b.log" "$BS/pipeline-8b.log" 2>/dev/null; then
    echo "=== bench 8B ==="
    bash "$BS/bench.sh" Qwen3-8B 8192 2
    echo "=== passport 8B ==="
    "$BS/.venv/bin/python" "$BS/passport.py" "$BS/work/Qwen3-8B" "$BS/work/tool-tasks.jsonl"
    echo "=== divergence 8B ==="
    CUDA_VISIBLE_DEVICES=2 "$BS/.venv/bin/python" "$BS/divergence.py" "$BS/work/Qwen3-8B" "$BS/work/tool-tasks.jsonl"
    echo "=== 8B BENCH+PASSPORT COMPLETE ==="
    exit 0
  fi
  if grep -qE "Traceback|DEVIATIONS" "$BS/work/runs/pipe8b.log" "$BS/pipeline-8b.log" 2>/dev/null; then
    echo "8B pipeline failed; aborting"; exit 1
  fi
  sleep 20
done
echo TIMEOUT; exit 1