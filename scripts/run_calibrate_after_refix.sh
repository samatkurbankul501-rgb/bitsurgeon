#!/usr/bin/env bash
# After refit completes: calibration + KLD-guided 2-opt on the search split.
set -uo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
for i in $(seq 1 240); do
  if grep -q "REFIX EQUAL-SIZE COMPLETE" "$BS/refix-17b.log" 2>/dev/null; then
    echo "=== calibrate + 2-opt ==="
    CUDA_VISIBLE_DEVICES=1 "$BS/.venv/bin/python" "$BS/calibrate_2opt.py" \
      "$BS/work/Qwen3-1.7B" "$BS/work/Qwen3-1.7B/fdiag16k/scores.json" 16
    exit $?
  fi
  if grep -qE "Traceback|DEVIATIONS" "$BS/refix-17b.log" 2>/dev/null; then
    echo "refix failed; aborting"; exit 1
  fi
  sleep 20
done
echo TIMEOUT; exit 1