#!/usr/bin/env bash
# After honest token_embd fdiag: rebuild imatrix, calibrated equal-size, then KLD 2-opt on floor recipe.
set -uo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
W="$BS/work/Qwen3-8B"
for i in $(seq 1 120); do
  [ -f "$W/fdiag/scores.json" ] && break
  sleep 15
done
[ -f "$W/fdiag/scores.json" ] || { echo "fdiag8b-real timeout"; exit 1; }
"$BS/.venv/bin/python" "$BS/imatrix_to_legacy.py" "$W/fdiag" "$W/imatrix.dat"
"$BS/.venv/bin/python" "$BS/calib8b.py" || { echo "calib8b failed"; exit 1; }
CUDA_VISIBLE_DEVICES=1 "$BS/.venv/bin/python" "$BS/calibrate_2opt.py" "$W" "$W/fdiag/scores.json" 16 \
  recipe-cal8b-floor.yaml bs-cal8b-floor.gguf stock-iq3_s.gguf
echo "=== FDIG8B-CALIB-2OPT COMPLETE ==="