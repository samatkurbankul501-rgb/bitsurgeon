#!/usr/bin/env bash
# After 30B calibrated solve: at most 6 cluster-only exports, never 16 point swaps.
set -uo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
for i in $(seq 1 240); do
  grep -q "EQUAL-SIZE30B COMPLETE" "$BS/work/runs/equal-size30b.log" 2>/dev/null && break
  sleep 20
done
grep -q "SOLVE30B COMPLETE" "$BS/work/runs/calib-solve30b.log" || { echo "solve30b timeout"; exit 1; }
CUDA_VISIBLE_DEVICES=0 "$BS/.venv/bin/python" "$BS/cluster2opt30b.py recipe-equal.yaml bs-equal.gguf stock-q3_k_m.gguf"
echo "=== CLUSTER2OPT30B-CHAIN COMPLETE ==="