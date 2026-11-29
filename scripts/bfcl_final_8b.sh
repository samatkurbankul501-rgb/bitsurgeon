#!/usr/bin/env bash
# Final BFCL v4 comparison on the SAME held-out protocol: cured 8B vs stock IQ3_S, off+on.
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
for i in $(seq 1 120); do
  grep -q "CALIBRATE+2OPT COMPLETE" "$BS/work/runs/2opt8b-final.log" 2>/dev/null && break
  sleep 20
done
grep -q "CALIBRATE+2OPT COMPLETE" "$BS/work/runs/2opt8b-final.log" || { echo "2opt timeout"; exit 1; }
for i in $(seq 1 240); do [ -f "$BS/work/Qwen3-30B-A3B/base-logits-ready.json" ] && break; sleep 20; done
[ -f "$BS/work/Qwen3-30B-A3B/base-logits-ready.json" ] || { echo "30B base logits not ready"; exit 1; }
for MODE in off on; do
  for Q in bs-2opt stock-iq3_s; do
    echo "=== BFCL final $MODE $Q ==="
    CUDA_VISIBLE_DEVICES=1 BS_OUT_DIR="$BS/work/Qwen3-8B/bfcl-8b-$Q" "$BS/.venv/bin/python" "$BS/bfcl_runner.py" "$BS/work/Qwen3-8B" "$MODE" 0 "$Q.gguf"
  done
done
echo "=== BFCL-FINAL-COMPLETE ==="