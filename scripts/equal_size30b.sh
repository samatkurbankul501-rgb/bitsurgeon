#!/usr/bin/env bash
# Strict equal-size 30B recipe at stock Q3_K_M weight bytes; same F16/Q8 held-out base.
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
W="$BS/work/Qwen3-30B-A3B"
CLI="$BS/bs-src/target/release/bitsurgeon"
LQ="$BS/llama.cpp/build/bin/llama-quantize"
LP="$BS/llama.cpp/build/bin/llama-perplexity"
PY="$BS/.venv/bin/python"
for i in $(seq 1 240); do grep -q "SOLVE30B COMPLETE" "$BS/work/runs/calib-solve30b.log" 2>/dev/null && break; sleep 20; done
grep -q "SOLVE30B COMPLETE" "$BS/work/runs/calib-solve30b.log" || { echo "solve30b timeout"; exit 1; }
STOCK_BYTES=$(stat -c %s "$W/stock-q3_k_m.gguf")
BS_TOTAL=$(stat -c %s "$W/bs-quality.gguf")
BS_WEIGHTS=$("$CLI" preflight "$W/bs-quality.gguf" --vram-gib 32 --ctx 8192 --kv q8_0 --json /tmp/30b-eq-pf.json >/dev/null && "$PY" -c "import json; print(sum(t['bytes'] for t in json.load(open('/tmp/30b-eq-pf.json'))['tensors']))")
META=$((BS_TOTAL - BS_WEIGHTS)); TARGET=$((STOCK_BYTES - META))
OVER=$("$CLI" preflight "$W/model-f16.gguf" --vram-gib 32 --ctx 8192 --kv q8_0 --json /tmp/30b-eq-pf2.json >/dev/null && "$PY" -c "import json; v=json.load(open('/tmp/30b-eq-pf2.json'))['vram']; print(v['kv_bytes']+v['compute_bytes']+v['driver_bytes'])")
VRAM_GIB=$("$PY" -c "print(($TARGET + $OVER) / 2**30)")
echo "equal-size target weights=$TARGET vram_gib=$VRAM_GIB stock_bytes=$STOCK_BYTES"
"$CLI" solve "$W/model-f16.gguf" --scores "$W/fdiag/scores.json" --vram-gib "$VRAM_GIB" --ctx 8192 \
  --kv q8_0 --backend cuda --profile quality --calib-fit "$W/calib30b.json" \
  --out "$W/recipe-equal.yaml" --tensor-types "$W/tt-equal.txt"
cp "$W/tt-equal.txt" "$W/tensor-types.txt"
"$CLI" export "$W/model-f16.gguf" --recipe "$W/recipe-equal.yaml" --llama-quantize "$LQ" \
  --out "$W/bs-equal.gguf" --imatrix "$W/imatrix.gguf" --threads 16 | grep -E "OK:|DEVIATIONS"
BASE="$W/base-holdout-f16.bin"; [ -f "$BASE" ] || BASE="$W/base-holdout-q8.bin"
for M in bs-equal stock-q3_k_m stock-iq3_xxs; do
  echo "--- $M $(stat -c %s "$W/$M.gguf") bytes ---"
  CUDA_VISIBLE_DEVICES=0 "$LP" -m "$W/$M.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 512 --chunks 8 -f "$W/holdout.txt" --kl-divergence --kl-divergence-base "$BASE" 2>&1 | grep -E "Mean    KLD|Mean PPL\(Q\)  " | head -2
done
echo "=== EQUAL-SIZE30B COMPLETE ==="