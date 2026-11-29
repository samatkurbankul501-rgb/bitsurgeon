#!/usr/bin/env bash
# Equal-size experiment: solve BitSurgeon recipe at stock Q4_K_M's weight budget,
# export, measure KLD vs F16 base. The honest kmix-style claim test.
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
CLI="$BS/bs-src/target/release/bitsurgeon"
LQ="$BS/llama.cpp/build/bin/llama-quantize"
LP="$BS/llama.cpp/build/bin/llama-perplexity"
MODEL="${1:-Qwen3-1.7B}"
GPU="${2:-1}"
WORK="$BS/work/$MODEL"
export CUDA_VISIBLE_DEVICES="$GPU"

STOCK_BYTES=$(stat -c %s "$WORK/stock-q4_k_m.gguf")
BS_TOTAL=$(stat -c %s "$WORK/bs-quality.gguf")
BS_WEIGHTS=$("$CLI" preflight "$WORK/bs-quality.gguf" --vram-gib 32 --ctx 8192 --kv q8_0 --json /tmp/bs-eq-pf.json >/dev/null && "$BS/.venv/bin/python" -c "
import json; print(sum(t['bytes'] for t in json.load(open('/tmp/bs-eq-pf.json'))['tensors']))")
META=$((BS_TOTAL - BS_WEIGHTS))
TARGET_WEIGHTS=$((STOCK_BYTES - META))
# overhead at ctx 8192 q8_0 KV from preflight of the source model
OVER=$("$CLI" preflight "$WORK/model-f16.gguf" --vram-gib 32 --ctx 8192 --kv q8_0 --json /tmp/bs-eq-pf2.json >/dev/null && "$BS/.venv/bin/python" -c "
import json; v=json.load(open('/tmp/bs-eq-pf2.json'))['vram']; print(v['kv_bytes']+v['compute_bytes']+v['driver_bytes'])")
VRAM_GIB=$("$BS/.venv/bin/python" -c "print(($TARGET_WEIGHTS + $OVER) / 2**30)")
echo "equal-size target: weights $TARGET_WEIGHTS bytes, vram-gib $VRAM_GIB"

"$CLI" solve "$WORK/model-f16.gguf" --scores "$WORK/fdiag/scores.json" \
  --vram-gib "$VRAM_GIB" --ctx 8192 --kv q8_0 --backend cuda --profile quality \
  --out "$WORK/recipe-equal.yaml" --tensor-types "$WORK/tt-equal.txt"
cp "$WORK/tt-equal.txt" "$WORK/tensor-types.txt"
"$CLI" export "$WORK/model-f16.gguf" --recipe "$WORK/recipe-equal.yaml" \
  --llama-quantize "$LQ" --out "$WORK/bs-equal.gguf" --imatrix "$WORK/imatrix.dat" --threads 16

echo "=== KLD bs-equal vs stock-q4_k_m (equal size) ==="
for M in bs-equal stock-q4_k_m; do
  echo "--- $M ($(stat -c %s "$WORK/$M.gguf") bytes) ---"
  "$LP" -m "$WORK/$M.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 512 --chunks 20 \
    -f "$WORK/wikitext-test.txt" --kl-divergence --kl-divergence-base "$WORK/base-logits.bin" 2>&1 \
    | grep -E "Mean    KLD|99.0%   KLD|Mean PPL\(Q\)|Mean PPL\(base\)" | head -5
done
echo "=== EQUAL-SIZE COMPLETE ==="