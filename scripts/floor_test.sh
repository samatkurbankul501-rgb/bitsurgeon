#!/usr/bin/env bash
# Isolate the equal-size failure: re-solve with format floors, measure joint KLD.
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
CLI="$BS/bs-src/target/release/bitsurgeon"
LQ="$BS/llama.cpp/build/bin/llama-quantize"
LP="$BS/llama.cpp/build/bin/llama-perplexity"
PY="$BS/.venv/bin/python"
WORK="$BS/work/Qwen3-1.7B"
export CUDA_VISIBLE_DEVICES=1
for FLOOR in q3_k q4_0; do
  "$PY" - "$FLOOR" <<'EOF'
import json, sys
BPW = {"iq1_s":1.5625,"iq1_m":1.75,"iq2_xxs":2.0625,"iq2_xs":2.3125,"iq2_s":2.5625,"q2_k":2.625,
       "iq3_xxs":3.0625,"iq3_s":3.4375,"q3_k":3.4375,"iq4_xs":4.25,"q4_0":4.5,"iq4_nl":4.5,"q4_k":4.5,
       "q4_1":5.0,"q5_0":5.5,"q5_k":5.5,"q5_1":6.0,"q6_k":6.5625,"q8_0":8.5,"f16":16.0,"f32":32.0}
floor = sys.argv[1]
sf = json.load(open(f"{__import__('os').environ['HOME']}/bitsurgeon/work/Qwen3-1.7B/fdiag/scores.json"))
for t in sf["tensors"]:
    t["scores"] = {k: v for k, v in t["scores"].items() if BPW.get(k, 99) >= BPW[floor]}
json.dump(sf, open(f"{__import__('os').environ['HOME']}/bitsurgeon/work/Qwen3-1.7B/scores-floor-{floor}.json", "w"))
print("filtered to floor", floor)
EOF
  "$CLI" solve "$WORK/model-f16.gguf" --scores "$WORK/scores-floor-$FLOOR.json" \
    --vram-gib 2.381350999698043 --ctx 8192 --kv q8_0 --backend cuda --profile quality \
    --out "$WORK/recipe-floor-$FLOOR.yaml" --tensor-types "$WORK/tt-floor-$FLOOR.txt" | grep -E "bpw|histogram"
  cp "$WORK/tt-floor-$FLOOR.txt" "$WORK/tensor-types.txt"
  "$CLI" export "$WORK/model-f16.gguf" --recipe "$WORK/recipe-floor-$FLOOR.yaml" \
    --llama-quantize "$LQ" --out "$WORK/bs-floor-$FLOOR.gguf" --imatrix "$WORK/imatrix.dat" --threads 16 | grep -E "OK:|DEVIATIONS"
  echo "--- KLD floor=$FLOOR ($(stat -c %s "$WORK/bs-floor-$FLOOR.gguf") bytes) ---"
  "$LP" -m "$WORK/bs-floor-$FLOOR.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 512 --chunks 20 \
    -f "$WORK/wikitext-test.txt" --kl-divergence --kl-divergence-base "$WORK/base-logits.bin" 2>&1 \
    | grep -E "Mean    KLD|Mean PPL\(Q\)" | head -3
done
echo "=== FLOOR TEST COMPLETE ==="