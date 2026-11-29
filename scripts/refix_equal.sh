#!/usr/bin/env bash
# Corrected equal-size experiment: normalized imatrix + byte-verified menu + 16k calib
# + embeddings scored into the DP. Kill-gate driven refit after the mine audit.
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
CLI="$BS/bs-src/target/release/bitsurgeon"
LQ="$BS/llama.cpp/build/bin/llama-quantize"
LP="$BS/llama.cpp/build/bin/llama-perplexity"
PY="$BS/.venv/bin/python"
WORK="$BS/work/Qwen3-1.7B"
FMTS="${1:-q8_0,q6_k,q5_k,q4_k,q3_k,q2_k,iq2_xxs}"
export CUDA_VISIBLE_DEVICES=1
cd "$BS/worker"

echo "=== [1] fdiag 16k, normalized imatrix, verified menu ==="
if [ ! -f "$WORK/fdiag16k/scores.json" ]; then
  PYTHONUNBUFFERED=1 "$PY" -m bitsurgeon_worker.cli --model "$BS/models/Qwen3-1.7B" \
    --wikitext --out "$WORK/fdiag16k" --libggml "$BS/llama.cpp/build/bin/libggml-base.so" \
    --device cuda:0 --tokens 16384 --formats "$FMTS" --save-split
fi
"$PY" "$BS/imatrix_to_legacy.py" "$WORK/fdiag16k" "$WORK/imatrix16k.dat"

echo "=== [2] equal-size solve ==="
STOCK_BYTES=$(stat -c %s "$WORK/stock-q4_k_m.gguf")
BS_TOTAL=$(stat -c %s "$WORK/bs-quality.gguf")
BS_WEIGHTS=$("$CLI" preflight "$WORK/bs-quality.gguf" --vram-gib 32 --ctx 8192 --kv q8_0 --json /tmp/rx-pf.json >/dev/null && "$PY" -c "
import json; print(sum(t['bytes'] for t in json.load(open('/tmp/rx-pf.json'))['tensors']))")
META=$((BS_TOTAL - BS_WEIGHTS))
TARGET=$((STOCK_BYTES - META))
OVER=$("$CLI" preflight "$WORK/model-f16.gguf" --vram-gib 32 --ctx 8192 --kv q8_0 --json /tmp/rx-pf2.json >/dev/null && "$PY" -c "
import json; v=json.load(open('/tmp/rx-pf2.json'))['vram']; print(v['kv_bytes']+v['compute_bytes']+v['driver_bytes'])")
VRAM_GIB=$("$PY" -c "print(($TARGET + $OVER) / 2**30)")
"$CLI" solve "$WORK/model-f16.gguf" --scores "$WORK/fdiag16k/scores.json" \
  --vram-gib "$VRAM_GIB" --ctx 8192 --kv q8_0 --backend cuda --profile quality \
  --out "$WORK/recipe-refix.yaml" --tensor-types "$WORK/tt-refix.txt" | grep -E "bpw|histogram|log-headroom"
cp "$WORK/tt-refix.txt" "$WORK/tensor-types.txt"
"$CLI" export "$WORK/model-f16.gguf" --recipe "$WORK/recipe-refix.yaml" \
  --llama-quantize "$LQ" --out "$WORK/bs-refix.gguf" --imatrix "$WORK/imatrix16k.dat" --threads 16 | grep -E "OK:|DEVIATIONS|GiB"

echo "=== [3] KLD refix vs stock (equal size) ==="
for M in bs-refix stock-q4_k_m; do
  echo "--- $M ($(stat -c %s "$WORK/$M.gguf") bytes) ---"
  "$LP" -m "$WORK/$M.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 512 --chunks 20 \
    -f "$WORK/wikitext-test.txt" --kl-divergence --kl-divergence-base "$WORK/base-logits.bin" 2>&1 \
    | grep -E "Mean    KLD|99.0%   KLD|Mean PPL\(Q\)  " | head -4
done
echo "=== REFIX EQUAL-SIZE COMPLETE ==="