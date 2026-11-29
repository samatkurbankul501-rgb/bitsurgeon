#!/usr/bin/env bash
# Imatrix-fair 8B stock IQ3_S: rebuild once, reuse cached F16 base, rerun ONLY stock off+on.
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"; W="$BS/work/Qwen3-8B"; PY="$BS/.venv/bin/python"
for i in $(seq 1 60); do grep -q "BFCL-FINAL-COMPLETE" "$BS/work/runs/bfcl-final8b.log" 2>/dev/null && break; sleep 10; done
grep -q "BFCL-FINAL-COMPLETE" "$BS/work/runs/bfcl-final8b.log" || { echo "BFCL final not complete"; exit 1; }
"$BS/llama.cpp/build/bin/llama-quantize" --imatrix "$W/imatrix.dat" "$W/model-f16.gguf" "$W/stock-iq3_s.gguf" iq3_s 16 2>&1 | tail -1
sha256sum "$W/imatrix.dat" > "$W/stock-iq3_s.imatrix.sha256"
for MODE in off on; do
  CACHE="$W/bfcl-base-cache-$MODE.json"
  "$PY" -c "import json,sys; rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]; json.dump({r['id']:r['base'] for r in rows},open(sys.argv[2],'w'))" "$W/bfcl-$MODE-items.jsonl" "$CACHE"
  CUDA_VISIBLE_DEVICES=1 BS_BASE_CACHE="$CACHE" BS_OUTPUT_TAG="stock-iq3_s-fair" BS_OUT_DIR="$W/bfcl-8b-stock-fresh" \
    "$PY" "$BS/bfcl_runner.py" "$W" "$MODE" 0 stock-iq3_s.gguf
done
for SPLIT in holdout wikitext-test; do
  BASE="$W/base-holdout.bin"; [ "$SPLIT" = "holdout" ] || BASE="$W/base-logits.bin"
  for M in bs-2opt stock-iq3_s; do
    echo "--- $SPLIT $M $(stat -c %s "$W/$M.gguf") bytes ---"
    CUDA_VISIBLE_DEVICES=1 "$BS/llama.cpp/build/bin/llama-perplexity" -m "$W/$M.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 512 --chunks 8 -f "$W/$SPLIT.txt" --kl-divergence --kl-divergence-base "$BASE" 2>&1 | grep -E "Mean    KLD|99.9%   KLD" | head -2
  done
done
echo "=== STOCK-IMATRIX-FAIR-8B COMPLETE ==="