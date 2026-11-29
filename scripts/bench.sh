#!/usr/bin/env bash
# Honest benchmark: BitSurgeon recipe vs stock quants at equal depth/KV/fa settings.
# ggml 1.0: llama-bench has no -c; long context is pre-filled via -d (n-depth).
# Usage: bash bench.sh <ModelName> <ctx> [gpu]
set -uo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
LB="$BS/llama.cpp/build/bin/llama-bench"
LP="$BS/llama.cpp/build/bin/llama-perplexity"
PY="$BS/.venv/bin/python"
MODEL="${1:-Qwen3-1.7B}"
CTX="${2:-8192}"
GPU="${3:-1}"
WORK="$BS/work/$MODEL"
export CUDA_VISIBLE_DEVICES="$GPU"
BENCH=(-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -lm mmap)
PPL=(-ngl 99 -fa on -ctk q8_0 -ctv q8_0)

echo "=== wikitext test txt ==="
if [ ! -f "$WORK/wikitext-test.txt" ]; then
  "$PY" - <<EOF
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
f = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
rows = [r for r in pq.read_table(f).column("text").to_pylist() if r.strip()]
open("$WORK/wikitext-test.txt", "w").write("\n\n".join(rows))
print("wikitext rows:", len(rows))
EOF
fi

echo "=== tok/s bench (depth $CTX, p512 n128, q8_0 KV, fa on) ==="
for M in bs-quality stock-q4_k_m stock-q3_k_m; do
  if [ -f "$WORK/$M.gguf" ]; then
    echo "--- $M ---"
    "$LB" -m "$WORK/$M.gguf" "${BENCH[@]}" -d "$CTX" -p 512 -n 128 -r 3 -o json 2>/dev/null > "$WORK/bench-$M.json"
    "$PY" -c "
import json
try:
    d = json.load(open('$WORK/bench-$M.json'))
    for r in d:
        kind = 'pp' if r.get('n_prompt', 0) > 0 else 'tg'
        print(f\"  {kind}={r.get('avg_ts',0):.1f} tok/s  size={r.get('model_size',0)/2**30:.2f} GiB  depth={r.get('n_depth',0)}\")
except Exception as e:
    print('  parse fail:', e)
"
  fi
done

echo "=== KLD vs F16 base (wikitext, c512, 20 chunks) ==="
if [ ! -f "$WORK/base-logits.bin" ]; then
  "$LP" -m "$WORK/model-f16.gguf" "${PPL[@]}" -c 512 --chunks 20 -f "$WORK/wikitext-test.txt" --kl-divergence-base "$WORK/base-logits.bin" 2>&1 | tail -2
fi
for M in bs-quality stock-q4_k_m stock-q3_k_m; do
  if [ -f "$WORK/$M.gguf" ]; then
    echo "--- $M ---"
    "$LP" -m "$WORK/$M.gguf" "${PPL[@]}" -c 512 --chunks 20 -f "$WORK/wikitext-test.txt" --kl-divergence --kl-divergence-base "$WORK/base-logits.bin" 2>&1 \
      | grep -A9 -E "KL divergence statistics|Perplexity statistics" | grep -vE "^--$" | head -24
  fi
done
echo "=== BENCH COMPLETE ==="