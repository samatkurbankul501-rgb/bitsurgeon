#!/usr/bin/env bash
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"; W="$BS/work/Qwen3-8B"
for P in "$@"; do
  if kill -0 "$P" 2>/dev/null; then tail --pid="$P" -f /dev/null; fi
done
for M in bs-2opt-equal-ffn stock-iq3_s; do
  echo "=== 8B final single $M ==="
  CUDA_VISIBLE_DEVICES=2 "$BS/llama.cpp/build/bin/llama-bench" -m "$W/$M.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -lm mmap \
    -d 8192 -p 512 -n 128 -r 3 -o json > "$W/final-bench-$M.json"
  echo "=== 8B final np8 $M ==="
  CUDA_VISIBLE_DEVICES=2 BS_BATCH_CTX=32768 "$BS/.venv/bin/python" "$BS/batch_bench.py" "$W/$M.gguf" 8095
done
echo "=== FINAL-8B-BENCH COMPLETE ==="
