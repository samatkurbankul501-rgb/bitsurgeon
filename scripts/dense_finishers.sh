#!/usr/bin/env bash
# GPU2 finishers after surgical v2: final 8B speed/KLD tail + symmetric 1.7B stock held-out.
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
for i in $(seq 1 240); do grep -q "SURGICAL-COMPARE COMPLETE" "$BS/work/runs/surgical-v2.log" 2>/dev/null && break; sleep 20; done
grep -q "SURGICAL-COMPARE COMPLETE" "$BS/work/runs/surgical-v2.log" || { echo "surgical compare timeout"; exit 1; }
W8="$BS/work/Qwen3-8B"; W1="$BS/work/Qwen3-1.7B"
for M in bs-2opt stock-iq3_s; do
  echo "=== 8B single bench $M ==="
  "$BS/llama.cpp/build/bin/llama-bench" -m "$W8/$M.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -lm mmap -d 8192 -p 512 -n 128 -r 3 -o json 2>/dev/null > "$W8/final-bench-$M.json"
  "$BS/.venv/bin/python" -c "import json; [print('pp' if r.get('n_prompt',0)>0 else 'tg', round(r['avg_ts'],1),'tok/s') for r in json.load(open('$W8/final-bench-$M.json'))]"
  echo "=== 8B np8 batch $M ==="
  "$BS/.venv/bin/python" "$BS/batch_bench.py" "$W8/$M.gguf" 8095
  echo "=== 8B held-out KLD tail $M ==="
  "$BS/llama.cpp/build/bin/llama-perplexity" -m "$W8/$M.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 512 --chunks 8 -f "$W8/holdout.txt" --kl-divergence --kl-divergence-base "$W8/base-holdout.bin" 2>&1 | grep -E "Mean    KLD|99.9%   KLD" | head -2
done
echo "=== 1.7B stock Q4_K_M held-out ==="
"$BS/llama.cpp/build/bin/llama-perplexity" -m "$W1/stock-q4_k_m.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 512 --chunks 8 -f "$W1/holdout.txt" --kl-divergence --kl-divergence-base "$W1/base-holdout.bin" 2>&1 | grep -E "Mean    KLD|99.9%   KLD" | head -2
echo "=== DENSE-FINISHERS COMPLETE ==="