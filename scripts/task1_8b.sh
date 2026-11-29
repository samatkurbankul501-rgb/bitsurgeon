#!/usr/bin/env bash
# Task 1: 8B speed-profile vs I-quant asymmetry + equal-size IQ3_S + held-out control for 1.7B winners.
set -uo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
CLI="$BS/bs-src/target/release/bitsurgeon"
LQ="$BS/llama.cpp/build/bin/llama-quantize"
LB="$BS/llama.cpp/build/bin/llama-bench"
LP="$BS/llama.cpp/build/bin/llama-perplexity"
PY="$BS/.venv/bin/python"
W8="$BS/work/Qwen3-8B"; W1="$BS/work/Qwen3-1.7B"
export CUDA_VISIBLE_DEVICES=2
PPL=(-ngl 99 -fa on -ctk q8_0 -ctv q8_0)

echo "=== exports ==="
cp "$W8/tt-speed.txt" "$W8/tensor-types.txt"
"$CLI" export "$W8/model-f16.gguf" --recipe "$W8/recipe-speed.yaml" --llama-quantize "$LQ" \
  --out "$W8/bs-speed.gguf" --imatrix "$W8/imatrix.dat" --threads 16 | grep -E "OK:|DEVIATIONS"
if [ ! -f "$W8/stock-iq3_s.gguf" ]; then
  "$LQ" --imatrix "$W8/imatrix.dat" "$W8/model-f16.gguf" "$W8/stock-iq3_s.gguf" iq3_s 16 2>&1 | tail -1
fi

echo "=== bench + KLD (8B) ==="
for M in bs-quality bs-speed stock-iq3_s stock-q3_k_m; do
  [ -f "$W8/$M.gguf" ] || continue
  "$LB" -m "$W8/$M.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -lm mmap -d 8192 -p 512 -n 128 -r 3 -o json 2>/dev/null > "$W8/bench-$M.json"
  "$PY" -c "
import json
for r in json.load(open('$W8/bench-$M.json')):
    k='pp' if r.get('n_prompt',0)>0 else 'tg'
    print(f'  $M {k}={r[\"avg_ts\"]:.1f} tok/s size={r[\"model_size\"]/2**30:.2f} GiB')
"
  "$LP" -m "$W8/$M.gguf" "${PPL[@]}" -c 512 --chunks 20 -f "$W8/wikitext-test.txt" \
    --kl-divergence --kl-divergence-base "$W8/base-logits.bin" 2>&1 | grep -E "Mean    KLD" | sed "s/^/  $M /"
done

echo "=== held-out control (1.7B winners, untouched split) ==="
if [ ! -f "$W1/holdout.txt" ]; then
  "$PY" -c "
import numpy as np
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('$BS/models/Qwen3-1.7B')
sp = np.load('$W1/fdiag16k/split.npz')
open('$W1/holdout.txt','w').write('\n\n'.join(tok.decode(w, skip_special_tokens=True) for w in sp['holdout']))
print('holdout windows:', len(sp['holdout']))
"
fi
if [ ! -f "$W1/base-holdout.bin" ]; then
  "$LP" -m "$W1/model-f16.gguf" "${PPL[@]}" -c 512 --chunks 8 -f "$W1/holdout.txt" --kl-divergence-base "$W1/base-holdout.bin" 2>&1 | tail -1
fi
for M in bs-refix bs-2opt; do
  [ -f "$W1/$M.gguf" ] || continue
  "$LP" -m "$W1/$M.gguf" "${PPL[@]}" -c 512 --chunks 8 -f "$W1/holdout.txt" \
    --kl-divergence --kl-divergence-base "$W1/base-holdout.bin" 2>&1 | grep -E "Mean    KLD" | sed "s/^/  $M HELDOUT /"
done
echo "=== TASK1 COMPLETE ==="