#!/usr/bin/env bash
# Post-gate Qwen3-30B-A3B pipeline (18/18 already green; layer probe passed).
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
CLI="$BS/bs-src/target/release/bitsurgeon"
LQ="$BS/llama.cpp/build/bin/llama-quantize"
LP="$BS/llama.cpp/build/bin/llama-perplexity"
PY="$BS/.venv/bin/python"
W="$BS/work/Qwen3-30B-A3B"
cd "$BS/worker"
echo "=== full fdiag FP32 + per-layer k_l + mix corpus ==="
CUDA_VISIBLE_DEVICES=1 BS_F32=1 BS_CHUNK=4 PYTHONUNBUFFERED=1 "$PY" -m bitsurgeon_worker.cli \
  --model "$BS/models/Qwen3-30B-A3B" --domain "$BS/work/mix-domain.jsonl" --anchor-frac 0.4 \
  --out "$W/fdiag" --libggml "$BS/llama.cpp/build/bin/libggml-base.so" --device cuda:0 \
  --tokens 16384 --save-split
"$PY" "$BS/imatrix_to_gguf.py" "$W/fdiag" "$W/imatrix.gguf"
"$CLI" preflight "$W/model-f16.gguf" --vram-gib 15 --ctx 8192 --kv q8_0 --probe-vram \
  --llama-bench "$BS/llama.cpp/build/bin/llama-bench" | grep -E "probe|weights left|MoE"
bash "$BS/cleanup_30b.sh"
df -h / | tail -1
echo "=== solve @15 GiB + export + stocks ==="
for P in quality speed; do
  "$CLI" solve "$W/model-f16.gguf" --scores "$W/fdiag/scores.json" --vram-gib 15 --ctx 8192 \
    --kv q8_0 --backend cuda --profile "$P" --probe-vram --llama-bench "$BS/llama.cpp/build/bin/llama-bench" \
    --out "$W/recipe-$P.yaml" --tensor-types "$W/tt-$P.txt" || echo "profile $P infeasible — skipped"
done
cp "$W/tt-quality.txt" "$W/tensor-types.txt"
"$CLI" export "$W/model-f16.gguf" --recipe "$W/recipe-quality.yaml" --llama-quantize "$LQ" \
  --out "$W/bs-quality.gguf" --imatrix "$W/imatrix.gguf" --threads 16 | grep -E "OK:|DEVIATIONS"
for FT in q3_k_m iq3_xxs; do
  [ -f "$W/stock-$FT.gguf" ] || "$LQ" --imatrix "$W/imatrix.gguf" "$W/model-f16.gguf" "$W/stock-$FT.gguf" "$FT" 16 2>&1 | tail -1
done
[ -f "$W/stock-q4_k_m.gguf" ] || "$LQ" "$W/model-f16.gguf" "$W/stock-q4_k_m.gguf" q4_k_m 16 2>&1 | tail -1
echo "=== held-out KLD (base reference Q4_K_M, disclosed) ==="
if [ ! -f "$W/holdout.txt" ]; then
  "$PY" -c "
import numpy as np
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('$BS/models/Qwen3-30B-A3B')
sp = np.load('$W/fdiag/split.npz')
open('$W/holdout.txt','w').write('\n\n'.join(tok.decode(w, skip_special_tokens=True) for w in sp['holdout']))
"
fi
if [ ! -f "$W/base-holdout.bin" ]; then
  CUDA_VISIBLE_DEVICES=2 "$LP" -m "$W/stock-q4_k_m.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 512 --chunks 8 -f "$W/holdout.txt" --kl-divergence-base "$W/base-holdout.bin" 2>&1 | tail -1
fi
for M in bs-quality stock-q3_k_m stock-iq3_xxs; do
  [ -f "$W/$M.gguf" ] || continue
  CUDA_VISIBLE_DEVICES=2 "$LP" -m "$W/$M.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 512 --chunks 8 -f "$W/holdout.txt" --kl-divergence --kl-divergence-base "$W/base-holdout.bin" 2>&1 | grep -E "Mean    KLD" | sed "s/^/  $M HELDOUT /"
done
echo "=== PIPELINE30B COMPLETE ==="