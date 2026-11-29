#!/usr/bin/env bash
# Automatic Qwen3-30B-A3B pipeline with HARD Kill Gate #1 (per-expert byte identity, 9 formats).
# Adaptation disclosed: stock reference needs a GGUF, so convert precedes the gate; the gate
# still blocks the FULL fdiag + safetensors deletion until 9/9 IDENTICAL on both 3D tensors.
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
CLI="$BS/bs-src/target/release/bitsurgeon"
LQ="$BS/llama.cpp/build/bin/llama-quantize"
LP="$BS/llama.cpp/build/bin/llama-perplexity"
PY="$BS/.venv/bin/python"
W="$BS/work/Qwen3-30B-A3B"
mkdir -p "$W"
for i in $(seq 1 360); do
  grep -q "MODEL VERIFIED: Qwen3-30B-A3B" "$BS/work/runs/dl30b.log" 2>/dev/null && break
  sleep 20
done
grep -q "MODEL VERIFIED: Qwen3-30B-A3B" "$BS/work/runs/dl30b.log" || { echo "dl30b not verified"; exit 1; }

echo "=== convert f16 ==="
[ -f "$W/model-f16.gguf" ] || "$PY" "$BS/llama.cpp/convert_hf_to_gguf.py" "$BS/models/Qwen3-30B-A3B" --outfile "$W/model-f16.gguf" --outtype f16

echo "=== short fdiag for per-expert imatrix ==="
cd "$BS/worker"
if [ ! -f "$W/fdiag-short/exp_imatrix.npz" ]; then
  CUDA_VISIBLE_DEVICES=1 BS_CHUNK=4 PYTHONUNBUFFERED=1 "$PY" -m bitsurgeon_worker.cli \
    --model "$BS/models/Qwen3-30B-A3B" --wikitext --out "$W/fdiag-short" \
    --libggml "$BS/llama.cpp/build/bin/libggml-base.so" --device cuda:0 --tokens 2048
fi
"$PY" "$BS/imatrix_to_gguf.py" "$W/fdiag-short" "$W/imatrix-short.gguf"

echo "=== KILL GATE 1: per-expert byte identity, 9 formats x 2 tensors ==="
PASS=1
for F in q8_0 q6_k q5_k q4_k q3_k q2_k iq2_xxs iq3_s iq4_xs; do
  for T in blk.0.ffn_gate_exps.weight blk.0.ffn_down_exps.weight; do
    printf '%s=%s\n' "$(echo "$T" | sed 's/\./\\./g')" "$F" > "$W/tt-gate.txt"
    "$LQ" --tensor-type-file "$W/tt-gate.txt" --imatrix "$W/imatrix-short.gguf" \
      "$W/model-f16.gguf" "$W/ref30b.gguf" q8_0 16 > /dev/null 2>&1
    if "$PY" "$BS/byte_identity.py" --expert1 "$F" "$T" ref30b.gguf 2>&1 | grep -q IDENTICAL; then
      echo "  GATE OK $F $T"
    else
      echo "  GATE FAIL $F $T"; PASS=0
    fi
    rm -f "$W/ref30b.gguf"
  done
done
[ "$PASS" = "1" ] || { echo "KILL GATE 1 FAILED — stopping before full fdiag"; exit 1; }
echo "KILL GATE 1: 18/18 IDENTICAL"

echo "=== full fdiag (FP16 + per-layer k_l, mix corpus) ==="
CUDA_VISIBLE_DEVICES=1 BS_CHUNK=4 PYTHONUNBUFFERED=1 "$PY" -m bitsurgeon_worker.cli \
  --model "$BS/models/Qwen3-30B-A3B" --domain "$BS/work/mix-domain.jsonl" --anchor-frac 0.4 \
  --out "$W/fdiag" --libggml "$BS/llama.cpp/build/bin/libggml-base.so" --device cuda:0 \
  --tokens 16384 --save-split
"$PY" "$BS/imatrix_to_gguf.py" "$W/fdiag" "$W/imatrix.gguf"
"$CLI" preflight "$W/model-f16.gguf" --vram-gib 15 --ctx 8192 --kv q8_0 --probe-vram \
  --llama-bench "$BS/llama.cpp/build/bin/llama-bench" | grep -E "probe|weights left|MoE"

echo "=== free 60 GB safetensors (mandatory validation) ==="
bash "$BS/cleanup_30b.sh"
df -h / | tail -1

echo "=== solve @15 GiB (T4 imitation) + export + stocks ==="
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

echo "=== held-out KLD (base reference = Q4_K_M, disclosed: F16 60GB exceeds V100) ==="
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