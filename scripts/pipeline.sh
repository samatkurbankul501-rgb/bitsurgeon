#!/usr/bin/env bash
# BitSurgeon end-to-end pipeline on the lab server.
# Usage: bash pipeline.sh <ModelDirName> <vram_gib> <ctx> [gpu]
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
CLI="$BS/bs-src/target/release/bitsurgeon"
LQ="$BS/llama.cpp/build/bin/llama-quantize"
GGML="$BS/llama.cpp/build/bin/libggml-base.so"
PY="$BS/.venv/bin/python"
MODEL="${1:-Qwen3-1.7B}"
VRAM="${2:-16}"
CTX="${3:-8192}"
GPU="${4:-1}"
WORK="$BS/work/$MODEL"
mkdir -p "$WORK"
export PATH="$BS/.venv/bin:$HOME/.cargo/bin:$PATH"

echo "=== [0] HF -> F16 GGUF ==="
if [ ! -f "$WORK/model-f16.gguf" ]; then
  "$PY" "$BS/llama.cpp/convert_hf_to_gguf.py" "$BS/models/$MODEL" --outfile "$WORK/model-f16.gguf" --outtype f16
fi

echo "=== [1] streaming fdiag (GPU $GPU) ==="
if [ ! -f "$WORK/fdiag/scores.json" ]; then
  cd "$BS/worker"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" -m bitsurgeon_worker.cli \
    --model "$BS/models/$MODEL" --wikitext --out "$WORK/fdiag" \
    --libggml "$GGML" --device cuda:0 --tokens 8192 --save-split
fi

echo "=== [2] imatrix -> stock format ==="
if [ -f "$WORK/fdiag/exp_imatrix.npz" ]; then
  "$PY" "$BS/imatrix_to_gguf.py" "$WORK/fdiag" "$WORK/imatrix.gguf"
  IMATRIX="$WORK/imatrix.gguf"
else
  "$PY" "$BS/imatrix_to_legacy.py" "$WORK/fdiag" "$WORK/imatrix.dat"
  IMATRIX="$WORK/imatrix.dat"
fi

echo "=== [3] preflight ==="
"$CLI" preflight "$WORK/model-f16.gguf" --vram-gib "$VRAM" --ctx "$CTX" --kv q8_0 --backend cuda --json "$WORK/preflight.json"

echo "=== [4] solve: quality / speed / long-ctx ==="
for P in quality speed long-ctx; do
  "$CLI" solve "$WORK/model-f16.gguf" --scores "$WORK/fdiag/scores.json" \
    --vram-gib "$VRAM" --ctx "$CTX" --kv q8_0 --backend cuda --profile "$P" \
    --out "$WORK/recipe-$P.yaml" --tensor-types "$WORK/tt-$P.txt" \
    || { echo "profile $P infeasible at ${VRAM} GiB (KV/compute reserve) — skipped"; continue; }
done

echo "=== [5] export quality + verify ==="
cp "$WORK/tt-quality.txt" "$WORK/tensor-types.txt"
"$CLI" export "$WORK/model-f16.gguf" --recipe "$WORK/recipe-quality.yaml" \
  --llama-quantize "$LQ" --out "$WORK/bs-quality.gguf" --imatrix "$IMATRIX" --threads 16

echo "=== [6] stock baselines ==="
for FT in q4_k_m q3_k_m; do
  if [ ! -f "$WORK/stock-$FT.gguf" ]; then
    "$LQ" "$WORK/model-f16.gguf" "$WORK/stock-$FT.gguf" "$FT" 16
  fi
done
echo "=== PIPELINE COMPLETE: $WORK ==="
ls -la "$WORK"/*.gguf