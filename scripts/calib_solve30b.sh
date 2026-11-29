#!/usr/bin/env bash
# After validated 30B fdiag + safetensors cleanup: mandatory alpha calibration, then solve @15 GiB.
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
W="$BS/work/Qwen3-30B-A3B"
CLI="$BS/bs-src/target/release/bitsurgeon"
LQ="$BS/llama.cpp/build/bin/llama-quantize"
LP="$BS/llama.cpp/build/bin/llama-perplexity"
for i in $(seq 1 120); do [ -f "$W/validation.json" ] && break; sleep 20; done
[ -f "$W/validation.json" ] || { echo "validation timeout"; exit 1; }
echo "=== alpha calibration 30B (5 uniform points) ==="
CUDA_VISIBLE_DEVICES=0 "$BS/.venv/bin/python" "$BS/calib30b.py"
echo "=== solve @15 GiB with calib-fit + probe-vram ==="
for P in quality speed; do
  BS_PROBE_GPU=0 "$CLI" solve "$W/model-f16.gguf" --scores "$W/fdiag/scores.json" \
    --vram-gib 15 --ctx 8192 --kv q8_0 --backend cuda --profile "$P" --hw-profile "$([ "$P" = speed ] && echo cuda-batch || echo cuda-single)" \
    --calib-fit "$W/calib30b.json" --probe-vram --llama-bench "$BS/llama.cpp/build/bin/llama-bench" \
    --out "$W/recipe-$P.yaml" --tensor-types "$W/tt-$P.txt"
done
cp "$W/tt-quality.txt" "$W/tensor-types.txt"
"$CLI" export "$W/model-f16.gguf" --recipe "$W/recipe-quality.yaml" --llama-quantize "$LQ" \
  --out "$W/bs-quality.gguf" --imatrix "$W/imatrix.gguf" --threads 16 | grep -E "OK:|DEVIATIONS"
for FT in q3_k_m iq3_xxs; do
  [ -f "$W/stock-$FT.gguf" ] || "$LQ" --imatrix "$W/imatrix.gguf" "$W/model-f16.gguf" "$W/stock-$FT.gguf" "$FT" 16 2>&1 | tail -1
  sha256sum "$W/imatrix.gguf" > "$W/stock-$FT.imatrix.sha256"
done
BASE_HOLDOUT="$W/base-holdout-f16.bin"; [ -f "$BASE_HOLDOUT" ] || BASE_HOLDOUT="$W/base-holdout-q8.bin"
for M in bs-quality stock-q3_k_m stock-iq3_xxs; do
  [ -f "$W/$M.gguf" ] || continue
  CUDA_VISIBLE_DEVICES=0 "$LP" -m "$W/$M.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 512 --chunks 8 -f "$W/holdout.txt" --kl-divergence --kl-divergence-base "$BASE_HOLDOUT" 2>&1 | grep -E "Mean    KLD" | sed "s/^/  $M HELDOUT /"
done
echo "=== SOLVE30B COMPLETE ==="