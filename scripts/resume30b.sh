#!/usr/bin/env bash
# Resume 30B after router-default fix; reuse completed alpha calibration.
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"; W="$BS/work/Qwen3-30B-A3B"; CLI="$BS/bs-src/target/release/bitsurgeon"; LQ="$BS/llama.cpp/build/bin/llama-quantize"; LP="$BS/llama.cpp/build/bin/llama-perplexity"
echo "=== solve @15 GiB (router F32 fix) ==="
for P in quality speed; do
  BS_PROBE_GPU=0 "$CLI" solve "$W/model-f16.gguf" --scores "$W/fdiag/scores.json" --vram-gib 15 --ctx 8192 \
    --kv q8_0 --backend cuda --profile "$P" --hw-profile "$([ "$P" = speed ] && echo cuda-batch || echo cuda-single)" \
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
BASE="$W/base-holdout-f16.bin"; [ -f "$BASE" ] || BASE="$W/base-holdout-q8.bin"
for M in bs-quality stock-q3_k_m stock-iq3_xxs; do
  [ -f "$W/$M.gguf" ] || continue
  CUDA_VISIBLE_DEVICES=0 "$LP" -m "$W/$M.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 512 --chunks 8 -f "$W/holdout.txt" --kl-divergence --kl-divergence-base "$BASE" 2>&1 | grep -E "Mean    KLD" | sed "s/^/  $M HELDOUT /"
done
echo "=== SOLVE30B COMPLETE ==="