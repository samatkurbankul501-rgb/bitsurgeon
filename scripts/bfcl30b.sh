#!/usr/bin/env bash
# 30B BFCL v4: cache F16 base on 3 GPUs, then equal-size vs stock Q3_K_M on GPU0/1.
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"; W="$BS/work/Qwen3-30B-A3B"; PY="$BS/.venv/bin/python"
LIMIT="${BFCL30B_LIMIT:-0}"; STRAT="${BFCL30B_STRATIFIED:-0}"
for P in ${1:-}; do
  if kill -0 "$P" 2>/dev/null; then tail --pid="$P" -f /dev/null; fi
done
for i in $(seq 1 360); do
  a=0; b=0; c=0
  grep -q "EQUAL-SIZE30B COMPLETE" "$BS/work/runs/finish30b5.log" 2>/dev/null && a=1
  grep -q "BFCL-FINAL-COMPLETE" "$BS/work/runs/bfcl-final8b.log" 2>/dev/null && b=1
  grep -q "DENSE-FINISHERS COMPLETE" "$BS/work/runs/dense-finishers.log" 2>/dev/null && c=1
  [ "$a$b$c" = "111" ] && break
  sleep 20
done
[ "$a$b$c" = "111" ] || { echo "GPU predecessors not complete"; exit 1; }
for MODE in off on; do
  echo "=== cache F16 base 30B $MODE ==="
  if [ ! -s "$W/bfcl-base30b-$MODE.json" ] || [ "${BS_FORCE_BASE_CACHE:-0}" = 1 ]; then
    CUDA_VISIBLE_DEVICES=0,1,2 BS_NGPU_LAYERS=999 BS_CTX=32768 BS_NP=4 BS_STRATIFIED="$STRAT" "$PY" "$BS/bfcl_cache_base30b.py" "$MODE" "$LIMIT"
  fi
  pids=()
  for Q in bs-equal stock-q3_k_m; do
    (
      CUDA_VISIBLE_DEVICES=$([ "$Q" = "bs-equal" ] && echo 0 || echo 1) \
      BS_CTX=32768 BS_NP=4 BS_PORT=$([ "$Q" = "bs-equal" ] && echo 8096 || echo 8097) BS_SKIP_AUTOBUMP=1 \
      BS_BASE_CACHE="$W/bfcl-base30b-$MODE.json" BS_OUTPUT_TAG="$Q-30b" BS_OUT_DIR="$W/bfcl-30b-$Q" BS_STRATIFIED="$STRAT" \
      "$PY" "$BS/bfcl_runner.py" "$W" "$MODE" "$LIMIT" "$Q.gguf"
    ) &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
done
for pair in "0 bs-equal" "1 stock-q3_k_m"; do
  set -- $pair; GPU=$1; M=$2
  echo "=== 30B single bench $M ==="
  CUDA_VISIBLE_DEVICES=$GPU "$BS/llama.cpp/build/bin/llama-bench" -m "$W/$M.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -lm mmap -d 8192 -p 512 -n 128 -r 3 -o json 2>/dev/null > "$W/final-bench-$M.json"
  echo "=== 30B np8 batch $M ==="
  CUDA_VISIBLE_DEVICES=$GPU BS_BATCH_CTX=32768 "$PY" "$BS/batch_bench.py" "$W/$M.gguf" 8095
done
echo "=== BFCL30B COMPLETE ==="