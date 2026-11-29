#!/usr/bin/env bash
# Serialize 30B base-logit repair behind active GPU evaluations, then equal-size and rescue.
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"; W="$BS/work/Qwen3-30B-A3B"; LP="$BS/llama.cpp/build/bin/llama-perplexity"
for P in ${1:-}; do
  if kill -0 "$P" 2>/dev/null; then tail --pid="$P" -f /dev/null; fi
done
BASE="$W/base-holdout-f16.bin"
if [ ! -s "$BASE" ]; then
  echo "=== regenerate missing F16 holdout base ==="
  CUDA_VISIBLE_DEVICES=0,1,2 "$LP" -m "$W/model-f16.gguf" -ngl 999 -sm layer -ts 0.38,0.24,0.38 -fa on -ctk q8_0 -ctv q8_0 \
    -c 512 --chunks 20 -f "$W/holdout.txt" --kl-divergence-base "$BASE" 2>&1 | tail -20
fi
[ -s "$BASE" ] || { echo "F16 holdout base still missing"; exit 1; }
"$BS/.venv/bin/python" - <<'PY'
import json
from pathlib import Path
w=Path.home()/"bitsurgeon/work/Qwen3-30B-A3B"
(w/"base-logits-ready.json").write_text(json.dumps({"base":"f16","search":str(w/"base-search-f16.bin"),"holdout":str(w/"base-holdout-f16.bin")}))
PY
CUDA_VISIBLE_DEVICES=2 "$BS/.venv/bin/python" "$BS/equalize_8b.py"
CUDA_VISIBLE_DEVICES=2 "$BS/.venv/bin/python" "$BS/eval_equal8b_bfcl.py"
for M in bs-quality stock-q3_k_m stock-iq3_xxs; do
  echo "--- $M HELDOUT $(stat -c %s "$W/$M.gguf") bytes ---"
  CUDA_VISIBLE_DEVICES=0 "$LP" -m "$W/$M.gguf" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 512 --chunks 8 \
    -f "$W/holdout.txt" --kl-divergence --kl-divergence-base "$BASE" 2>&1 | grep -E "Mean    KLD|99.9%   KLD"
done
echo "=== SOLVE30B COMPLETE ===" >> "$BS/work/runs/calib-solve30b.log"
bash "$BS/equal_size30b.sh"
CUDA_VISIBLE_DEVICES=0,1,2 "$BS/.venv/bin/python" "$BS/cluster2opt30b.py" recipe-equal.yaml bs-equal.gguf stock-q3_k_m.gguf
echo "=== FINISH30B COMPLETE ==="
