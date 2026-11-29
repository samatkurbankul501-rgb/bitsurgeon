#!/usr/bin/env bash
# Robust single-model download: small files + shards via curl, verified with safetensors.
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
MODEL="${1:?usage: download_model.sh <Qwen3-8B>}"
DIR="$BS/models/$MODEL"
mkdir -p "$DIR"
cd "$DIR"
BASE="https://huggingface.co/Qwen/$MODEL/resolve/main"
for F in config.json generation_config.json model.safetensors.index.json tokenizer.json tokenizer_config.json vocab.json merges.txt; do
  if [ ! -s "$F" ]; then
    curl -sfL --retry 5 --retry-delay 2 -o "$F" "$BASE/$F" || echo "skip optional $F"
  fi
done
SHARDS=$("$BS/.venv/bin/python" -c "
import json
wm = json.load(open('model.safetensors.index.json'))['weight_map']
print(' '.join(sorted(set(wm.values()))))
")
echo "$SHARDS" | tr ' ' '\n' | xargs -P 3 -I{} bash -c '
  curl -sfL -C - --retry 10 --retry-delay 3 --speed-limit 2048 --speed-time 30 \
    -o "{}" "'"$BASE"'/{}" && echo "OK {}" || { echo "FAIL {}"; exit 1; }
'
"$BS/.venv/bin/python" -c "
import json
from safetensors import safe_open
wm = json.load(open('model.safetensors.index.json'))['weight_map']
for s in sorted(set(wm.values())):
    with safe_open(s, framework='pt') as f:
        n = len(f.keys())
    print(f'verified {s}: {n} tensors')
print('MODEL VERIFIED: $MODEL')
"