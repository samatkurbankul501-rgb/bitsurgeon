#!/usr/bin/env bash
# Robust model shard downloads via curl (HF Xet downloader stalls on this network).
set -uo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
cd "$BS/models"
for MODEL in Qwen3-1.7B Qwen3-8B; do
  echo "=== $MODEL ==="
  cd "$BS/models/$MODEL"
  SHARDS=$("$BS/.venv/bin/python" -c "
import json
wm = json.load(open('model.safetensors.index.json'))['weight_map']
print(' '.join(sorted(set(wm.values()))))
")
  for S in $SHARDS; do
    echo "$S"
  done | xargs -P 3 -I{} bash -c '
    curl -sL -C - --retry 10 --retry-delay 3 --speed-limit 2048 --speed-time 30 \
      -o "{}" "https://huggingface.co/Qwen/'"$MODEL"'/resolve/main/{}" \
      && echo "OK {}" || echo "FAIL {}"
  '
  "$BS/.venv/bin/python" -c "
import json, os
wm = json.load(open('model.safetensors.index.json'))['weight_map']
missing = [s for s in set(wm.values()) if not os.path.exists(s) or os.path.getsize(s) == 0]
assert not missing, f'missing: {missing}'
print('$MODEL shards complete')
"
done
echo "=== MODELS COMPLETE ==="