#!/usr/bin/env bash
# Wait for Qwen3-1.7B shards (curl OK markers), then run the full pipeline on GPU 1.
set -uo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
LOG="$BS/models-download.log"
for i in $(seq 1 240); do
  n=$(grep -c "OK model-.*of-00002.safetensors" "$LOG" 2>/dev/null || true)
  if [ "$n" -ge 2 ]; then
    echo "1.7B shards complete, starting pipeline"
    bash "$BS/pipeline.sh" Qwen3-1.7B 16 8192 1
    exit $?
  fi
  sleep 15
done
echo "TIMEOUT waiting for 1.7B"
exit 1