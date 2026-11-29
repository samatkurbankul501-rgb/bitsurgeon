#!/usr/bin/env bash
# After Qwen3-8B download verifies: full pipeline at 5 GiB VRAM (sub-4-bit zone), GPU 2.
set -uo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
for i in $(seq 1 360); do
  if grep -q "MODEL VERIFIED: Qwen3-8B" "$BS/download-8b.log" 2>/dev/null; then
    echo "8B verified, starting pipeline @ 5 GiB"
    bash "$BS/pipeline.sh" Qwen3-8B 5 8192 2
    exit $?
  fi
  if grep -qE "^FAIL" "$BS/download-8b.log" 2>/dev/null; then
    echo "8B download failed"; exit 1
  fi
  sleep 20
done
echo TIMEOUT; exit 1