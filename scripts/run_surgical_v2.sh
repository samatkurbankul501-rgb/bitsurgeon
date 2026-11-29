#!/usr/bin/env bash
# Run failed-only v2 after naive replay finishes; keep both as mechanism ablation.
set -uo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
for i in $(seq 1 120); do
  grep -q "SURGICAL-REPLAY COMPLETE" "$BS/work/runs/surgical-replay.log" 2>/dev/null && break
  sleep 15
done
grep -q "SURGICAL-REPLAY COMPLETE" "$BS/work/runs/surgical-replay.log" || { echo "naive replay timeout"; exit 1; }
for i in $(seq 1 240); do [ -f "$BS/work/Qwen3-30B-A3B/base-logits-ready.json" ] && break; sleep 20; done
[ -f "$BS/work/Qwen3-30B-A3B/base-logits-ready.json" ] || { echo "30B base logits not ready"; exit 1; }
CUDA_VISIBLE_DEVICES=2 "$BS/.venv/bin/python" "$BS/fetch_base_targets.py"
CUDA_VISIBLE_DEVICES=2 "$BS/.venv/bin/python" "$BS/surgical_replay_v2.py"
CUDA_VISIBLE_DEVICES=2 "$BS/.venv/bin/python" "$BS/compare_surgical.py"
echo "=== SURGICAL-V2-CHAIN COMPLETE ==="