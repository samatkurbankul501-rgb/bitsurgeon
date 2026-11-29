#!/usr/bin/env bash
# Safe 30B cleanup: validation is mandatory; no rm on failure.
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
W="$BS/work/Qwen3-30B-A3B"
"$BS/.venv/bin/python" "$BS/validate_30b.py"
[ -f "$W/fdiag/scores.json" ] && [ -f "$W/imatrix.gguf" ] && [ -f "$W/model-f16.gguf" ]
rm -f "$BS/models/Qwen3-30B-A3B/"*.safetensors
df -h / | tail -1