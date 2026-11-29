#!/usr/bin/env bash
# token_embd IQ3_S contract + Laplace prior mass audit after honest fdiag.
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
W="$BS/work/Qwen3-8B"
for i in $(seq 1 120); do
  [ -f "$W/fdiag/scores.json" ] && [ -f "$W/fdiag/run_meta.json" ] && break
  sleep 15
done
[ -f "$W/fdiag/scores.json" ] || { echo "fdiag timeout"; exit 1; }
"$BS/.venv/bin/python" - <<'EOF'
import json, numpy as np
W="$BS/work/Qwen3-8B/fdiag/"
meta=json.load(open(W+"run_meta.json"))
z=np.load(W+"imatrix.npz")["token_embd.weight"]
print("token_embd imatrix:", z.shape, "min/max", float(z.min()), float(z.max()), "n_tokens", meta["loss_tokens"])
print("emb_prior_stats:", meta.get("emb_prior_stats"))
EOF
"$BS/.venv/bin/python" "$BS/imatrix_to_gguf.py" "$W/fdiag" "$W/imatrix.gguf"
printf 'token_embd\\.weight=iq3_s\n' > "$W/tt-token.yaml"
"$BS/llama.cpp/build/bin/llama-quantize" --tensor-type-file "$W/tt-token.yaml" --imatrix "$W/imatrix.gguf" \
  "$W/model-f16.gguf" "$W/ref-token-iq3s.gguf" q8_0 16 > /dev/null 2>&1
NCALL=$("$BS/.venv/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["loss_tokens"])' "$W/fdiag/run_meta.json")
BS_WORK_MODEL=Qwen3-8B "$BS/.venv/bin/python" "$BS/byte_identity.py" iq3_s token_embd.weight "$NCALL" "$W/ref-token-iq3s.gguf" 2>&1 | tail -4
echo "=== TOKEN-EMBD-CONTRACT COMPLETE ==="