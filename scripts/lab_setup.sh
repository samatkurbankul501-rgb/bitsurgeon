#!/usr/bin/env bash
# BitSurgeon lab setup — user-local, no sudo, does not touch other users' services.
set -euo pipefail
BS="${BITSURGEON_ROOT:-$HOME/bitsurgeon}"
mkdir -p "$BS/models" "$BS/work" "$BS/logs"
cd "$BS"

echo "=== [1/6] uv ==="
if [ ! -x "$HOME/.local/bin/uv" ]; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
export PATH="$HOME/.local/bin:$PATH"
uv --version

echo "=== [2/6] python 3.12 + torch cu124 (sm70) ==="
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/bin/python transformers safetensors accelerate numpy sentencepiece cmake ninja huggingface_hub
export PATH="$BS/.venv/bin:$PATH"
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available())"

echo "=== [3/6] rust ==="
if [ ! -x "$HOME/.cargo/bin/cargo" ]; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
fi
"$HOME/.cargo/bin/cargo" --version

echo "=== [4/6] llama.cpp clone ==="
if [ ! -d llama.cpp ]; then git clone --depth 1 https://github.com/ggml-org/llama.cpp; fi
cd llama.cpp
git log -1 --format='%h %ci %s'

echo "=== [5/6] llama.cpp build (CUDA sm70, shared libs) ==="
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j 16 --target llama-quantize llama-bench llama-server llama-perplexity llama-imatrix ggml
ls -la build/bin/ | head -20

echo "=== [6/6] models ==="
cd "$BS"
.venv/bin/python - <<'EOF'
from huggingface_hub import snapshot_download
for repo in ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B"]:
    name = repo.split("/")[-1]
    print("downloading", repo, flush=True)
    snapshot_download(repo, local_dir=f"models/{name}")
    print("done", name, flush=True)
EOF
echo "=== SETUP COMPLETE ==="