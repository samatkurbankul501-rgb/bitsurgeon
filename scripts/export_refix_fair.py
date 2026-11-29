"""Re-export 1.7B refix with the exact stock imatrix in an isolated recipe directory."""
import subprocess
from pathlib import Path
import yaml

from _paths import BS
W = BS / "work/Qwen3-1.7B"
D = W / "refix-fair-recipe"
D.mkdir(exist_ok=True)
r = yaml.safe_load((W / "recipe-refix.yaml").read_text())
(D / "recipe.yaml").write_text(yaml.safe_dump(r, sort_keys=False))
(D / "tensor-types.txt").write_text("".join(f"{n.replace('.', chr(92) + '.')}={q.lower()}\n" for n, q in sorted(r["tensors"].items())))
out = W / "bs-refix-fair.gguf"
p = subprocess.run([str(BS / "bs-src/target/release/bitsurgeon"), "export", str(W / "model-f16.gguf"),
                    "--recipe", str(D / "recipe.yaml"), "--llama-quantize", str(BS / "llama.cpp/build/bin/llama-quantize"),
                    "--out", str(out), "--imatrix", str(W / "imatrix16k.dat"), "--threads", "16"],
                   capture_output=True, text=True)
if "OK: all" not in p.stdout:
    raise SystemExit(p.stdout[-500:] + p.stderr[-500:])
print("=== REFIX-FAIR EXPORT COMPLETE ===", out.stat().st_size, flush=True)
