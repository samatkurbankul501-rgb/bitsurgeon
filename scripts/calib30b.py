"""30B-A3B per-format alpha calibration on 5 uniform points (search split).
Base reference = stock Q4_K_M (F16 60GB cannot fit V100); disclosed in output.
"""
import json
import os
import re
import subprocess
import time
import sys
from pathlib import Path

import numpy as np

from _paths import BS
W = BS / "work/Qwen3-30B-A3B"
LQ = BS / "llama.cpp/build/bin/llama-quantize"
LP = BS / "llama.cpp/build/bin/llama-perplexity"
PPL = ["-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]


def run(cmd, **kw):
    return subprocess.run([str(x) for x in cmd], capture_output=True, text=True, **kw)


def kld(model, text, base, chunks=8):
    r = run([LP, "-m", model, *PPL, "-c", "512", "--chunks", str(chunks), "-f", text,
             "--kl-divergence", "--kl-divergence-base", base])
    m = re.search(r"Mean\s+KLD:\s+([0-9.]+)", r.stdout + r.stderr)
    return float(m.group(1)) if m else float("inf")


sf = json.loads((W / "fdiag/scores.json").read_text())
scores = {t["name"]: {k.lower(): v for k, v in t["scores"].items()} for t in sf["tensors"]}
if not (W / "search.txt").exists():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(BS / "models/Qwen3-30B-A3B"))
    sp = np.load(W / "fdiag/split.npz")
    (W / "search.txt").write_text("\n\n".join(tok.decode(w, skip_special_tokens=True) for w in sp["search"]))
    (W / "holdout.txt").write_text("\n\n".join(tok.decode(w, skip_special_tokens=True) for w in sp["holdout"]))
def free_gpus():
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    out = []
    for line in r.stdout.splitlines():
        parts = line.split(",")
        if len(parts) == 2:
            out.append((int(parts[1]), int(parts[0])))
    return [i for _, i in sorted(out, reverse=True)]

def wait_three_gpus():
    for _ in range(30):
        gpus = free_gpus()
        if len(gpus) >= 3:
            r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True)
            free = {int(l.split(",")[0]): int(l.split(",")[1]) for l in r.stdout.splitlines() if "," in l}
            if all(free.get(g, 0) >= 23000 for g in gpus[:3]):
                return gpus[:3]
        time.sleep(10)
    return []

def valid_base(path):
    return path.exists() and path.stat().st_size > 0


def generate_base(model, text, out, gpus):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus))}
    r = run([LP, "-m", model, *PPL, "-ngl", "999", "-sm", "layer",
             "-c", "512", "--chunks", "20", "-f", text, "--kl-divergence-base", out], env=env)
    if r.returncode != 0 or not valid_base(out):
        raise RuntimeError(f"base logits generation failed for {text}: {r.stderr[-1000:]}")


base_search = W / "base-search-f16.bin"
base_holdout = W / "base-holdout-f16.bin"
base_label = "f16"
if valid_base(base_search) or valid_base(base_holdout):
    gpus3 = wait_three_gpus()
    if len(gpus3) != 3:
        raise RuntimeError("F16 base requires three GPUs with at least 23 GiB free each")
    if not valid_base(base_search):
        generate_base(W / "model-f16.gguf", W / "search.txt", base_search, gpus3)
    if not valid_base(base_holdout):
        generate_base(W / "model-f16.gguf", W / "holdout.txt", base_holdout, gpus3)
else:
    gpus3 = wait_three_gpus()
    if len(gpus3) == 3:
        try:
            generate_base(W / "model-f16.gguf", W / "search.txt", base_search, gpus3)
            generate_base(W / "model-f16.gguf", W / "holdout.txt", base_holdout, gpus3)
        except RuntimeError:
            base_search.unlink(missing_ok=True)
            base_holdout.unlink(missing_ok=True)
            base_label = "q8_0"
    else:
        base_label = "q8_0"
    if base_label == "q8_0":
        base_search = W / "base-search-q8.bin"
        base_holdout = W / "base-holdout-q8.bin"
        q8 = W / "base-q8.gguf"
        try:
            if not q8.exists():
                r = run([LQ, W / "model-f16.gguf", q8, "q8_0", "16"])
                if r.returncode != 0:
                    raise RuntimeError(r.stderr[-1000:])
            gpus2 = free_gpus()[:2]
            if len(gpus2) != 2:
                raise RuntimeError("Q8_0 base requires two GPUs")
            if not valid_base(base_search):
                generate_base(q8, W / "search.txt", base_search, gpus2)
            if not valid_base(base_holdout):
                generate_base(q8, W / "holdout.txt", base_holdout, gpus2)
        finally:
            q8.unlink(missing_ok=True)
if not valid_base(base_search) or not valid_base(base_holdout):
    raise RuntimeError("base logits are incomplete")
(W / "base-logits-ready.json").write_text(json.dumps({"base": base_label, "search": str(base_search), "holdout": str(base_holdout)}))
uni, sum_s = {}, {}
for f in ["q4_k", "iq3_s", "q3_k", "q2_k", "iq2_xxs"]:
    out = W / f"uni30b-{f}.gguf"
    if not out.exists():
        tt = W / "tt-uniform.txt"
        tt.write_text("".join(f"{n.replace('.', chr(92)+'.')}={f}\n" for n in scores))
        run([LQ, "--tensor-type-file", tt, "--imatrix", W / "imatrix.gguf",
             W / "model-f16.gguf", out, "q8_0", "16"])
    uni[f] = kld(out, W / "search.txt", base_search)
    sum_s[f] = sum(scores[n][f] for n in scores if f in scores[n])
    print(f"uniform {f}: KLD={uni[f]:.6f} sumS={sum_s[f]:.6g}", flush=True)
    out.unlink(missing_ok=True)
fin = {f: uni[f] / sum_s[f] for f in uni if np.isfinite(uni[f]) and sum_s[f] > 0}
amax = max(fin.values())
alpha = {f: fin.get(f, 3.0 * amax) for f in uni}
mk = max(uni[f] for f in fin)
best = None
for c in np.linspace(mk * 1.05, mk * 8, 400):
    err = 0.0
    for f in fin:
        logprod = sum(np.log1p(-min(alpha[f] * scores[n][f] / c, 0.999)) for n in scores if f in scores[n])
        err += (c * (1 - np.exp(logprod)) - uni[f]) ** 2
    if best is None or err < best[0]:
        best = (err, float(c))
cal = {"c": best[1], "generator": "linear", "alpha_by_format": alpha, "alpha_by_tier": {},
       "base_reference": base_label, "uniform_kld": uni}
(W / "calib30b.json").write_text(json.dumps(cal, indent=1))
print("CALIB30B", json.dumps(cal), flush=True)
print("=== CALIB30B COMPLETE ===", flush=True)