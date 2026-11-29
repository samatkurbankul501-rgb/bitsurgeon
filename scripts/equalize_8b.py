"""Spend the exact remaining 8B byte budget on one-step quality upgrades; never pad or overwrite bs-2opt."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

from _paths import BS
sys.path.insert(0, str(BS / "llama.cpp/gguf-py"))
from gguf import GGUFReader  # noqa: E402
W = BS / "work/Qwen3-8B"
CLI = BS / "bs-src/target/release/bitsurgeon"
LQ = BS / "llama.cpp/build/bin/llama-quantize"
LP = BS / "llama.cpp/build/bin/llama-perplexity"
BPW = {"iq2_xxs": 2.0625, "q2_k": 2.625, "iq3_s": 3.4375, "q3_k": 3.4375,
       "iq4_xs": 4.25, "q4_k": 4.5, "q5_k": 5.5, "q6_k": 6.5625, "q8_0": 8.5}
ORDER = sorted(BPW, key=lambda k: BPW[k])
suffix = os.environ.get("BS_EQUAL_SUFFIX", "")
roles = tuple(filter(None, os.environ.get("BS_EQUAL_ROLES", "").split(",")))
rec = yaml.safe_load((W / "recipe-2opt.yaml").read_text())
tmap = dict(rec["tensors"])
sf = json.loads((W / "fdiag/scores.json").read_text())["tensors"]
scores = {t["name"]: {k.lower(): v for k, v in t["scores"].items()} for t in sf}
numel = {t["name"]: t["numel"] for t in sf}
start = W / "bs-2opt.gguf"
stock = W / "stock-iq3_s.gguf"
target = stock.stat().st_size - start.stat().st_size
candidates = []
for t in sf:
    n = t["name"]
    if roles and not any(f".{role}." in n for role in roles):
        continue
    cur = tmap[n].lower()
    if cur not in ORDER:
        continue
    nxt = next((f for f in ORDER[ORDER.index(cur) + 1:] if f in scores[n]), None)
    if not nxt:
        continue
    block = 32 if nxt in ("q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "iq4_nl") else 256
    if t["ne0"] % block:
        continue
    cost = int(round((BPW[nxt] - BPW[cur]) * t["numel"] / 8))
    if cost <= 0 or cost > target:
        continue
    gain = scores[n][cur] - scores[n][nxt]
    candidates.append((gain / cost, n, nxt.upper(), cost, gain))
candidates.sort(reverse=True)
remaining = target
changes = []
for _, n, nxt, cost, gain in candidates:
    if cost <= remaining:
        tmap[n] = nxt
        remaining -= cost
        changes.append({"name": n, "to": nxt, "bytes": cost, "fisher_gain": gain})
if remaining < 0:
    raise SystemExit("budget overflow")
out = W / f"bs-2opt-equal{suffix}.gguf"
tt = W / "tensor-types.txt"
tt.write_text("".join(f"{k.replace('.', chr(92) + '.')}={v.lower()}\n" for k, v in sorted(tmap.items())))
rec["tensors"] = tmap
rec["total_weight_bytes"] += target - remaining
rec["profile"] = "2opt+equal-byte-upgrades"
rp = W / f"recipe-2opt-equal{suffix}.yaml"
rp.write_text(yaml.safe_dump(rec, sort_keys=False))
r = subprocess.run([str(CLI), "export", str(W / "model-f16.gguf"), "--recipe", str(rp),
                    "--llama-quantize", str(LQ), "--out", str(out), "--imatrix", str(W / "imatrix.dat"),
                    "--threads", "16"], capture_output=True, text=True)
if "OK: all" not in r.stdout:
    raise SystemExit(r.stdout[-500:] + r.stderr[-500:])
actual_tensor_bytes = sum(int(t.n_bytes) for t in GGUFReader(str(out)).tensors)
if rec["total_weight_bytes"] != actual_tensor_bytes:
    rec["total_weight_bytes"] = actual_tensor_bytes
    linear_numel = sum(t["numel"] for t in sf)
    rec["linear_bpw"] = actual_tensor_bytes * 8 / linear_numel
    rp.write_text(yaml.safe_dump(rec, sort_keys=False))
if out.stat().st_size > stock.stat().st_size:
    raise SystemExit(f"equal-byte candidate exceeds stock: {out.stat().st_size} > {stock.stat().st_size}")
history = {"start_bytes": start.stat().st_size, "stock_bytes": stock.stat().st_size,
           "candidate_bytes": out.stat().st_size, "remaining_unspent": stock.stat().st_size - out.stat().st_size,
           "changes": changes}
(W / f"2opt-equal{suffix}-history.json").write_text(json.dumps(history, indent=1))
print(json.dumps(history, indent=1), flush=True)
base = W / "base-holdout.bin"
for name, model in ((out.name, out), ("stock-iq3_s", stock)):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "2"}
    r = subprocess.run([str(LP), "-m", str(model), "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
                        "-c", "512", "--chunks", "8", "-f", str(W / "holdout.txt"),
                        "--kl-divergence", "--kl-divergence-base", str(base)], capture_output=True, text=True, env=env)
    m = re.search(r"Mean\s+KLD:\s+([0-9.]+)", r.stdout + r.stderr)
    print(f"{name} HELDOUT KLD={m.group(1) if m else 'inf'}", flush=True)
print(f"=== EQUALIZE-8B{suffix.upper()} COMPLETE ===", flush=True)
