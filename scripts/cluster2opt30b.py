"""30B-A3B cluster-only KLD 2-opt: at most 6 full-model exports, no point swaps.
Moves depth bands of ffn_down_exps/attn_v funded by low-sensitivity ffn_up_exps/attn_k,
plus token_embd/output Q6_K<->Q8_0. Each accepted move must improve real search KLD.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from _paths import BS
W = BS / "work/Qwen3-30B-A3B"
BASE_SEARCH = W / ("base-search-f16.bin" if (W / "base-search-f16.bin").exists() else "base-search-q8.bin")
BASE_HOLDOUT = W / ("base-holdout-f16.bin" if (W / "base-holdout-f16.bin").exists() else "base-holdout-q8.bin")
CLI = BS / "bs-src/target/release/bitsurgeon"
LQ = BS / "llama.cpp/build/bin/llama-quantize"
LP = BS / "llama.cpp/build/bin/llama-perplexity"
BPW = {"q8_0": 8.5, "q6_k": 6.5625, "q5_k": 5.5, "q4_k": 4.5, "q3_k": 3.4375, "q2_k": 2.625,
       "iq2_xxs": 2.0625, "iq3_s": 3.4375, "iq4_xs": 4.25}
ORDER = sorted(BPW, key=lambda k: BPW[k])
PPL = ["-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]


def kld(model, text, base):
    r = subprocess.run([str(LP), "-m", str(model), *PPL, "-c", "512", "--chunks", "8", "-f", str(text),
                        "--kl-divergence", "--kl-divergence-base", str(base)], capture_output=True, text=True)
    m = re.search(r"Mean\s+KLD:\s+([0-9.]+)", r.stdout + r.stderr)
    return float(m.group(1)) if m else float("inf")


sf = json.loads((W / "fdiag/scores.json").read_text())
scores = {t["name"]: {k.lower(): v for k, v in t["scores"].items()} for t in sf["tensors"]}
numel = {t["name"]: t["numel"] for t in sf["tensors"]}
start_recipe = sys.argv[1] if len(sys.argv) > 1 else "recipe-quality.yaml"
start_model = sys.argv[2] if len(sys.argv) > 2 else "bs-quality.gguf"
stock_name = sys.argv[3] if len(sys.argv) > 3 else "stock-q3_k_m.gguf"
rec0 = yaml.safe_load((W / start_recipe).read_text())
tmap = dict(rec0["tensors"])
total_weight_bytes = int(rec0["total_weight_bytes"])
best = kld(W / start_model, W / "search.txt", BASE_SEARCH)
print(f"start search KLD={best:.6f}", flush=True)
history = [{"move": 0, "kld": best}]
used = set()
for it in range(6):
    candidates = []
    rescue = {}
    for n, cur in tmap.items():
        if cur == "Q2_K" and n.endswith("_exps.weight"):
            nxt = next((f for f in ORDER[ORDER.index(cur.lower())+1:] if f in scores[n]), None)
            if nxt:
                rescue[n] = nxt.upper()
    if rescue:
        need = sum((BPW[rescue[n].lower()] - BPW[tmap[n].lower()]) * numel[n] / 8 for n in rescue)
        funded, freed = dict(rescue), 0.0
        pool = sorted(((scores[n].get(tmap[n].lower(), 0), n) for n in tmap
                       if n not in rescue and n in scores and (".ffn_up_exps." in n or ".attn_k." in n)), key=lambda x: x[0])
        for _, n in pool:
            cl = tmap[n].lower()
            if cl not in ORDER:
                continue
            prv = next((f for f in reversed(ORDER[:ORDER.index(cl)]) if f in scores[n]), None)
            if not prv:
                continue
            funded[n] = prv.upper()
            freed += (BPW[cl] - BPW[prv]) * numel[n] / 8
            if freed >= need:
                break
        if freed >= need:
            candidates.append((1e30, "rescue-Q2-exps", funded))
        else:
            print("rescue-Q2-exps: insufficient equal-size funding", flush=True)
    for role in ("ffn_down_exps", "attn_v"):
        for band, lo, hi in (("first8", 0, 8), ("mid8", 20, 28), ("last8", 40, 48)):
            ups = {}
            for n, cur in tmap.items():
                if n not in scores or f".{role}." not in n:
                    continue
                layer = int(n.split(".")[1])
                if not (lo <= layer < hi) or cur.lower() not in ORDER:
                    continue
                nxt = next((f for f in ORDER[ORDER.index(cur.lower())+1:] if f in scores[n]), None)
                if nxt:
                    ups[n] = nxt.upper()
            if not ups:
                continue
            need = sum((BPW[ups[n].lower()] - BPW[tmap[n].lower()]) * numel[n] / 8 for n in ups)
            pool = sorted(((scores[n].get(tmap[n].lower(), 0), n) for n in tmap
                           if n in scores and (".ffn_up_exps." in n or ".attn_k." in n)), key=lambda x: x[0])
            ch, freed = dict(ups), 0.0
            for _, n in pool:
                cl = tmap[n].lower()
                if cl not in ORDER:
                    continue
                prv = next((f for f in reversed(ORDER[:ORDER.index(cl)]) if f in scores[n]), None)
                if not prv:
                    continue
                ch[n] = prv.upper()
                freed += (BPW[cl] - BPW[prv]) * numel[n] / 8
                if freed >= need:
                    break
            if freed >= need:
                label = f"{role}:{band}"
                gain = sum((scores[n][tmap[n].lower()] - scores[n][ups[n].lower()]) for n in ups)
                candidates.append((gain, label, ch))
    for a, b in (("Q6_K", "Q8_0"), ("Q8_0", "Q6_K")):
        ch = {n: b for n in ("token_embd.weight", "output.weight") if tmap.get(n) == a}
        if len(ch) == 2:
            candidates.append((0.0, f"embd:{a}->{b}", ch))
    candidates.sort(reverse=True, key=lambda x: x[0])
    choice = next((c for c in candidates if c[1] not in used), None)
    if choice is None:
        break
    _, label, changes = choice
    used.add(label)
    trial = {**tmap, **changes}
    trial_bytes = sum(BPW[v.lower()] * numel.get(n, 0) / 8 for n, v in trial.items() if n in numel)
    start_bytes = sum(BPW[v.lower()] * numel.get(n, 0) / 8 for n, v in tmap.items() if n in numel)
    if trial_bytes > start_bytes + 0.5:
        print(f"move {it+1} {label}: budget rejected +{(trial_bytes-start_bytes)/2**20:.2f} MiB", flush=True)
        continue
    tt = W / "tensor-types.txt"
    tt.write_text("".join(f"{k.replace('.', chr(92)+'.')}={v}\n" for k, v in sorted(trial.items())))
    delta_bytes = int(round(trial_bytes - start_bytes))
    rec = dict(rec0); rec["tensors"] = trial; rec["profile"] = "calib+cluster2opt"
    rec["total_weight_bytes"] = total_weight_bytes + delta_bytes
    rp = W / "recipe-cluster-move.yaml"; rp.write_text(yaml.safe_dump(rec, sort_keys=False))
    out = W / "cluster-move.gguf"
    r = subprocess.run([str(CLI), "export", str(W / "model-f16.gguf"), "--recipe", str(rp),
                        "--llama-quantize", str(LQ), "--out", str(out), "--imatrix", str(W / "imatrix.gguf"),
                        "--threads", "16"], capture_output=True, text=True)
    if "OK: all" not in r.stdout:
        print(f"move {it+1} {label}: export FAILED", flush=True); continue
    k = kld(out, W / "search.txt", BASE_SEARCH)
    print(f"move {it+1} [{label}] KLD={k:.6f}", flush=True)
    if k < best - 1e-6:
        best, tmap = k, trial
        total_weight_bytes += delta_bytes
        shutil.copyfile(out, W / "bs-cluster2opt.gguf")
        history.append({"move": it+1, "cluster": label, "kld": k})
    out.unlink(missing_ok=True)
(W / "recipe-cluster2opt.yaml").write_text(yaml.safe_dump({**rec0, "tensors": tmap, "profile": "calib+cluster2opt", "total_weight_bytes": total_weight_bytes}, sort_keys=False))
(W / "cluster2opt-history.json").write_text(json.dumps(history, indent=1))
final = W / "bs-cluster2opt.gguf" if (W / "bs-cluster2opt.gguf").exists() else W / start_model
held = kld(final, W / "holdout.txt", BASE_HOLDOUT)
print(f"FINAL 30B cluster2opt HELDOUT KLD={held:.6f}", flush=True)
print("=== CLUSTER2OPT30B COMPLETE ===", flush=True)