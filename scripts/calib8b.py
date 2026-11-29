"""Per-format nonlinearity calibration alpha_t on 8B search split, then convex log-headroom
equal-size solve at stock IQ3_S weight (3.52 GiB), with/without IQ3_S floor, held-out verdict.
Falsifiability: beat stock IQ3_S held-out KLD (0.1044 on wikitext; measured here on same holdout).
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from _paths import BS
CLI = BS / "bs-src/target/release/bitsurgeon"
LQ = BS / "llama.cpp/build/bin/llama-quantize"
LP = BS / "llama.cpp/build/bin/llama-perplexity"
PY = BS / ".venv/bin/python"
W = BS / "work/Qwen3-8B"
PPL = ["-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]
BPW = {"q8_0": 8.5, "q6_k": 6.5625, "q5_k": 5.5, "q4_k": 4.5, "q3_k": 3.4375, "q2_k": 2.625,
       "iq2_xxs": 2.0625, "iq3_s": 3.4375, "iq4_xs": 4.25}


def run(c, **kw):
    return subprocess.run([str(x) for x in c], capture_output=True, text=True, **kw)


def kld(model, text, base, chunks=8):
    r = run([LP, "-m", model, *PPL, "-c", "512", "--chunks", str(chunks), "-f", text,
             "--kl-divergence", "--kl-divergence-base", base])
    m = re.search(r"Mean\s+KLD:\s+([0-9.]+)", r.stdout + r.stderr)
    return float(m.group(1)) if m else float("inf")


def export(tmap, out, rec0):
    tt = W / "tensor-types.txt"
    tt.write_text("".join(f"{k.replace('.', chr(92) + '.')}={v}\n" for k, v in sorted(tmap.items())))
    rec = dict(rec0)
    rec["tensors"] = dict(tmap)
    rp = W / "recipe-cal.yaml"
    rp.write_text(yaml.safe_dump(rec, sort_keys=False))
    r = run([CLI, "export", W / "model-f16.gguf", "--recipe", rp, "--llama-quantize", LQ,
             "--out", out, "--imatrix", W / "imatrix.dat", "--threads", "16"])
    if "OK: all" not in r.stdout:
        raise RuntimeError(r.stdout[-200:] + r.stderr[-300:])


def main():
    sf = json.loads((W / "fdiag/scores.json").read_text())
    scores = {t["name"]: {k.lower(): v for k, v in t["scores"].items()} for t in sf["tensors"]}
    rec0 = yaml.safe_load((W / "recipe-quality.yaml").read_text())
    EMB = {"token_embd.weight", "output.weight"}
    lin = {n: s for n, s in scores.items() if n not in EMB}
    if not (W / "search.txt").exists():
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(BS / "models/Qwen3-8B"))
        sp = np.load(W / "fdiag/split.npz")
        (W / "search.txt").write_text("\n\n".join(tok.decode(w, skip_special_tokens=True) for w in sp["search"]))
        (W / "holdout.txt").write_text("\n\n".join(tok.decode(w, skip_special_tokens=True) for w in sp["holdout"]))
    if not (W / "base-search.bin").exists():
        run([LP, "-m", W / "model-f16.gguf", *PPL, "-c", "512", "--chunks", "8",
             "-f", W / "search.txt", "--kl-divergence-base", W / "base-search.bin"])
    if not (W / "base-holdout.bin").exists():
        run([LP, "-m", W / "model-f16.gguf", *PPL, "-c", "512", "--chunks", "8",
             "-f", W / "holdout.txt", "--kl-divergence-base", W / "base-holdout.bin"])

    uni_kld, sum_s = {}, {}
    for f in ["q4_k", "iq3_s", "q3_k", "q2_k", "iq2_xxs"]:
        out = W / f"uni8b-{f}.gguf"
        if not out.exists():
            tmap = {k: (f.upper() if k in lin else v) for k, v in rec0["tensors"].items()}
            export(tmap, out, rec0)
        uni_kld[f] = kld(out, W / "search.txt", W / "base-search.bin")
        sum_s[f] = sum(scores[n][f] for n in lin if f in lin[n])
        print(f"uniform {f}: KLD={uni_kld[f]:.6f} sumS={sum_s[f]:.6g}", flush=True)
    fin = {f: uni_kld[f] / sum_s[f] for f in uni_kld if np.isfinite(uni_kld[f]) and sum_s[f] > 0}
    amax = max(fin.values())
    alpha = {f: (fin[f] if f in fin else 3.0 * amax) for f in uni_kld}
    print("divergent uniform points (penalty alpha=3x max):", [f for f in uni_kld if f not in fin], flush=True)
    print("alpha_t:", {k: round(v, 4) for k, v in alpha.items()}, flush=True)

    mk = max(uni_kld[f] for f in fin)
    best = None
    for c in np.linspace(mk * 1.05, mk * 8, 400):
        err = 0.0
        for f in fin:
            logprod = sum(np.log1p(-min(alpha[f] * scores[n][f] / c, 0.999))
                          for n in lin if f in lin[n])
            pred = c * (1 - np.exp(logprod))
            err += (pred - uni_kld[f]) ** 2
        if best is None or err < best[0]:
            best = (err, float(c))
    c = best[1]
    print(f"fitted ceiling c={c:.6f}", flush=True)
    (W / "calib8b.json").write_text(json.dumps(
        {"c": c, "generator": "linear", "alpha_by_format": alpha, "alpha_by_tier": {}}, indent=1))

    stock_bytes = (W / "stock-iq3_s.gguf").stat().st_size
    pf = run([CLI, "preflight", W / "bs-quality.gguf", "--vram-gib", "32", "--ctx", "8192",
              "--kv", "q8_0", "--json", "/tmp/c8-pf.json"])
    weights = sum(t["bytes"] for t in json.loads(Path("/tmp/c8-pf.json").read_text())["tensors"])
    meta = (W / "bs-quality.gguf").stat().st_size - weights
    target = stock_bytes - meta
    pf2 = run([CLI, "preflight", W / "model-f16.gguf", "--vram-gib", "32", "--ctx", "8192",
               "--kv", "q8_0", "--json", "/tmp/c8-pf2.json"])
    v = json.loads(Path("/tmp/c8-pf2.json").read_text())["vram"]
    over = v["kv_bytes"] + v["compute_bytes"] + v["driver_bytes"]
    vg = (target + over) / 2**30
    print(f"equal-size target weights={target} vram_gib={vg:.4f}", flush=True)

    floor_scores = {"model": sf["model"], "tensors": [
        {**t, "scores": {k: vv for k, vv in t["scores"].items() if BPW.get(k, 99) >= 3.4375}}
        for t in sf["tensors"]]}
    (W / "scores-floor8b.json").write_text(json.dumps(floor_scores))
    for tag, scf in (("cal8b", W / "fdiag/scores.json"), ("cal8b-floor", W / "scores-floor8b.json")):
        r = run([CLI, "solve", W / "model-f16.gguf", "--scores", scf, "--vram-gib", str(vg),
                 "--ctx", "8192", "--kv", "q8_0", "--backend", "cuda", "--profile", "quality",
                 "--calib-fit", W / "calib8b.json", "--out", W / f"recipe-{tag}.yaml",
                 "--tensor-types", W / f"tt-{tag}.txt"])
        print(r.stdout[r.stdout.find("== BitSurgeon"):][:400], flush=True)
        if not (W / f"recipe-{tag}.yaml").exists():
            print(f"  {tag}: INFEASIBLE at equal-size budget ({r.stderr.strip()[-160:]})", flush=True)
            continue
        tmap = yaml.safe_load((W / f"recipe-{tag}.yaml").read_text())["tensors"]
        export(tmap, W / f"bs-{tag}.gguf", rec0)
    print("=== held-out verdict (same split for all) ===", flush=True)
    for m in ["bs-cal8b", "bs-cal8b-floor", "stock-iq3_s", "bs-quality"]:
        k = kld(W / f"{m}.gguf", W / "holdout.txt", W / "base-holdout.bin")
        print(f"  {m} HELDOUT KLD={k:.6f}", flush=True)
    print("=== CALIB8B COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()