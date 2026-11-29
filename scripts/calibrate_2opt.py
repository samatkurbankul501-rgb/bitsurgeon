"""Log-headroom calibration (2 uniform KLD points on search split) + KLD-guided 2-opt.

Honest caveat: with the exponential coverage generator a=1-exp(-S/s0), b=-ln(1-a)=S/s0
is LINEAR in S, so calibration fixes the prediction scale/ceiling but NOT the DP ranking;
the ranking is corrected here by budget-neutral pair swaps judged by REAL joint KLD.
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
BPW = {"q8_0": 8.5, "q6_k": 6.5625, "q5_k": 5.5, "q4_k": 4.5, "q3_k": 3.4375, "q2_k": 2.625,
       "iq2_xxs": 2.0625, "iq3_s": 3.4375, "iq4_xs": 4.25}
ORDER = sorted(BPW, key=lambda k: BPW[k])
PPL = ["-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]


def run(cmd, **kw):
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)


def kld(model, text, base, chunks=8):
    r = run([LP, "-m", model, *PPL, "-c", "512", "--chunks", str(chunks), "-f", text,
             "--kl-divergence", "--kl-divergence-base", base])
    m = re.search(r"Mean\s+KLD:\s+([0-9.]+)", r.stdout + r.stderr)
    return float(m.group(1)) if m else float("inf")


BASE_REC = {}
def export(work, tmap, out, imatrix):
    tt = work / "tensor-types.txt"  # CLI export reads this name next to the recipe
    tt.write_text("".join(f"{k.replace('.', chr(92) + '.')}={v}\n" for k, v in sorted(tmap.items())))
    rec = dict(BASE_REC)
    delta = sum((BPW.get(tmap[k].lower(), 16) - BPW.get(rec["tensors"][k].lower(), 16)) * NUMEL[k] / 8
                for k in tmap if k in NUMEL)
    rec["tensors"] = dict(tmap)
    rec["total_weight_bytes"] = int(rec["total_weight_bytes"] + delta)
    rp = work / "recipe-move.yaml"
    rp.write_text(yaml.safe_dump(rec, sort_keys=False))
    r = run([CLI, "export", work / "model-f16.gguf", "--recipe", rp, "--llama-quantize", LQ,
             "--out", out, "--imatrix", imatrix, "--threads", "16"])
    if "OK: all" not in r.stdout:
        raise RuntimeError(f"export deviated: {r.stdout[-300:]} STDERR: {r.stderr[-500:]}")
    return rec["total_weight_bytes"]


def main():
    global BASE_REC
    work = Path(sys.argv[1])
    scores_f = Path(sys.argv[2])
    max_moves = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    sf = json.loads(scores_f.read_text())
    scores = {t["name"]: {k.lower(): v for k, v in t["scores"].items()} for t in sf["tensors"]}
    global NUMEL
    NUMEL = {t["name"]: t["numel"] for t in sf["tensors"]}
    imatrix = work / "imatrix16k.dat"
    if not imatrix.exists():
        imatrix = work / "imatrix.dat"

    # search split text
    search_txt = work / "search.txt"
    if not search_txt.exists():
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(BS / "models/Qwen3-1.7B"))
        sp = np.load(work / "fdiag16k/split.npz") if (work / "fdiag16k/split.npz").exists() else np.load(work / "fdiag/split.npz")
        search_txt.write_text("\n\n".join(tok.decode(w, skip_special_tokens=True) for w in sp["search"]))
    base_search = work / "base-search.bin"
    if not base_search.exists():
        run([LP, "-m", work / "model-f16.gguf", *PPL, "-c", "512", "--chunks", "8",
             "-f", search_txt, "--kl-divergence-base", base_search])

    # --- two uniform calibration points ---
    start_recipe = sys.argv[4] if len(sys.argv) > 4 else "recipe-refix.yaml"
    start_model = sys.argv[5] if len(sys.argv) > 5 else "bs-refix.gguf"
    stock_name = sys.argv[6] if len(sys.argv) > 6 else "stock-q4_k_m.gguf"
    rec0 = yaml.safe_load((work / start_recipe).read_text())
    BASE_REC = rec0
    cal = {}
    for f in ("q4_k", "q2_k"):
        uni = {k: (f.upper() if k in scores else v) for k, v in rec0["tensors"].items()}
        out = work / f"uni-{f}.gguf"
        if not out.exists():
            export(work, uni, out, imatrix)
        cal[f] = kld(out, search_txt, base_search)
        print(f"uniform {f}: search KLD = {cal[f]:.6f}", flush=True)
    A = {f: sum(scores[n][f] for n in scores if f in scores[n]) for f in cal}
    best = None
    for s0 in np.logspace(-8, 2, 4000):
        d4 = 1 - np.exp(-A["q4_k"] / s0)
        if d4 <= 1e-12:
            continue
        c = cal["q4_k"] / d4
        pred2 = c * (1 - np.exp(-A["q2_k"] / s0))
        err = (pred2 - cal["q2_k"]) ** 2
        if best is None or err < best[0]:
            best = (err, float(s0), float(c))
    _, s0, c = best
    print(f"calibrated s0={s0:.6g} c={c:.6g} (exponential generator; ranking unchanged, see caveat)", flush=True)
    (work / "calibration.json").write_text(json.dumps(
        {"s0": s0, "c": c, "uniform_kld": cal, "generator": "exponential",
         "caveat": "b=S/s0 linear -> DP ranking unchanged; ranking corrected by 2-opt below"}, indent=1))

    # --- KLD-guided budget-neutral 2-opt ---
    tmap = dict(rec0["tensors"])
    budget = int(sum(BPW.get(v.lower(), 16) * NUMEL[k] / 8 for k, v in tmap.items() if k in NUMEL))
    best_kld = kld(work / start_model, search_txt, base_search)
    print(f"start recipe search KLD = {best_kld:.6f}", flush=True)
    history = [{"move": 0, "kld": best_kld}]

    def cluster_moves(tm):
        moves = []
        for a, b in (("Q6_K", "Q8_0"), ("Q8_0", "Q6_K")):
            ch = {n: b for n in ("token_embd.weight", "output.weight") if tm.get(n) == a}
            if len(ch) == 2:
                moves.append((f"embd {a}->{b}", ch))
        for role in ("ffn_down", "attn_v", "ffn_gate"):
            ups = {}
            for n, cur in tm.items():
                if n in scores and f".{role}." in n:
                    cl = cur.lower()
                    if cl in ORDER:
                        nxt = next((f for f in ORDER[ORDER.index(cl) + 1:] if f in scores[n]), None)
                        if nxt:
                            ups[n] = nxt.upper()
            if not ups:
                continue
            need = sum((BPW[ups[n].lower()] - BPW[tm[n].lower()]) * NUMEL[n] / 8 for n in ups)
            pool = sorted(((scores[n].get(tm[n].lower(), 0), n) for n in tm
                           if n in scores and (".ffn_up." in n or ".attn_k." in n)), key=lambda x: x[0])
            ch, freed = dict(ups), 0.0
            for _, n in pool:
                cl = tm[n].lower()
                if cl not in ORDER:
                    continue
                prv = next((f for f in reversed(ORDER[:ORDER.index(cl)]) if f in scores[n]), None)
                if not prv:
                    continue
                ch[n] = prv.upper()
                freed += (BPW[cl] - BPW[prv]) * NUMEL[n] / 8
                if freed >= need:
                    break
            if freed >= need:
                moves.append((f"role {role} up / low-quartile down", ch))
        return moves

    for it in range(max_moves):
        moved = False
        if it < 6:
            for label, ch in cluster_moves(tmap):
                trial = {**tmap, **ch}
                out = work / "move.gguf"
                export(work, trial, out, imatrix)
                k = kld(out, search_txt, base_search)
                print(f"  cluster {it+1} [{label}]: KLD={k:.6f}", flush=True)
                if k < best_kld - 1e-6:
                    best_kld, tmap, moved = k, trial, True
                    history.append({"move": it + 1, "cluster": label, "kld": k})
                    (work / "bs-2opt.gguf").write_bytes(out.read_bytes())
                    break
            if moved:
                continue
        ups, downs = [], []
        for n, cur in tmap.items():
            if n not in scores:
                continue
            cl = cur.lower()
            sc = scores[n]
            if cl not in sc:
                continue
            i = ORDER.index(cl) if cl in ORDER else None
            if i is None:
                continue
            for nf in ORDER[i + 1:]:
                if nf in sc and BPW[nf] > BPW[cl]:
                    db = (BPW[nf] - BPW[cl]) * NUMEL[n] / 8
                    ups.append(((sc[cl] - sc[nf]) / db, n, nf, db))
                    break
            for pf in reversed(ORDER[:i]):
                if pf in sc and BPW[pf] < BPW[cl]:
                    db = (BPW[cl] - BPW[pf]) * NUMEL[n] / 8
                    downs.append(((sc[pf] - sc[cl]) / db, n, pf, db))
                    break
        ups.sort(reverse=True)
        downs.sort()
        moved = False
        for ug, un, uf, ud in ups[:4]:
            for dg, dn, df, dd in downs[:4]:
                if dn == un or ud > dd:
                    continue
                trial = dict(tmap)
                trial[un], trial[dn] = uf.upper(), df.upper()
                out = work / "move.gguf"
                export(work, trial, out, imatrix)
                k = kld(out, search_txt, base_search)
                print(f"  move {it+1}: {un}->{uf} / {dn}->{df}  KLD={k:.6f}", flush=True)
                if k < best_kld - 1e-6:
                    best_kld, tmap, moved = k, trial, True
                    history.append({"move": it + 1, "up": [un, uf], "down": [dn, df], "kld": k})
                    (work / "bs-2opt.gguf").write_bytes(out.read_bytes())
                    break
            if moved:
                break
        if not moved:
            print("no improving budget-neutral swap found; stopping", flush=True)
            break
    (work / "recipe-2opt.yaml").write_text(yaml.safe_dump(
        {**rec0, "tensors": dict(tmap), "profile": "refix+2opt",
         "total_weight_bytes": budget}, sort_keys=False))
    (work / "2opt-history.json").write_text(json.dumps(history, indent=1))
    final = work / "bs-2opt.gguf"
    if not final.exists():
        final = work / "bs-refix.gguf"
    full = kld(final, work / "wikitext-test.txt", work / "base-logits.bin", chunks=20)
    stock = kld(work / stock_name, work / "wikitext-test.txt", work / "base-logits.bin", chunks=20)
    print(f"FINAL bs-2opt full wikitext KLD = {full:.6f} (stock {stock_name} = {stock:.6f})", flush=True)
    print("=== CALIBRATE+2OPT COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()