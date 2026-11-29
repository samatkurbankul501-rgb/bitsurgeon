"""Immutable three-column surgical comparison on the preserved BFCL17 610 held-out.
Uses bfcl-replay-pairs.json (base+naive) and bfcl-unbumped-pairs.json (unbumped quant),
never the later 1924-item cured BFCL files.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

from _paths import BS
sys.path.insert(0, str(BS))
import bfcl_runner as br  # noqa: E402

work = BS / "work/Qwen3-8B"
tasks = br.load_tasks(include_simple=False)
eval_tasks = tasks[int(len(tasks) * 0.6):]
replay = json.loads((work / "bfcl-replay-pairs.json").read_text())
unbumped = json.loads((work / "bfcl-unbumped-pairs.json").read_text())
v2p = work / "bfcl-v2-replay-pairs.json"
if not v2p.exists():
    raise SystemExit("v2 replay pairs missing")
v2 = json.loads(v2p.read_text())
assert len(replay) == len(unbumped) == len(v2) == len(eval_tasks) == 610
base = [p["base"] for p in replay]
cols = {"unbumped": [p["quant"] for p in unbumped], "naive": [p["quant"] for p in replay], "v2": [p["quant"] for p in v2]}
neutral_p = work / "bfcl-v2-neutral-pairs.json"
if neutral_p.exists():
    neutral = json.loads(neutral_p.read_text())
    assert len(neutral) == 610
    cols["v2-neutral"] = [p["quant"] for p in neutral]
CLI = BS / "bs-src/target/release/bitsurgeon"
print("=== immutable BFCL17 610 held-out ===")
for label, quant in cols.items():
    pairs = br.pairs_of(eval_tasks, base, quant)
    pf = work / f"bfcl-stress-{label}-pairs.json"
    of = work / f"bfcl-stress-{label}-passport.json"
    pf.write_text(json.dumps(pairs))
    subprocess.run([str(CLI), "certify", "--pairs", str(pf), "--margin-pp", "2.0", "--out", str(of)],
                   capture_output=True, text=True, check=True)
    p = json.loads(of.read_text())
    print(label)
    for metric in ("whether_to_call", "which_tool", "json_valid"):
        c = p[metric]["counts"]
        print(f"  {metric}: base={(c['both_correct']+c['drops'])/c['n']:.3f} quant={(c['both_correct']+c['leapfrogs'])/c['n']:.3f} "
              f"drops={c['drops']} leap={c['leapfrogs']} delta_pp={100*(c['leapfrogs']-c['drops'])/c['n']:+.2f} "
              f"McNemar_p={p[metric]['mcnemar_p']:.6g}")
print("=== exact GGUF bytes ===")
for label, model in (("unbumped", "bs-quality.gguf"), ("naive", "bs-surg-replay.gguf"), ("v2", "bs-surg-v2.gguf"), ("v2-neutral", "bs-surg-v2-neutral.gguf")):
    path = work / model
    if path.exists():
        print(f"{label}: {path.stat().st_size} bytes")
LP = BS / "llama.cpp/build/bin/llama-perplexity"
for label, model in (("unbumped", "bs-quality.gguf"), ("naive", "bs-surg-replay.gguf"), ("v2", "bs-surg-v2.gguf"), ("v2-neutral", "bs-surg-v2-neutral.gguf")):
    if not (work / model).exists():
        continue
    r = subprocess.run([str(LP), "-m", str(work / model), "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
                        "-c", "512", "--chunks", "8", "-f", str(work / "holdout.txt"),
                        "--kl-divergence", "--kl-divergence-base", str(work / "base-holdout.bin")],
                       capture_output=True, text=True)
    m = re.search(r"Mean\s+KLD:\s+([0-9.]+)", r.stdout + r.stderr)
    print(f"KLD {label}: {m.group(1) if m else 'inf'}")
print("=== SURGICAL-COMPARE COMPLETE ===")
