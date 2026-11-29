"""Replay surgical failed-only traceback from saved BFCL off items (no full 1524 rerun).
Runs failed-only fdiag, bumps top-5, re-evaluates only the untouched 40% held-out.
"""
import json
import subprocess
import sys
from pathlib import Path

import yaml

from _paths import BS
sys.path.insert(0, str(BS))
import bfcl_runner as br  # noqa: E402
from passport import bump_recipe  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

work = BS / "work/Qwen3-8B"
tasks = br.load_tasks(include_simple=False)
rows = [json.loads(l) for l in (work / "bfcl-off-items.jsonl").read_text().splitlines() if l.strip()]
if len(rows) != len(tasks):
    raise SystemExit(f"items/tasks mismatch: {len(rows)} vs {len(tasks)}")
base_all = [r["base"] for r in rows]
quant_all = [r["quant"] for r in rows]
cut = int(len(tasks) * 0.6)
bump_tasks, eval_tasks = tasks[:cut], tasks[cut:]
failed = [t for t, b, q in zip(bump_tasks, base_all[:cut], quant_all[:cut])
          if b["called"] == t["expect_call"] and q["called"] != t["expect_call"]]
print(f"replay: {len(failed)} failed decisions on bump-split; held-out={len(eval_tasks)}", flush=True)
fp = work / "bfcl-failed-replay.jsonl"
fp.write_text("".join(json.dumps({"messages": t["messages"], "text": next(m["content"] for m in reversed(t["messages"]) if m.get("role") == "user" and m.get("content"))}) + "\n"
                    for t in failed[:25]))
subprocess.run([str(BS / ".venv/bin/python"), "-m", "bitsurgeon_worker.cli",
                "--model", str(BS / "models/Qwen3-8B"), "--failed-only", str(fp),
                "--out", str(work / "fdiag-failed"), "--libggml",
                str(BS / "llama.cpp/build/bin/libggml-base.so"), "--device", "cuda:0",
                "--tokens", "4096"], cwd=str(BS / "worker"), check=True)
fs = json.loads((work / "fdiag-failed/scores.json").read_text())["tensors"]
cur = yaml.safe_load((work / "recipe-quality.yaml").read_text())["tensors"]
BPW = {"q8_0":8.5,"q6_k":6.5625,"q5_k":5.5,"q4_k":4.5,"q3_k":3.4375,"q2_k":2.625,"iq2_xxs":2.0625,"iq3_s":3.4375,"iq4_xs":4.25}
ORDER = sorted(BPW, key=lambda k: BPW[k])
ranked = []
for t in fs:
    cl = cur.get(t["name"], "q4_k").lower()
    if cl not in ORDER or cl == "q8_0":
        continue
    nxt = next((f for f in ORDER[ORDER.index(cl)+1:] if f in t["scores"]), None)
    if not nxt:
        continue
    db = (BPW[nxt] - BPW[cl]) * t["numel"] / 8
    if db <= 0:
        continue
    gain = (t["scores"].get(cl, 0) - t["scores"].get(nxt, 0)) / db
    ranked.append((gain, t["name"]))
forced = [name for _, name in sorted(ranked, reverse=True)[:5]]
print("surgical targets:", forced, flush=True)
rec = bump_recipe(work, work / "fdiag-failed/scores.json", forced=forced)
nm = work / "bs-surg-replay.gguf"
r = subprocess.run([str(BS / "bs-src/target/release/bitsurgeon"), "export", str(work / "model-f16.gguf"),
                    "--recipe", str(rec), "--llama-quantize", str(BS / "llama.cpp/build/bin/llama-quantize"),
                    "--out", str(nm), "--imatrix", str(work / "imatrix.dat"), "--threads", "16"],
                   capture_output=True, text=True)
if "OK: all" not in r.stdout:
    raise SystemExit(r.stdout[-400:] + r.stderr[-400:])
tok = AutoTokenizer.from_pretrained(str(BS / "models/Qwen3-8B"))
trigger = tok.convert_tokens_to_ids("<tool_call>")
q_eval = br.run_side(nm, eval_tasks, False, tok, trigger)
b_eval = base_all[cut:]
p2 = br.pairs_of(eval_tasks, b_eval, q_eval)
(work / "bfcl-replay-pairs.json").write_text(json.dumps(p2))
r2 = subprocess.run([str(BS / "bs-src/target/release/bitsurgeon"), "certify", "--pairs", str(work / "bfcl-replay-pairs.json"),
                     "--margin-pp", "2.0", "--out", str(work / "bfcl-replay-passport.json")],
                    capture_output=True, text=True)
print(r2.stdout, flush=True)
print("=== SURGICAL-REPLAY COMPLETE ===", flush=True)