"""failed-only v2 replay: full chat template + tools + response-only Fisher mask.
Uses saved BFCL17 off items; target is ground-truth tool call when raw base content is absent.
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

TC_OPEN = "<tool_" + "call>"
TC_CLOSE = "</tool_" + "call>"
work = BS / "work/Qwen3-8B"
tasks = br.load_tasks(include_simple=False)
rows = [json.loads(l) for l in (work / "bfcl-off-items.jsonl").read_text().splitlines() if l.strip()]
base_all = [r["base"] for r in rows]
quant_all = [r["quant"] for r in rows]
cut = int(len(tasks) * 0.6)
selected = [json.loads(l) for l in (work / "bfcl-failed-replay.jsonl").read_text().splitlines() if l.strip()]
selected_msgs = {json.dumps(r["messages"], sort_keys=True) for r in selected}
failed = [t for t in tasks if json.dumps(t["messages"], sort_keys=True) in selected_msgs]
tok = AutoTokenizer.from_pretrained(str(BS / "models/Qwen3-8B"))
base_map = json.loads((work / "base-targets.json").read_text())
records = []
for t in failed[:25]:
    prompt = tok.apply_chat_template(t["messages"], tools=t["tools"], add_generation_prompt=True,
                                     tokenize=True, enable_thinking=False)
    if hasattr(prompt, "input_ids"):
        prompt = prompt["input_ids"]
        if prompt and isinstance(prompt[0], list):
            prompt = prompt[0]
    base = base_map.get(t["id"], {})
    if base.get("tool_calls"):
        tc = base["tool_calls"][0]
        target = TC_OPEN + "\n" + json.dumps({"name": tc["function"]["name"], "arguments": json.loads(tc["function"]["arguments"])}) + "\n" + TC_CLOSE
    else:
        target = base.get("content") or ""
    if not target:
        continue
    response = tok(target, add_special_tokens=False)["input_ids"]
    records.append({"prompt_ids": prompt, "response_ids": response, "id": t["id"]})
if len(records) != len(failed):
    raise SystemExit(f"v2 target selection incomplete: {len(records)}/{len(failed)}")
fp = work / "bfcl-failed-v2.jsonl"
fp.write_text("".join(json.dumps(r) + "\n" for r in records))
print(f"failed-only v2: {len(records)} full-template response-masked examples", flush=True)
subprocess.run([str(BS / ".venv/bin/python"), "-m", "bitsurgeon_worker.cli",
                "--model", str(BS / "models/Qwen3-8B"), "--failed-only-v2", str(fp),
                "--out", str(work / "fdiag-failed-v2"), "--libggml",
                str(BS / "llama.cpp/build/bin/libggml-base.so"), "--device", "cuda:0",
                "--tokens", "4096"], cwd=str(BS / "worker"), check=True)
fs = json.loads((work / "fdiag-failed-v2/scores.json").read_text())["tensors"]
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
print("v2 surgical targets:", forced, flush=True)
rec = bump_recipe(work, work / "fdiag-failed-v2/scores.json", forced=forced, global_scores_file=work / "fdiag/scores.json", neutral=True)
nm = work / "bs-surg-v2.gguf"
r = subprocess.run([str(BS / "bs-src/target/release/bitsurgeon"), "export", str(work / "model-f16.gguf"),
                    "--recipe", str(rec), "--llama-quantize", str(BS / "llama.cpp/build/bin/llama-quantize"),
                    "--out", str(nm), "--imatrix", str(work / "imatrix.dat"), "--threads", "16"],
                   capture_output=True, text=True)
if "OK: all" not in r.stdout:
    raise SystemExit(r.stdout[-400:] + r.stderr[-400:])
trigger = tok.convert_tokens_to_ids(TC_OPEN)
q_eval = br.run_side(nm, tasks[cut:], False, tok, trigger)
b_eval = base_all[cut:]
p2 = br.pairs_of(tasks[cut:], b_eval, q_eval)
(work / "bfcl-v2-replay-pairs.json").write_text(json.dumps(p2))
r2 = subprocess.run([str(BS / "bs-src/target/release/bitsurgeon"), "certify", "--pairs", str(work / "bfcl-v2-replay-pairs.json"),
                     "--margin-pp", "2.0", "--out", str(work / "bfcl-v2-replay-passport.json")],
                    capture_output=True, text=True)
print(r2.stdout, flush=True)
print("=== SURGICAL-REPLAY-V2 COMPLETE ===", flush=True)
