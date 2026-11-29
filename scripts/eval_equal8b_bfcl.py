"""Evaluate one final 8B candidate on immutable BFCL tasks with cached F16 base; no autocorrection."""
import json
import os
import subprocess
import sys
from pathlib import Path

from transformers import AutoTokenizer

from _paths import BS
sys.path.insert(0, str(BS))
import bfcl_runner as br

br.PORT = 8093
work = BS / "work/Qwen3-8B"
model = work / "bs-2opt-equal.gguf"
out_dir = work / "bfcl-8b-equal"
out_dir.mkdir(parents=True, exist_ok=True)
tasks = br.load_tasks(include_simple=False)
cache = json.loads((work / "bfcl-base-cache-off.json").read_text())
base = []
for task in tasks:
    rec = cache[task["id"]]
    calls = rec.get("tool_calls") or []
    if not calls:
        rec["ast_valid"] = not task["expect_call"]
    elif not rec.get("json_ok"):
        rec["ast_valid"] = False
    else:
        rec["ast_valid"] = br.ast_valid(task, calls)
    base.append(rec)
tok = AutoTokenizer.from_pretrained(str(BS / "models/Qwen3-8B"))
trigger = tok.convert_tokens_to_ids("<tool_" + "call>")
quant = br.run_side(model, tasks, False, tok, trigger)
(out_dir / "bfcl-equal-off-items.jsonl").write_text(
    "".join(json.dumps({**t, "base": b, "quant": q}) + "\n" for t, b, q in zip(tasks, base, quant)))
pairs = br.pairs_of(tasks, base, quant)
(out_dir / "bfcl-equal-off-pairs.json").write_text(json.dumps(pairs))
subprocess.run([str(BS / "bs-src/target/release/bitsurgeon"), "certify", "--pairs", str(out_dir / "bfcl-equal-off-pairs.json"),
                "--margin-pp", "2.0", "--out", str(out_dir / "bfcl-equal-off-passport.json")], check=True)
(out_dir / "bfcl-equal-off-margin.json").write_text(json.dumps(br.margin_summary(base, quant), indent=1))
print("=== BFCL-EQUAL-8B COMPLETE ===", flush=True)
