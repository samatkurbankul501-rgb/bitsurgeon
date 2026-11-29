"""Evaluate the missing 400 simple BFCL tasks for the final 8B equal-byte candidate."""
import json
import subprocess
import sys
from pathlib import Path
from transformers import AutoTokenizer

from _paths import BS
sys.path.insert(0, str(BS))
import bfcl_runner as br
br.PORT = 8093
work = BS / "work/Qwen3-8B"
out_dir = work / "bfcl-8b-equal"
tasks = [t for t in br.load_tasks(include_simple=True) if t["cat"] == "simple"]
cache = json.loads((work / "bfcl-base-cache-off.json").read_text())
base = []
for task in tasks:
    rec = cache[task["id"]]
    calls = rec.get("tool_calls") or []
    rec["ast_valid"] = (not task["expect_call"]) if not calls else (False if not rec.get("json_ok") else br.ast_valid(task, calls))
    base.append(rec)
tok = AutoTokenizer.from_pretrained(str(BS / "models/Qwen3-8B"))
quant = br.run_side(work / "bs-2opt-equal.gguf", tasks, False, tok, tok.convert_tokens_to_ids("<tool_" + "call>"))
(out_dir / "bfcl-equal-simple-items.jsonl").write_text(
    "".join(json.dumps({**t, "base": b, "quant": q}) + "\n" for t, b, q in zip(tasks, base, quant)))
pairs = br.pairs_of(tasks, base, quant)
(out_dir / "bfcl-equal-simple-pairs.json").write_text(json.dumps(pairs))
subprocess.run([str(BS / "bs-src/target/release/bitsurgeon"), "certify", "--pairs", str(out_dir / "bfcl-equal-simple-pairs.json"),
                "--margin-pp", "2.0", "--out", str(out_dir / "bfcl-equal-simple-passport.json")], check=True)
print("=== BFCL-EQUAL-SIMPLE COMPLETE ===", flush=True)
