"""Evaluate a suffix-selected 8B candidate on all 1924 immutable BFCL tasks."""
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
suffix = os.environ.get("BS_EQUAL_SUFFIX", "")
model = work / f"bs-2opt-equal{suffix}.gguf"
out_dir = work / f"bfcl-8b-equal{suffix}"
out_dir.mkdir(parents=True, exist_ok=True)
tasks = br.load_tasks(include_simple=True)
cache = json.loads((work / "bfcl-base-cache-off.json").read_text())
base = []
for task in tasks:
    rec = cache[task["id"]]
    calls = rec.get("tool_calls") or []
    rec["ast_valid"] = (not task["expect_call"]) if not calls else (False if not rec.get("json_ok") else br.ast_valid(task, calls))
    base.append(rec)
tok = AutoTokenizer.from_pretrained(str(BS / "models/Qwen3-8B"))
quant = br.run_side(model, tasks, False, tok, tok.convert_tokens_to_ids("<tool_" + "call>"))
(out_dir / f"bfcl-equal{suffix}-off-items.jsonl").write_text(
    "".join(json.dumps({**t, "base": b, "quant": q}) + "\n" for t, b, q in zip(tasks, base, quant)))
pairs = br.pairs_of(tasks, base, quant)
(out_dir / f"bfcl-equal{suffix}-off-pairs.json").write_text(json.dumps(pairs))
subprocess.run([str(BS / "bs-src/target/release/bitsurgeon"), "certify", "--pairs", str(out_dir / f"bfcl-equal{suffix}-off-pairs.json"),
                "--margin-pp", "2.0", "--out", str(out_dir / f"bfcl-equal{suffix}-off-passport.json")], check=True)
(out_dir / f"bfcl-equal{suffix}-off-margin.json").write_text(json.dumps(br.margin_summary(base, quant), indent=1))
print(f"=== BFCL-EQUAL{suffix.upper()}-8B COMPLETE ===", flush=True)
