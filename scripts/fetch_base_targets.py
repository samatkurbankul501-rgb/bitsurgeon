"""Fetch actual F16 base responses for the 83 failed BFCL17 off cases (no full rerun)."""
import json
import sys
from pathlib import Path

from _paths import BS
sys.path.insert(0, str(BS))
import bfcl_runner as br  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

work = BS / "work/Qwen3-8B"
tasks = br.load_tasks(include_simple=False)
rows = [json.loads(l) for l in (work / "bfcl-off-items.jsonl").read_text().splitlines() if l.strip()]
cut = int(len(tasks) * 0.6)
selected = [json.loads(l) for l in (work / "bfcl-failed-replay.jsonl").read_text().splitlines() if l.strip()]
selected_msgs = {json.dumps(r["messages"], sort_keys=True) for r in selected}
failed = [t for t in tasks if json.dumps(t["messages"], sort_keys=True) in selected_msgs]
tok = AutoTokenizer.from_pretrained(str(BS / "models/Qwen3-8B"))
trigger = tok.convert_tokens_to_ids("<tool_" + "call>")
out = br.run_side(work / "model-f16.gguf", failed, False, tok, trigger)
valid = [r for r in out if r.get("content") or r.get("tool_calls")]
if len(valid) != len(failed):
    raise SystemExit(f"base target fetch incomplete: {len(valid)}/{len(failed)}")
(work / "base-targets.json").write_text(json.dumps({t["id"]: r for t, r in zip(failed, out)}, indent=1))
print(f"saved {len(out)} actual base responses", flush=True)
print("=== BASE-TARGETS COMPLETE ===", flush=True)
