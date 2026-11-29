"""Cache F16 BFCL v4 base responses for 30B once (all 3 GPUs)."""
import json
import os
import sys
from pathlib import Path

from _paths import BS
sys.path.insert(0, str(BS))
import bfcl_runner as br  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

work = BS / "work/Qwen3-30B-A3B"
mode = sys.argv[1]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
tasks = br.load_tasks(limit, stratified=os.environ.get("BS_STRATIFIED") == "1")
tok = AutoTokenizer.from_pretrained(str(BS / "models/Qwen3-30B-A3B"))
trigger = tok.convert_tokens_to_ids("<tool_" + "call>")
out = br.run_side(work / "model-f16.gguf", tasks, mode == "on", tok, trigger)
(work / f"bfcl-base30b-{mode}.json").write_text(json.dumps({t["id"]: r for t, r in zip(tasks, out)}, indent=1))
print(f"cached {len(out)} F16 base responses for {mode}", flush=True)
print(f"=== BFCL-BASE30B-{mode} COMPLETE ===", flush=True)
