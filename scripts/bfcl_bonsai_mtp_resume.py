import json
import os
import subprocess
import time
from pathlib import Path

from _paths import BS

os.environ["LD_LIBRARY_PATH"] = str(BS / "prism-llama") + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
os.environ["BS_LLAMA_SERVER"] = str(BS / "prism-llama/llama-server")
os.environ["BS_NGPU_LAYERS"] = "99"
os.environ["BS_SPLIT_MODE"] = "layer"
os.environ["BS_CTX"] = "32768"
os.environ["BS_NP"] = "4"
os.environ["BS_KV"] = "f16"
os.environ["BS_SERVER_ARGS"] = "--spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0.1"

import bfcl_runner as br
from transformers import AutoTokenizer

model = BS / "models/bonsai2.5/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B")
trigger_id = tok.convert_tokens_to_ids("<tool_call>")
tasks = br.load_tasks(800, stratified=True)
off_dir = BS / "work/bfcl-bonsai-27b-mtp-off"
on_dir = BS / "work/bfcl-bonsai-27b-mtp-on"
on_dir.mkdir(parents=True, exist_ok=True)
off_rows = [json.loads(line) for line in (off_dir / "bfcl-bonsai-27b-mtp-off-items.jsonl").read_text().splitlines() if line.strip()]
assert [r["id"] for r in off_rows] == [t["id"] for t in tasks]
off = [r["output"] for r in off_rows]

br.PORT = 8111
os.environ["BS_SERVER_LOG"] = str(on_dir / "server-on.log")
started = time.time()
print("running detached Bonsai MTP on on 800 tasks", flush=True)
on = br.run_side(model, tasks, False, tok, trigger_id)
finished = time.time()
(on_dir / "bfcl-bonsai-27b-mtp-on-items.jsonl").write_text(
    "".join(json.dumps({**task, "output": output}) + "\n" for task, output in zip(tasks, on)))
(on_dir / "mtp-timing-summary.json").write_text(json.dumps({"on": {"started": started, "finished": finished, "wall_seconds": finished - started}}, indent=1))

pairs = br.pairs_of(tasks, off, on)
(on_dir / "mtp-on-vs-off-pairs.json").write_text(json.dumps(pairs))
subprocess.run([str(br.CLI), "certify", "--pairs", str(on_dir / "mtp-on-vs-off-pairs.json"),
                "--margin-pp", "2", "--out", str(on_dir / "mtp-on-vs-off-passport.json")], check=True)
exact = {
    "n": len(tasks),
    "called_equal": sum(a["called"] == b["called"] for a, b in zip(off, on)),
    "tool_equal": sum(a["tool"] == b["tool"] for a, b in zip(off, on)),
    "json_equal": sum(a["json_ok"] == b["json_ok"] for a, b in zip(off, on)),
    "ast_equal": sum(a.get("ast_valid") == b.get("ast_valid") for a, b in zip(off, on)),
    "tool_calls_exact": sum(a.get("tool_calls") == b.get("tool_calls") for a, b in zip(off, on)),
    "content_exact": sum(a.get("content") == b.get("content") for a, b in zip(off, on)),
}
(on_dir / "mtp-exact-summary.json").write_text(json.dumps(exact, indent=1))
print(json.dumps(exact, indent=1))
