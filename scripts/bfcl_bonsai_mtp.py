import json
import os
import subprocess
import sys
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

import bfcl_runner as br
from transformers import AutoTokenizer

model = BS / "models/bonsai2.5/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B")
trigger_id = tok.convert_tokens_to_ids("<tool_call>")
tasks = br.load_tasks(800, stratified=True)
assert len(tasks) == 800

runs = {}
timings = {}
for label, port, extra in (
    ("off", 8110, ""),
    ("on", 8111, "--spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0.1"),
):
    os.environ["BS_SERVER_ARGS"] = extra
    br.PORT = port
    out_dir = BS / "work" / f"bfcl-bonsai-27b-mtp-{label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["BS_SERVER_LOG"] = str(out_dir / f"server-{label}.log")
    print(f"running Bonsai MTP {label} on {len(tasks)} tasks", flush=True)
    started = time.time()
    rows = br.run_side(model, tasks, False, tok, trigger_id)
    timings[label] = {"started": started, "finished": time.time(), "wall_seconds": time.time() - started}
    (out_dir / f"bfcl-bonsai-27b-mtp-{label}-items.jsonl").write_text(
        "".join(json.dumps({**task, "output": output}) + "\n" for task, output in zip(tasks, rows)))
    runs[label] = rows

pairs = br.pairs_of(tasks, runs["off"], runs["on"])
out_dir = BS / "work/bfcl-bonsai-27b-mtp-on"
(out_dir / "mtp-on-vs-off-pairs.json").write_text(json.dumps(pairs))
subprocess.run([str(br.CLI), "certify", "--pairs", str(out_dir / "mtp-on-vs-off-pairs.json"),
                "--margin-pp", "2", "--out", str(out_dir / "mtp-on-vs-off-passport.json")], check=True)

exact = {
    "n": len(tasks),
    "called_equal": sum(a["called"] == b["called"] for a, b in zip(runs["off"], runs["on"])),
    "tool_equal": sum(a["tool"] == b["tool"] for a, b in zip(runs["off"], runs["on"])),
    "json_equal": sum(a["json_ok"] == b["json_ok"] for a, b in zip(runs["off"], runs["on"])),
    "ast_equal": sum(a.get("ast_valid") == b.get("ast_valid") for a, b in zip(runs["off"], runs["on"])),
    "tool_calls_exact": sum(a.get("tool_calls") == b.get("tool_calls") for a, b in zip(runs["off"], runs["on"])),
    "content_exact": sum(a.get("content") == b.get("content") for a, b in zip(runs["off"], runs["on"])),
}
(out_dir / "mtp-exact-summary.json").write_text(json.dumps(exact, indent=1))
(out_dir / "mtp-timing-summary.json").write_text(json.dumps(timings, indent=1))
print(json.dumps(exact, indent=1))
