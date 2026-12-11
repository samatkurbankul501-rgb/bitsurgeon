import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

from _paths import BS

os.environ["LD_LIBRARY_PATH"] = str(BS / "prism-llama") + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2"

import bfcl_runner as br
from transformers import AutoTokenizer

off_path = BS / "work/bfcl-bonsai-27b-mtp-off/bfcl-bonsai-27b-mtp-off-items.jsonl"
off_rows = [json.loads(line) for line in off_path.read_text().splitlines() if line.strip()][:10]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B")
out_dir = BS / "work/bonsai-strip-smoke"
out_dir.mkdir(parents=True, exist_ok=True)


def vram_for(pid):
    smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return sum(int(line.split(",")[1]) for line in smi.splitlines() if line.split(",")[0].strip() == str(pid))


def run(model, label, port):
    cmd = [str(BS / "prism-llama/llama-server"), "-m", str(model), "--port", str(port), "--host", "127.0.0.1",
           "-ngl", "99", "-sm", "layer", "-fa", "on", "-fit", "off", "-ctk", "f16", "-ctv", "f16", "-lm", "mmap",
           "-c", "32768", "-np", "4", "--jinja"]
    log = open(out_dir / f"{label}.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=log)
    try:
        deadline = time.time() + 300
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"{label} server exited")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(1)
        else:
            raise RuntimeError(f"{label} server did not become healthy")
        loaded_vram = vram_for(proc.pid)
        outputs = []
        for row in off_rows:
            body = {"messages": row["messages"], "tools": row["tools"], "tool_choice": "auto", "temperature": 0.0,
                    "max_tokens": 512, "chat_template_kwargs": {"enable_thinking": False}}
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.load(r)
            msg = data["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            rec = {"id": row["id"], "called": bool(calls), "tool": calls[0]["function"]["name"] if calls else None,
                   "json_ok": bool(calls) and all(br._json_ok(tc) for tc in calls),
                   "content": msg.get("content") or "", "tool_calls": calls}
            rec["ast_valid"] = br.ast_valid(row, calls) if calls and rec["json_ok"] else (not row["expect_call"] if not calls else False)
            outputs.append(rec)
        return {"loaded_vram_mib": loaded_vram, "after_requests_vram_mib": vram_for(proc.pid), "outputs": outputs}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


original = run(BS / "models/bonsai2.5/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", "original", 8112)
stripped = run(BS / "models/bonsai2.5/Ternary-Bonsai-2.5-27B-PTQ1_0-stripped.gguf", "stripped", 8113)
a, b = original["outputs"], stripped["outputs"]
report = {
    "n": len(a),
    "original_loaded_vram_mib": original["loaded_vram_mib"],
    "stripped_loaded_vram_mib": stripped["loaded_vram_mib"],
    "vram_delta_mib": stripped["loaded_vram_mib"] - original["loaded_vram_mib"],
    "called_equal": sum(x["called"] == y["called"] for x, y in zip(a, b)),
    "tool_calls_exact": sum(x.get("tool_calls") == y.get("tool_calls") for x, y in zip(a, b)),
    "content_exact": sum(x.get("content") == y.get("content") for x, y in zip(a, b)),
    "original": a,
    "stripped": b,
}
(out_dir / "strip-ab.json").write_text(json.dumps(report, indent=1))
print(json.dumps({k: v for k, v in report.items() if k not in ("original", "stripped")}, indent=1))
