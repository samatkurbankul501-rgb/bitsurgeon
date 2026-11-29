"""Debug raw llama-server /completion n_probs response for BFCL decision margin."""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from _paths import BS
sys.path.insert(0, str(BS))
from bfcl_runner import load_tasks  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

port = 8097
model = BS / "work/Qwen3-8B/bs-quality.gguf"
proc = subprocess.Popen([str(BS / "llama.cpp/build/bin/llama-server"), "-m", str(model),
                         "--port", str(port), "--host", "127.0.0.1", "-ngl", "99", "-fa", "on",
                         "-ctk", "q8_0", "-ctv", "q8_0", "-c", "16384", "-np", "8",
                         "--jinja", "--log-disable"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(120):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(2)
    tok = AutoTokenizer.from_pretrained(str(BS / "models/Qwen3-8B"))
    task = next(t for t in load_tasks() if t["cat"] == "multiple")
    prefix = tok.apply_chat_template(task["messages"], tools=task["tools"],
                                     add_generation_prompt=True, tokenize=False, enable_thinking=False)
    body = {"prompt": prefix, "n_predict": 1, "n_probs": 5, "cache_prompt": True, "temperature": 0.0}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    print("top-level keys:", list(d.keys()))
    print("probs:", json.dumps(d.get("probs"), ensure_ascii=False)[:1500])
    print("trigger_id:", tok.convert_tokens_to_ids("<tool_call>"))
    print("content:", d.get("content"))
finally:
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()