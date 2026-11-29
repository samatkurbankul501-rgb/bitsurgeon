"""Batched generation throughput: llama-server -np 8, 8 concurrent streams x 3 requests.
Aggregate tok/s = total generated tokens / wall time (the c16-style regime from the audit).
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from _paths import BS
SERVER = BS / "llama.cpp/build/bin/llama-server"
model = sys.argv[1]
port = int(sys.argv[2]) if len(sys.argv) > 2 else 8095
proc = subprocess.Popen([str(SERVER), "-m", model, "--port", str(port), "--host", "127.0.0.1",
                         "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
                         "-c", os.environ.get("BS_BATCH_CTX", "16384"), "-np", "8", "--log-disable"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    t0 = time.time()
    while time.time() - t0 < 180:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(2)
    prompt = "quantization " * 512
    results = []
    lock = threading.Lock()

    def stream():
        for _ in range(3):
            body = {"prompt": prompt, "n_predict": 128, "temperature": 0.0, "cache_prompt": False}
            req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    d = json.load(r)
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"HTTP {e.code}: {e.read().decode()}")
            with lock:
                results.append(int(d.get("timings", {}).get("predicted_n", d.get("tokens_predicted", 0))))

    ts = [threading.Thread(target=stream) for _ in range(8)]
    start = time.time()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    wall = time.time() - start
    print(f"{Path(model).name}: aggregate={sum(results)/wall:.1f} tok/s over 8 slots "
          f"({sum(results)} tokens / {wall:.1f}s), per-stream={sum(results)/wall/8:.1f}")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()