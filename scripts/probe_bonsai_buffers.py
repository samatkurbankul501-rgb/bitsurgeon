import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

from _paths import BS

model = Path(os.environ.get("BS_PROBE_MODEL", BS / "models/bonsai2.5/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"))
label_prefix = os.environ.get("BS_PROBE_LABEL", "bonsai")
out_dir = BS / "work" / f"{label_prefix}-buffer-probe"
out_dir.mkdir(parents=True, exist_ok=True)
results = {}
for gpus in ("0", "0,1,2"):
    label = "1gpu" if gpus == "0" else "3gpu"
    port = 8120 if gpus == "0" else 8121
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = gpus
    env["LD_LIBRARY_PATH"] = str(BS / "prism-llama") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    cmd = [str(BS / "prism-llama/llama-server"), "-m", str(model), "--port", str(port), "--host", "127.0.0.1",
           "-ngl", "99", "-sm", "layer", "-fa", "on", "-fit", "off", "-ctk", "f16", "-ctv", "f16", "-lm", "mmap",
           "-c", "32768", "-np", "4", "--jinja", "--no-warmup", "--verbose"]
    log_path = out_dir / f"{label}.log"
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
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
            smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, check=True).stdout
            used = sum(int(line.split(",")[1]) for line in smi.splitlines() if line.split(",")[0].strip() == str(proc.pid))
            results[label] = {"vram_mib": used, "log": str(log_path)}
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
    lines = log_path.read_text(errors="ignore").splitlines()
    relevant = [line for line in lines if re.search(r"buffer|KV self|recurrent|CUDA0|CUDA1|CUDA2|model load|llama_kv", line, re.I)]
    results[label]["relevant"] = relevant
(out_dir / "summary.json").write_text(json.dumps(results, indent=1))
print(json.dumps(results, indent=1))
