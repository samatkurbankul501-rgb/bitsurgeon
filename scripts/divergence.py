"""Divergence@32: greedy 32-token trajectory mismatch base vs quant (Unsloth-style metric).

Fixes reasoning state (enable_thinking=false), temperature 0. Reports mean/p90 divergence.
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from _paths import BS
SERVER = BS / "llama.cpp/build/bin/llama-server"
PORT = 8094


def post(path, body, timeout=120):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wait_health(timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("server not healthy")


def trajectories(model: Path, prompts: list[str]) -> list[list[int]]:
    proc = subprocess.Popen([str(SERVER), "-m", str(model), "--port", str(PORT),
                             "--host", "127.0.0.1", "-ngl", "99", "-fa", "on",
                             "-ctk", "q8_0", "-ctv", "q8_0", "-c", "4096",
                             "--jinja", "--log-disable"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_health()
        out = []
        for p in prompts:
            r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": p}],
                                              "temperature": 0.0, "max_tokens": 32,
                                              "chat_template_kwargs": {"enable_thinking": False}})
            text = r["choices"][0]["message"]["content"] or ""
            ids = post("/tokenize", {"content": text}).get("tokens", [])
            out.append(ids[:32])
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


def main():
    work = Path(sys.argv[1])
    tasks = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines() if l.strip()]
    prompts = [t["messages"][0]["content"] for t in tasks[:40]]
    base = trajectories(work / "model-f16.gguf", prompts)
    quant = trajectories(work / "bs-quality.gguf", prompts)
    divs = []
    for b, q in zip(base, quant):
        n = max(len(b), len(q), 1)
        diff = sum(1 for i in range(n) if (b[i] if i < len(b) else None) != (q[i] if i < len(q) else None))
        divs.append(diff / n)
    divs_sorted = sorted(divs)
    report = {"n_prompts": len(prompts), "n_tokens": 32, "reasoning": "off",
              "mean_divergence": sum(divs) / len(divs),
              "p90_divergence": divs_sorted[int(len(divs) * 0.9)],
              "max_divergence": max(divs)}
    (work / "divergence.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()