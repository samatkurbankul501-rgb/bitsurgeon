import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft")
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--server", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    cmd = [args.server, "-m", args.model, "--host", "127.0.0.1", "--port", str(args.port),
           "-ngl", "99", "-fa", "on", "-fit", "off", "-c", str(args.ctx), "-np", "1",
           "-ctk", "f16", "-ctv", "f16", "--jinja", "--log-disable"]
    if args.draft:
        cmd += ["--spec-draft-model", args.draft, "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
    elif args.mtp:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-min", "0",
                "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.1"]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.time() + 300
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(2)
        else:
            raise RuntimeError("llama-server did not become healthy")

        rows = []
        prompt = "quantization " * 512
        warmup = {"prompt": prompt, "n_predict": 16, "temperature": 0.0, "cache_prompt": True}
        warm_req = urllib.request.Request(f"http://127.0.0.1:{args.port}/completion",
                                          data=json.dumps(warmup).encode(),
                                          headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(warm_req, timeout=600) as r:
            json.load(r)
        for rep in range(args.reps):
            body = {"prompt": prompt, "n_predict": 128, "temperature": 0.0, "cache_prompt": False}
            req = urllib.request.Request(f"http://127.0.0.1:{args.port}/completion",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            started = time.perf_counter()
            with urllib.request.urlopen(req, timeout=600) as r:
                data = json.load(r)
            wall = time.perf_counter() - started
            timings = data.get("timings", {})
            predicted = int(timings.get("predicted_n", 0))
            rows.append({"rep": rep, "predicted_tokens": predicted, "wall_seconds": wall,
                         "wall_tok_s": predicted / wall,
                         "server_tok_s": timings.get("predicted_per_second"),
                         "prompt_per_second": timings.get("prompt_per_second")})
        result = {"model": args.model, "draft": args.draft, "mtp": args.mtp, "gpu": args.gpu, "ctx": args.ctx,
                  "command": cmd, "rows": rows,
                  "median_wall_tok_s": sorted(r["wall_tok_s"] for r in rows)[len(rows) // 2]}
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result, indent=1))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
