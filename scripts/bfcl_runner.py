"""BFCL v4 runner: official Gorilla ast_checker + exact 1-token logp(<tool_call>) probe
(cache_prompt=true) + explicit reasoning off/on. N>=750 across 5 categories.
Surgical failed-only bump decided on 60% split, recovery measured on untouched 40%.
"""
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from _paths import BS
CLI = BS / "bs-src/target/release/bitsurgeon"
LQ = BS / "llama.cpp/build/bin/llama-quantize"
SERVER = BS / "llama.cpp/build/bin/llama-server"
GORILLA = BS / "gorilla/berkeley-function-call-leaderboard"
sys.path.insert(0, str(GORILLA))
CATS = ["simple", "multiple", "parallel", "irrelevance", "live_irrelevance"]
NOCALL = {"irrelevance", "live_irrelevance"}
PORT = int(os.environ.get("BS_PORT", "8096"))

import types
_mc = types.ModuleType("bfcl_eval.constants.model_config")
_mc.MODEL_CONFIG_MAPPING = {"bitsurgeon": types.SimpleNamespace(underscore_to_dot=False)}
sys.modules["bfcl_eval.constants.model_config"] = _mc
try:
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
    HAVE_AST = True
except Exception as e:
    HAVE_AST = False
    print("AST unavailable:", e, flush=True)


def sanitize_schema(x):
    if isinstance(x, dict):
        for k, v in list(x.items()):
            if k == "type" and isinstance(v, str):
                x[k] = "object" if v in ("dict", "tuple", "any", "Any") else v
                if x[k] not in ("object", "array", "string", "number", "integer", "boolean", "null"):
                    x[k] = "object"
            else:
                sanitize_schema(v)
    elif isinstance(x, list):
        for v in x:
            sanitize_schema(v)

def load_tasks(limit=None, include_simple=True, stratified=False):
    tasks = []
    for cat in CATS:
        if cat == "simple" and not include_simple:
            continue
        f = BS / "bfcl" / f"BFCL_v4_{cat}.json"
        if cat == "simple" and not f.exists():
            f = GORILLA / "bfcl_eval/data/BFCL_v4_simple_python.json"
        if not f.exists():
            raise FileNotFoundError(f"missing BFCL category: {f}")
        pa_name = "simple_python" if cat == "simple" else cat
        pa_f = GORILLA / "bfcl_eval/data/possible_answer" / f"BFCL_v4_{pa_name}.json"
        pa = {}
        if pa_f.exists():
            try:
                raw = json.loads(pa_f.read_text())
            except json.JSONDecodeError:
                raw = [json.loads(l) for l in pa_f.read_text().splitlines() if l.strip()]
            entries = raw if isinstance(raw, list) else [raw]
            for r in entries:
                if isinstance(r, dict) and "id" in r:
                    pa[r["id"]] = r.get("ground_truth", r)
        elif cat not in NOCALL:
            raise FileNotFoundError(f"missing BFCL possible answers: {pa_f}")
        for l in f.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            flat = []
            for turn in r["question"]:
                flat.extend(turn if isinstance(turn, list) else [turn])
            msgs = [{**m, "content": m.get("content") if m.get("role") == "assistant" else m.get("content", "")} for m in flat]
            raw_funcs = r.get("function", [])
            funcs = []
            for f in raw_funcs:
                ff = json.loads(json.dumps(f))
                sanitize_schema(ff.get("parameters", {}))
                funcs.append({"type": "function", "function": ff})
            tasks.append({"id": r["id"], "cat": cat, "messages": msgs,
                          "tools": funcs, "raw_tools": raw_funcs, "expect_call": cat not in NOCALL,
                          "possible": pa.get(r["id"])})
    missing_answers = [t["id"] for t in tasks if t["expect_call"] and t["possible"] is None]
    if missing_answers:
        raise RuntimeError(f"missing possible answers for {len(missing_answers)} BFCL tasks: {missing_answers[:5]}")
    rng = np.random.default_rng(11)
    if limit and stratified:
        grouped = {}
        for t in tasks:
            grouped.setdefault(t["cat"], []).append(t)
        tasks = []
        for cat in CATS:
            g = grouped.get(cat, [])
            rng.shuffle(g)
            tasks.extend(g[:limit // len(CATS)])
        rng.shuffle(tasks)
    else:
        idx = rng.permutation(len(tasks))
        tasks = [tasks[i] for i in idx]
        if limit:
            tasks = tasks[:limit]
    return tasks


def ast_valid(task, tool_calls):
    if not HAVE_AST or task["possible"] is None:
        return None
    from bfcl_eval.constants.enums import Language
    model_result = [{tc["function"]["name"]: json.loads(tc["function"]["arguments"])} for tc in tool_calls]
    res = ast_checker(model_name="bitsurgeon", test_category=task["cat"], possible_answer=task["possible"],
                      model_output=model_result, func_description=task["raw_tools"],
                      language=Language.PYTHON)
    return bool(res.get("valid", False)) if isinstance(res, dict) else bool(res)


def wait_health(timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(2)
    raise RuntimeError("server not healthy")


def post(path, body, timeout=300):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors=chr(39)+chr(39))}")


def run_side(model, tasks, reasoning, tok, trigger_id):
    if not HAVE_AST:
        raise RuntimeError("official BFCL ast_checker is unavailable; refusing to evaluate")
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", PORT)) == 0:
            raise RuntimeError(f"port {PORT} is already occupied; refusing to evaluate against an unknown server")
    server = Path(os.environ.get("BS_LLAMA_SERVER", SERVER))
    kv = os.environ.get("BS_KV", "q8_0")
    extra_args = shlex.split(os.environ.get("BS_SERVER_ARGS", ""))
    server_log = None
    log_args = ["--log-disable"]
    if os.environ.get("BS_SERVER_LOG"):
        server_log = open(os.environ["BS_SERVER_LOG"], "w")
        log_args = []
    proc = subprocess.Popen([str(server), "-m", str(model), "--port", str(PORT), "--host", "127.0.0.1",
                             "-ngl", os.environ.get("BS_NGPU_LAYERS", "99"), "-sm", os.environ.get("BS_SPLIT_MODE", "layer"), "-fa", "on", "-fit", "off", "-ctk", kv, "-ctv", kv, "-lm", "mmap",
                             "-c", os.environ.get("BS_CTX", "65536"), "-np", os.environ.get("BS_NP", "8"), "--jinja", *log_args, *extra_args],
                            stdout=server_log if server_log else subprocess.DEVNULL,
                            stderr=server_log if server_log else subprocess.DEVNULL)
    out = []
    try:
        wait_health()
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited during startup on port {PORT}; check for a port collision")
        done = [0]
        early_uncensored = [0]
        lock = threading.Lock()
        def one(t):
            rec = {"id": t["id"], "cat": t["cat"], "expect_call": t["expect_call"]}
            try:
                r = post("/v1/chat/completions", {"messages": t["messages"], "tools": t["tools"],
                         "tool_choice": "auto", "temperature": 0.0, "max_tokens": 2048 if reasoning else 512,
                         "chat_template_kwargs": {"enable_thinking": reasoning}})
                msg = r["choices"][0]["message"]
                tcs = msg.get("tool_calls") or []
                rec["called"] = len(tcs) > 0
                rec["tool"] = tcs[0]["function"]["name"] if tcs else None
                rec["json_ok"] = bool(tcs) and all(_json_ok(tc) for tc in tcs)
                if not tcs:
                    rec["ast_valid"] = not t["expect_call"]
                elif not rec["json_ok"]:
                    rec["ast_valid"] = False
                else:
                    try:
                        rec["ast_valid"] = ast_valid(t, tcs)
                    except Exception as exc:
                        rec["ast_valid"] = None
                        rec["ast_error"] = str(exc)
                rec["len"] = r.get("usage", {}).get("completion_tokens", 0)
                rec["finish_reason"] = r["choices"][0].get("finish_reason")
                content = msg.get("content") or ""
                rec["content"] = content
                rec["tool_calls"] = tcs
                rec["think_chars"] = len(content.split("</think>")[0]) if "</think>" in content else len(content)
                rec["truncated_think"] = bool(reasoning and "</think>" not in content and r["choices"][0].get("finish_reason") == "length")
            except Exception as e:
                rec.update(called=False, tool=None, json_ok=False, ast_valid=None, len=0, error=str(e))
            if rec.get("ast_error"):
                raise RuntimeError(f"AST evaluation failed for task {rec.get('id')}: {rec['ast_error']}")
            # exact 1-token decision probe with cached prompt prefix
            try:
                prefix = tok.apply_chat_template(t["messages"], tools=t["tools"],
                                                 add_generation_prompt=True, tokenize=False,
                                                 enable_thinking=reasoning)
                pr = post("/completion", {"prompt": prefix, "n_predict": 1, "n_probs": 200,
                                          "cache_prompt": True, "temperature": 0.0})
                probs = pr.get("probs") or pr.get("completion_probabilities") or []
                lp = {}
                for p in probs:
                    candidates = [p] + (p.get("top_logprobs") or [])
                    for tp in candidates:
                        tid = tp.get("tok_id", tp.get("id"))
                        if tid is None:
                            tid = tok.convert_tokens_to_ids(tp.get("token", ""))
                        if tid is None:
                            continue
                        if tp.get("logprob") is not None:
                            lp[tid] = float(tp["logprob"])
                        elif tp.get("prob") is not None:
                            lp[tid] = float(np.log(max(float(tp["prob"]), 1e-30)))
                rec["first_token_logprobs"] = probs
                if trigger_id in lp:
                    non = [v for k, v in lp.items() if k != trigger_id]
                    rec["margin"] = float(lp[trigger_id] - max(non))
                    rec["margin_censored"] = False
                else:
                    rec["margin"] = None
                    rec["margin_censored"] = True
            except Exception as e:
                rec["margin"] = None
                rec["margin_censored"] = True
                rec["probe_error"] = str(e)
            with lock:
                done[0] += 1
                early = done[0] <= 10
                if not rec.get("margin_censored", True):
                    early_uncensored[0] += 1
                fail = early and (bool(rec.get("probe_error")) or not rec.get("first_token_logprobs"))
                if done[0] == 10 and early_uncensored[0] == 0:
                    fail = True
                if done[0] % 50 == 0:
                    calls = sum(bool(x.get("called")) for x in out_done)
                    print(f"  progress {done[0]}/{len(tasks)} pred_call={calls}", flush=True)
            if fail:
                reason = rec.get("probe_error") or ("empty probability response" if not rec.get("first_token_logprobs") else "all first ten margins censored")
                raise RuntimeError(f"margin probe failed on early task {rec.get('id')}: {reason}")
            return rec
        out_done = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            for rec in ex.map(one, tasks):
                out_done.append(rec)
        out = out_done
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        if server_log is not None:
            server_log.close()
    return out


def _json_ok(tc):
    try:
        json.loads(tc["function"]["arguments"])
        return True
    except Exception:
        return False


def margin_summary(base, quant):
    pairs = [(b.get("margin"), q.get("margin")) for b, q in zip(base, quant)
             if b.get("margin") is not None and q.get("margin") is not None
             and not b.get("margin_censored") and not q.get("margin_censored")]
    cens = float(np.mean([bool(x.get("margin_censored")) for x in base])) if base else 0.0
    if len(pairs) < 8:
        return {"n": len(pairs), "censored_frac": cens, "identifiable": False}
    m = np.array([x[0] for x in pairs]); mq = np.array([x[1] for x in pairs])
    c, b = np.polyfit(m, mq, 1)
    sd = float(m.std())
    return {"n": len(pairs), "censored_frac": cens, "base_margin_std": sd,
            "c": float(c), "b": float(b), "identifiable": sd >= 0.05}

def expected_tool(task):
    names = [f["function"]["name"] for f in task["tools"]]
    p = task.get("possible")
    if isinstance(p, dict) and "ground_truth" in p:
        p = p["ground_truth"]
    found = []
    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in names:
                    found.append(k)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(p)
    return found[0] if found else None

def pairs_of(tasks, base, quant):
    return [{"expect_call": t["expect_call"], "expect_tool": (list(t["possible"][0].keys())[0] if isinstance(t["possible"], list) and t["possible"] and isinstance(t["possible"][0], dict) else None) if t["expect_call"] else None,
             "base": {"called": b["called"], "tool": b["tool"], "json_ok": bool(b["json_ok"]), "ast_valid": b.get("ast_valid")},
             "quant": {"called": q["called"], "tool": q["tool"], "json_ok": bool(q["json_ok"]), "ast_valid": q.get("ast_valid")}}
            for t, b, q in zip(tasks, base, quant)]


def main():
    work = Path(sys.argv[1])
    out_dir = Path(os.environ.get("BS_OUT_DIR", str(work)))
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = sys.argv[2] if len(sys.argv) > 2 else "off"
    tag = os.environ.get("BS_OUTPUT_TAG", "")
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(BS / "models" / work.name))
    trigger_id = tok.convert_tokens_to_ids("<tool_call>")
    tasks = load_tasks(limit, stratified=os.environ.get("BS_STRATIFIED") == "1")
    n = len(tasks)
    cut = int(n * 0.6)
    bump_tasks, eval_tasks = tasks[:cut], tasks[cut:]
    print(f"BFCL v4: {n} tasks ({cut} bump-split / {n-cut} held-out), reasoning={mode}, AST={HAVE_AST}", flush=True)
    base_model = work / "model-f16.gguf"
    base_cache_path = os.environ.get("BS_BASE_CACHE")
    base_cache = json.loads(Path(base_cache_path).read_text()) if base_cache_path else {}
    if not base_model.exists() or base_model.stat().st_size > 40 * 2**30:
        base_model = work / "stock-q4_k_m.gguf"  # large MoE: Q4_K_M reference, disclosed
    quant_model = work / (sys.argv[4] if len(sys.argv) > 4 else "bs-quality.gguf")
    reasoning = mode == "on"
    base_all = [base_cache[t["id"]] for t in tasks] if base_cache else run_side(base_model, tasks, reasoning, tok, trigger_id)
    quant_all = run_side(quant_model, tasks, reasoning, tok, trigger_id)
    (out_dir / f"bfcl-{tag}{mode}-items.jsonl").write_text(
        "".join(json.dumps({**t, "base": b, "quant": q}) + "\n" for t, b, q in zip(tasks, base_all, quant_all)))
    (out_dir / f"bfcl-{tag}{mode}-pairs.json").write_text(json.dumps(pairs_of(tasks, base_all, quant_all)))
    pr = subprocess.run([str(CLI), "certify", "--pairs", str(out_dir / f"bfcl-{tag}{mode}-pairs.json"),
                         "--margin-pp", "2.0", "--out", str(out_dir / f"bfcl-{tag}{mode}-passport.json")],
                        capture_output=True, text=True, check=True)
    print(pr.stdout, flush=True)
    ms = margin_summary(base_all, quant_all)
    (out_dir / f"bfcl-{tag}{mode}-margin.json").write_text(json.dumps(ms, indent=1))
    print("margin summary:", ms, flush=True)
    # surgical traceback on bump-split failures, recovery on held-out
    failed = [t for t, b, q in zip(bump_tasks, base_all[:cut], quant_all[:cut])
              if b["called"] == t["expect_call"] and q["called"] != t["expect_call"]]
    print(f"whether-to-call failures on bump-split: {len(failed)}", flush=True)
    history = []
    if failed and mode == "off" and os.environ.get("BS_SKIP_AUTOBUMP") != "1":
        fp = work / "bfcl-failed.jsonl"
        fp.write_text("".join(json.dumps({"messages": t["messages"], "text": next(m["content"] for m in reversed(t["messages"]) if m.get("role") == "user" and m.get("content"))}) + "\n"
                            for t in failed[:25]))
        subprocess.run([str(BS / ".venv/bin/python"), "-m", "bitsurgeon_worker.cli",
                        "--model", str(BS / "models" / work.name), "--failed-only", str(fp),
                        "--out", str(work / "fdiag-failed"), "--libggml",
                        str(BS / "llama.cpp/build/bin/libggml-base.so"), "--device", "cuda:0",
                        "--tokens", "4096"], cwd=str(BS / "worker"), check=True)
        sys.path.insert(0, str(BS))
        from passport import bump_recipe
        fs = json.loads((work / "fdiag-failed/scores.json").read_text())["tensors"]
        import yaml
        cur = yaml.safe_load((work / "recipe-quality.yaml").read_text())["tensors"]
        ranked = sorted(fs, key=lambda t: -t["scores"].get(cur.get(t["name"], "q4_k").lower(), 0))
        forced = [t["name"] for t in ranked[:5]]
        print("surgical targets:", forced, flush=True)
        for it in range(2):
            rec = bump_recipe(work, work / "fdiag-failed/scores.json", forced=forced)
            if rec is None:
                break
            nm = work / f"bs-surg-{it+1}.gguf"
            r = subprocess.run([str(CLI), "export", str(work / "model-f16.gguf"), "--recipe", str(rec),
                                "--llama-quantize", str(LQ), "--out", str(nm),
                                "--imatrix", str(work / "imatrix.dat"), "--threads", "16"],
                               capture_output=True, text=True)
            if "OK: all" not in r.stdout:
                print("surgical export failed", r.stderr[-300:], flush=True)
                break
            q_eval = run_side(nm, eval_tasks, False, tok, trigger_id)
            b_eval = base_all[cut:]
            p2 = pairs_of(eval_tasks, b_eval, q_eval)
            (out_dir / f"bfcl-recover-{it+1}-pairs.json").write_text(json.dumps(p2))
            r2 = subprocess.run([str(CLI), "certify", "--pairs", str(out_dir / f"bfcl-recover-{it+1}-pairs.json"),
                                 "--margin-pp", "2.0", "--out", str(out_dir / f"bfcl-recover-{it+1}.json")],
                                capture_output=True, text=True, check=True)
            print(f"recovery iter {it+1} on held-out:\n{r2.stdout}", flush=True)
            history.append({"iter": it + 1, "targets": forced, "report": r2.stdout})
            d = json.loads((out_dir / f"bfcl-recover-{it+1}.json").read_text())
            if d.get("whether_to_call", {}).get("counts", {}).get("drops", 1) == 0:
                break
    (out_dir / f"bfcl-{tag}{mode}-history.json").write_text(json.dumps(history, indent=1))
    print(f"=== BFCL {mode} COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()