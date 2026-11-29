"""Agentic passport orchestrator: base vs quant via llama-server, then Rust certify + auto-bump.

Fixes reasoning state (enable_thinking=false), temperature 0, native chat template (--jinja).
Small smoke set carries an explicit power warning from the certify step (arXiv:2608.15046).
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

from _paths import BS
CLI = BS / "bs-src/target/release/bitsurgeon"
SERVER = BS / "llama.cpp/build/bin/llama-server"
PORT = 8093


def class_margin(resp, trigger_id, tok):
    """whether-to-call decision margin: logp(tool-call trigger) - best non-trigger logprob.
    Skips the think block; censored=True when trigger absent from top_logprobs (upper bound)."""
    try:
        content = resp["choices"][0]["logprobs"]["content"]
    except Exception:
        return None, True
    texts = [c.get("token", "") for c in content]
    idx = 0
    if any("<think>" in t for t in texts[:3]):
        idx = len(content)
        for j, t in enumerate(texts):
            if "</think>" in t:
                idx = j + 1
                break
    if idx >= len(content):
        return None, True
    tops = content[idx].get("top_logprobs") or []
    if not tops:
        return None, True
    ids = [tok.convert_tokens_to_ids(t["token"]) for t in tops]
    non = [t["logprob"] for t, i in zip(tops, ids) if i != trigger_id]
    if not non:
        return None, True
    best_non = max(non)
    trig = [t["logprob"] for t, i in zip(tops, ids) if i == trigger_id]
    if trig:
        return trig[0] - best_non, False
    return tops[-1]["logprob"] - best_non, True


def first_logprob(resp):
    """Log-odds margin of the first generated token: log p1 - log p2 (NOT raw logprob)."""
    try:
        c0 = resp["choices"][0]["logprobs"]["content"][0]
        tops = c0.get("top_logprobs") or []
        if len(tops) >= 2:
            return c0["logprob"] - tops[1]["logprob"]
        return c0["logprob"]
    except Exception:
        return None


def margin_fit(base, quant):
    """m' = c*m + b + eps on paired first-token log-odds margins (arXiv:2608.06564 law)."""
    pairs = [(b["margin"], q["margin"]) for b, q in zip(base, quant)
             if b.get("margin") is not None and q.get("margin") is not None
             and not b.get("margin_censored") and not q.get("margin_censored")]
    cens = float(np.mean([bool(x.get("margin_censored")) for x in base])) if base else 0.0
    if len(pairs) < 8:
        return {"n": len(pairs), "censored_frac": cens, "identifiable": False,
                "note": "too few uncensored decision margins"}
    m = np.array([p[0] for p in pairs]); mq = np.array([p[1] for p in pairs])
    c, b = np.polyfit(m, mq, 1)
    resid = mq - (c * m + b)
    sd = float(m.std())
    return {"c": float(c), "b": float(b), "rmse": float(np.sqrt(np.mean(resid ** 2))), "n": len(pairs),
            "base_margin_std": sd, "censored_frac": cens,
            "identifiable": sd >= 0.05,
            "note": None if sd >= 0.05 else "base margins degenerate at ceiling; slope unidentifiable on this task set"}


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
    raise RuntimeError("llama-server did not become healthy")


def run_side(model: Path, tasks: list, tools: list, trigger_id=None, tok=None) -> list:
    proc = subprocess.Popen([
        str(SERVER), "-m", str(model), "--port", str(PORT), "--host", "127.0.0.1",
        "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-c", "4096",
        "--jinja", "--log-disable",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_health()
        out = []
        for t in tasks:
            body = {"messages": t["messages"], "tools": tools, "tool_choice": "auto",
                    "temperature": 0.0, "max_tokens": 400, "logprobs": True, "top_logprobs": 5,
                    "chat_template_kwargs": {"enable_thinking": False}}
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    resp = json.load(r)
                msg = resp["choices"][0]["message"]
                tcs = msg.get("tool_calls") or []
                called = len(tcs) > 0
                tool = tcs[0]["function"]["name"] if called else None
                json_ok = False
                if called:
                    try:
                        json.loads(tcs[0]["function"]["arguments"])
                        json_ok = True
                    except Exception:
                        json_ok = False
                mg, cens = (class_margin(resp, trigger_id, tok) if trigger_id is not None
                            else (None, True))
                out.append({"called": called, "tool": tool, "json_ok": json_ok,
                            "len": resp.get("usage", {}).get("completion_tokens", 0),
                            "margin": mg, "margin_censored": cens})
            except Exception as e:
                out.append({"called": False, "tool": None, "json_ok": False, "error": str(e),
                            "len": 0, "margin": None, "margin_censored": True})
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


BPW = {"iq1_s": 1.5625, "iq1_m": 1.75, "iq2_xxs": 2.0625, "iq2_xs": 2.3125, "iq2_s": 2.5625,
       "q2_k": 2.625, "iq3_xxs": 3.0625, "iq3_s": 3.4375, "q3_k": 3.4375, "iq4_xs": 4.25,
       "q4_0": 4.5, "iq4_nl": 4.5, "q4_k": 4.5, "q4_1": 5.0, "q5_0": 5.5, "q5_k": 5.5,
       "q5_1": 6.0, "q6_k": 6.5625, "q8_0": 8.5, "f16": 16.0, "bf16": 16.0, "f32": 32.0}
ORDER = sorted(BPW, key=lambda k: BPW[k])


def bump_recipe(work: Path, scores_file: Path, n_top: int = 5, forced=None, global_scores_file=None, neutral=False) -> Path | None:
    """Raise tensors one format up. forced = surgical list from failed-case fdiag."""
    import math
    import yaml
    rec = yaml.safe_load((work / "recipe-quality.yaml").read_text())
    scores = {t["name"]: t for t in json.loads(scores_file.read_text())["tensors"]}
    global_scores = {t["name"]: {k.lower(): v for k, v in t["scores"].items()} for t in json.loads(global_scores_file.read_text())["tensors"]} if global_scores_file else {}
    c = rec["ceiling"]
    cands = []
    names = forced if forced else list(rec["tensors"])
    for name in names:
        cur = rec["tensors"].get(name)
        if cur is None:
            continue
        cur_l = cur.lower()
        if cur_l in ("f16", "f32", "bf16") or name not in scores:
            continue
        t = scores[name]
        sc = {k.lower(): v for k, v in t["scores"].items()}
        if cur_l not in sc:
            continue
        b_cur = -math.log(1 - min(sc[cur_l] / c, 0.999))
        for nxt in ORDER:
            if BPW[nxt] <= BPW[cur_l] or nxt not in sc:
                continue
            if t["ne0"] % (256 if BPW[nxt] * 16 % 16 == 0 and nxt not in ("q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "iq4_nl", "f16", "f32", "bf16") else 32) != 0:
                continue
            if forced is not None and global_scores:
                gs = global_scores.get(name, {})
                if gs.get(nxt, 0) >= gs.get(cur_l, 0):
                    continue
            b_nxt = -math.log(1 - min(sc[nxt] / c, 0.999))
            db = (BPW[nxt] - BPW[cur_l]) * t["numel"] / 8
            if db > 0 and (forced is not None or b_nxt < b_cur):
                cands.append(((b_cur - b_nxt) / db, name, nxt.upper()))
            break
    if not cands:
        return None
    cands.sort(reverse=True)
    bumped = dict(rec)
    bumped["tensors"] = dict(rec["tensors"])
    total = rec["total_weight_bytes"]
    for _, name, nxt in cands[:n_top]:
        old = bumped["tensors"][name].lower()
        t = scores[name]
        total += int((BPW[nxt.lower()] - BPW[old]) * t["numel"] / 8)
        bumped["tensors"][name] = nxt
    if neutral and total > rec["total_weight_bytes"] and global_scores:
        excess = total - rec["total_weight_bytes"]
        downs = []
        protected = set(forced or []) | {"token_embd.weight", "output.weight"}
        for name, cur in bumped["tensors"].items():
            if name in protected or cur.lower() in ("f32", "f16", "bf16") or name not in global_scores:
                continue
            cl = cur.lower(); gs = global_scores[name]
            if cl not in gs or cl not in ORDER:
                continue
            for prv in reversed(ORDER[:ORDER.index(cl)]):
                if prv not in gs:
                    continue
                saved = int((BPW[cl] - BPW[prv]) * scores[name]["numel"] / 8)
                if saved <= 0:
                    continue
                cost = gs[prv] - gs[cl]
                downs.append((cost / saved, name, prv.upper(), saved))
                break
        downs.sort()
        for _, name, prv, saved in downs:
            if excess <= 0:
                break
            bumped["tensors"][name] = prv
            total -= saved
            excess = max(0, excess - saved)
        if total > rec["total_weight_bytes"]:
            raise SystemExit("could not neutralize surgical bump within available downgrades")
    bumped["total_weight_bytes"] = total
    bumped["profile"] = rec["profile"] + f"+bump{n_top}" + ("-neutral" if neutral else "")
    out = work / ("recipe-bumped-neutral.yaml" if neutral else "recipe-bumped.yaml")
    out.write_text(yaml.safe_dump(bumped, sort_keys=False))
    tt = work / "tensor-types.txt"
    tt.write_text("".join(f"{k.replace('.', chr(92) + '.')}={v.lower()}\n" for k, v in sorted(bumped["tensors"].items())))
    return out


def main():
    work = Path(sys.argv[1])
    tasks_file = Path(sys.argv[2])
    tasks = [json.loads(l) for l in tasks_file.read_text().splitlines() if l.strip()]
    sys.path.insert(0, str(Path(__file__).parent))
    from make_tool_tasks import TOOLS
    tools = TOOLS
    base_model = work / "model-f16.gguf"
    quant_model = work / "bs-quality.gguf"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(BS / "models" / work.name))
    trigger_id = tok.convert_tokens_to_ids("<tool_call>")
    print(f"passport: {len(tasks)} tasks, base={base_model.name}, quant={quant_model.name}, trigger_id={trigger_id}", flush=True)
    base_out = run_side(base_model, tasks, tools, trigger_id, tok)
    history = []
    for it in range(3):
        quant_out = run_side(quant_model, tasks, tools, trigger_id, tok)
        pairs = [{"expect_call": t["expect_call"], "expect_tool": t["expect_tool"], "base": b, "quant": q}
                 for t, b, q in zip(tasks, base_out, quant_out)]
        (work / "pairs.json").write_text(json.dumps(pairs, indent=1))
        subprocess.run([str(CLI), "certify", "--pairs", str(work / "pairs.json"),
                        "--margin-pp", "2.0", "--out", str(work / "passport.json")], check=True)
        passport = json.loads((work / "passport.json").read_text())
        import yaml
        with open(work / "items.jsonl", "w") as f:
            for t, b, q in zip(tasks, base_out, quant_out):
                f.write(json.dumps({**t, "base": b, "quant": q}) + "\n")
        lens_b = [b["len"] for b in base_out if b.get("len")]
        lens_q = [q["len"] for q in quant_out if q.get("len")]
        cot = (sum(lens_q) / len(lens_q)) / (sum(lens_b) / len(lens_b)) if lens_b and lens_q else None
        margin = margin_fit(base_out, quant_out)
        for key, st in passport.items():
            ct = st["counts"]
            n = ct["n"]
            delta = (ct["leapfrogs"] - ct["drops"]) / n * 100.0
            churn = (ct["drops"] + ct["leapfrogs"]) / n * 100.0
            status = "CERTIFIED" if (st["tost"]["equivalent"] and st["tost"]["power_warning"] is None and n >= 749) else "SCREENING_ONLY"
            st["status"] = status
            st["counts"]["delta_pp"] = delta
            st["counts"]["churn_pct"] = churn
            print(f"[{status}] {key}: +/-{st['tost']['margin_pp']}pp | delta {delta:+.2}pp | "
                  f"churn {churn:.2f}% (drops {ct['drops']}/leap {ct['leapfrogs']}) | "
                  f"McNemar p={st['mcnemar_p']:.4f} | TOST {'EQ' if st['tost']['equivalent'] else 'not-proven'}", flush=True)
        passport["cot_length_ratio"] = cot
        passport["margin_law"] = margin
        passport["reasoning"] = "off"
        (work / "passport.json").write_text(json.dumps(passport, indent=1))
        print(f"CoT length ratio quant/base: {cot}, margin law: {margin}", flush=True)
        wtc = passport.get("whether_to_call", {})
        delta = wtc.get("counts", {}).get("delta_pp", 0.0)
        history.append({"iteration": it, "model": quant_model.name, "whether_to_call_delta_pp": delta,
                        "cot_ratio": cot})
        if delta >= -3.0 or it == 2:
            break
        failed = [t for t, b, q in zip(tasks, base_out, quant_out)
                  if (b["called"] == t["expect_call"]) and (q["called"] != t["expect_call"])]
        print(f"whether-to-call degraded {delta:+.2} p.p. -> surgical fdiag on {len(failed)} failed cases", flush=True)
        fp = work / "failed-prompts.jsonl"
        fp.write_text("".join(json.dumps(t) + "\n" for t in failed[:25]))
        subprocess.run([str(BS / ".venv/bin/python"), "-m", "bitsurgeon_worker.cli",
                        "--model", str(BS / "models" / work.name), "--failed-only", str(fp),
                        "--out", str(work / "fdiag-failed"), "--libggml",
                        str(BS / "llama.cpp/build/bin/libggml-base.so"), "--device", "cuda:0",
                        "--tokens", "4096"], cwd=str(BS / "worker"), check=True)
        fs = json.loads((work / "fdiag-failed/scores.json").read_text())["tensors"]
        cur_rec = yaml.safe_load((work / "recipe-quality.yaml").read_text())["tensors"]
        ranked = sorted(fs, key=lambda t: -t["scores"].get(cur_rec.get(t["name"], "q4_k").lower(), 0))
        forced = [t["name"] for t in ranked[:5]]
        print(f"surgical bump targets: {forced}", flush=True)
        rec = bump_recipe(work, work / "fdiag-failed/scores.json", forced=forced)
        if rec is None:
            print("no bump candidates; stopping", flush=True)
            break
        new_model = work / f"bs-bumped-{it+1}.gguf"
        r = subprocess.run([str(CLI), "export", str(work / "model-f16.gguf"),
                            "--recipe", str(rec), "--llama-quantize",
                            str(BS / "llama.cpp/build/bin/llama-quantize"),
                            "--out", str(new_model), "--imatrix", str(work / "imatrix.dat"),
                            "--threads", "16"], capture_output=True, text=True)
        if r.returncode != 0:
            print("bump export failed:", r.stdout[-500:], r.stderr[-500:], flush=True)
            break
        quant_model = new_model
    (work / "passport-history.json").write_text(json.dumps(history, indent=1))
    print("passport history:", json.dumps(history), flush=True)


if __name__ == "__main__":
    main()