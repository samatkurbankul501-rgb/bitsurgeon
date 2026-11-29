"""Offline BFCL v4 audit from saved items/passports — no model requests.
Usage: python post_bfcl.py <work_dir> [off|on]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

work = Path(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else "off"
items_f = work / f"bfcl-{mode}-items.jsonl"
if not items_f.exists():
    print(f"PENDING: {items_f} not written yet")
    sys.exit(0)
rows = [json.loads(l) for l in items_f.read_text().splitlines() if l.strip()]
summary = {"mode": mode, "n": len(rows), "categories": {}}
has_fr = any("finish_reason" in r["quant"] for r in rows)
if has_fr:
    fr = [r["quant"].get("finish_reason") for r in rows]
    summary["finish_reason"] = {"length": sum(x == "length" for x in fr), "length_frac": sum(x == "length" for x in fr)/max(1,len(fr)),
                               "truncated_think": sum(bool(r["quant"].get("truncated_think")) for r in rows),
                               "mean_think_chars": float(np.mean([r["quant"].get("think_chars",0) for r in rows]))}
    print("finish/CoT:", summary["finish_reason"])
else:
    summary["finish_reason"] = {"status": "not recorded in this run"}
    print("finish/CoT: not recorded in this run")
print(f"=== BFCL {mode}: N={len(rows)} ===")
print("pred_call base/quant:", sum(bool(r["base"].get("called")) for r in rows),
      sum(bool(r["quant"].get("called")) for r in rows))
acc = defaultdict(lambda: [0, 0, 0, 0, 0])
for r in rows:
    a = acc[r["cat"]]
    a[0] += 1
    a[1] += r["base"].get("called") == r["expect_call"]
    a[2] += r["quant"].get("called") == r["expect_call"]
    a[3] += bool(r["base"].get("ast_valid"))
    a[4] += bool(r["quant"].get("ast_valid"))
for cat, a in sorted(acc.items()):
    summary["categories"][cat] = {"n": a[0], "base_wtc": a[1] / a[0], "quant_wtc": a[2] / a[0],
                                  "base_ast": a[3] / a[0], "quant_ast": a[4] / a[0]}
    print(f"{cat:18s} n={a[0]:4d} wtc base/quant={a[1]/a[0]:.3f}/{a[2]/a[0]:.3f} "
          f"AST base/quant={a[3]/a[0]:.3f}/{a[4]/a[0]:.3f}")
paired = [(r["base"].get("margin"), r["quant"].get("margin")) for r in rows
          if r["base"].get("margin") is not None and r["quant"].get("margin") is not None
          and not r["base"].get("margin_censored") and not r["quant"].get("margin_censored")]
mb = [x[0] for x in paired]
mq = [x[1] for x in paired]
cens = 1.0 - len(mb) / max(1, len(rows))
summary["margin"] = {"uncensored": len(mb), "censored_frac": cens,
                     "base_margin_std": float(np.std(mb)) if mb else None}
print(f"margin: uncensored={len(mb)} censored_frac={cens:.3f} "
      f"base_margin_std={summary['margin']['base_margin_std']}")
if len(mb) >= 8:
    n = min(len(mb), len(mq))
    c, b = np.polyfit(np.array(mb[:n]), np.array(mq[:n]), 1)
    summary["margin"].update({"c": float(c), "b": float(b), "identifiable": bool(np.std(mb) >= 0.05)})
    print(f"margin law: c={c:.4f} b={b:.4f} identifiable={summary['margin']['identifiable']}")
passport_f = work / f"bfcl-{mode}-passport.json"
if passport_f.exists():
    p = json.loads(passport_f.read_text())
    summary["passport"] = p
    for k, v in p.items():
        c = v["counts"]
        print(f"{k}: n={c['n']} drops={c['drops']} leapfrogs={c['leapfrogs']} "
              f"base_acc={(c['both_correct']+c['drops'])/c['n']:.3f} "
              f"quant_acc={(c['both_correct']+c['leapfrogs'])/c['n']:.3f}")
for f in sorted(work.glob(f"bfcl-recover-*-passport.json")) + sorted(work.glob("bfcl-recover-*.json")):
    try:
        p = json.loads(f.read_text())
    except Exception:
        continue
    if "whether_to_call" not in p:
        continue
    print(f"--- {f.name} ---")
    for k in ("whether_to_call", "which_tool", "json_valid"):
        c = p.get(k, {}).get("counts", {})
        if c:
            print(f"{k}: drops={c['drops']} leapfrogs={c['leapfrogs']} "
                  f"base_acc={(c['both_correct']+c['drops'])/c['n']:.3f} "
                  f"quant_acc={(c['both_correct']+c['leapfrogs'])/c['n']:.3f}")
(work / f"bfcl-{mode}-postmortem.json").write_text(json.dumps(summary, indent=1))
print("saved", work / f"bfcl-{mode}-postmortem.json")