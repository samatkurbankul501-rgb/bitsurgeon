"""Compare 30B BFCL outputs on identical stratified task IDs."""
import json
import math
import os
import sys
from pathlib import Path

from _paths import BS
sys.path.insert(0, str(BS))
import bfcl_runner as br

W = BS / "work/Qwen3-30B-A3B"
mode = sys.argv[1] if len(sys.argv) > 1 else "off"


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def ok(row, metric):
    q = row["quant"]
    if metric == "whether_to_call":
        return q["called"] == row["expect_call"]
    if metric == "which_tool":
        return q["tool"] == next(iter(row["possible"][0])) if row["expect_call"] and row["possible"] else False
    if metric == "json_valid":
        return q["json_ok"]
    return q.get("ast_valid") is True


def mc(d, l):
    n = d + l
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(d, l) + 1)) / 2 ** n) if n else 1.0
    return {"candidate_only": d, "other_only": l, "p": p}


a = {r["id"]: r for r in rows(W / f"bfcl-30b-bs-equal/bfcl-bs-equal-30b{mode}-items.jsonl")}
b = {r["id"]: r for r in rows(W / f"bfcl-30b-stock-q3_k_m/bfcl-stock-q3_k_m-30b{mode}-items.jsonl")}
assert set(a) == set(b)
report = {"mode": mode, "n": len(a), "metrics": {}}
for metric in ("whether_to_call", "which_tool", "json_valid", "ast_valid"):
    ids = [i for i in a if metric == "whether_to_call" or a[i]["expect_call"]]
    ca = sum(ok(a[i], metric) for i in ids)
    cb = sum(ok(b[i], metric) for i in ids)
    d = sum(ok(a[i], metric) and not ok(b[i], metric) for i in ids)
    l = sum(not ok(a[i], metric) and ok(b[i], metric) for i in ids)
    report["metrics"][metric] = {"n": len(ids), "bs_equal": {"correct": ca, "accuracy_pct": 100 * ca / len(ids)},
                                 "stock": {"correct": cb, "accuracy_pct": 100 * cb / len(ids)}, **mc(d, l)}
report["margin_law"] = {
    "bs_equal": br.margin_summary([r["base"] for r in a.values()], [r["quant"] for r in a.values()]),
    "stock": br.margin_summary([r["base"] for r in b.values()], [r["quant"] for r in b.values()]),
}
if mode == "on":
    report["cot"] = {}
    for name, model in (("bs_equal", a), ("stock", b)):
        base_lens = [r["base"].get("len", 0) for r in model.values() if r["base"].get("len")]
        quant_lens = [r["quant"].get("len", 0) for r in model.values() if r["quant"].get("len")]
        report["cot"][name] = {
            "base_mean_len": sum(base_lens) / len(base_lens),
            "quant_mean_len": sum(quant_lens) / len(quant_lens),
            "ratio": (sum(quant_lens) / len(quant_lens)) / (sum(base_lens) / len(base_lens)),
            "truncated_think": sum(bool(r["quant"].get("truncated_think")) for r in model.values()),
        }
(W / f"bfcl30b-{mode}-comparison.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
