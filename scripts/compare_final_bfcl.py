"""Compare final 8B BFCL candidates on identical immutable task IDs."""
import json
import math
import os
from pathlib import Path

W = Path.home() / "bitsurgeon/work/Qwen3-8B"


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def mcnemar(d, l):
    n = d + l
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(d, l) + 1)) / 2 ** n) if n else 1.0
    return {"candidate_only": d, "other_only": l, "p": p}


def ok(row, metric):
    q = row["quant"]
    if metric == "whether_to_call":
        return q["called"] == row["expect_call"]
    if metric == "which_tool":
        return q["tool"] == next(iter(row["possible"][0])) if row["expect_call"] and row["possible"] else False
    if metric == "json_valid":
        return q["json_ok"]
    return q.get("ast_valid") is True


base = {r["id"]: r for r in rows(W / "bfcl-off-items.jsonl")}
stock = {r["id"]: r for r in rows(W / "bfcl-stock-iq3_s-fairoff-items.jsonl")}
suffix = os.environ.get("BS_COMPARE_SUFFIX", "")
if suffix:
    equal = {r["id"]: r for r in rows(W / f"bfcl-8b-equal{suffix}/bfcl-equal{suffix}-off-items.jsonl")}
else:
    equal = {r["id"]: r for r in rows(W / "bfcl-8b-equal/bfcl-equal-off-items.jsonl")}
    equal.update({r["id"]: r for r in rows(W / "bfcl-8b-equal/bfcl-equal-simple-items.jsonl")})
assert set(base) == set(stock) == set(equal)
report = {"n": len(base), "metrics": {}}
for metric in ("whether_to_call", "which_tool", "json_valid", "ast_valid"):
    ids = [i for i in base if metric == "whether_to_call" or base[i]["expect_call"]]
    item = {"n": len(ids)}
    for name, model in (("bs2opt", base), ("equal", equal), ("stock", stock)):
        correct = sum(ok(model[i], metric) for i in ids)
        item[name] = {"correct": correct, "accuracy_pct": 100 * correct / len(ids)}
    item["equal_vs_bs2opt"] = mcnemar(sum(ok(equal[i], metric) and not ok(base[i], metric) for i in ids),
                                       sum(not ok(equal[i], metric) and ok(base[i], metric) for i in ids))
    item["equal_vs_stock"] = mcnemar(sum(ok(equal[i], metric) and not ok(stock[i], metric) for i in ids),
                                      sum(not ok(equal[i], metric) and ok(stock[i], metric) for i in ids))
    report["metrics"][metric] = item
(W / f"bfcl-final-id-comparison{suffix}.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
