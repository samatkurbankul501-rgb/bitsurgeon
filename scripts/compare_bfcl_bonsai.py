import json
from datetime import datetime, timezone
from pathlib import Path

from _paths import BS

W = BS / "work"
OFF_DIR = W / "bfcl-bonsai-27b-mtp-off"
ON_DIR = W / "bfcl-bonsai-27b-mtp-on"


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


def metrics(records):
    out = {}
    for metric in ("whether_to_call", "which_tool", "json_valid", "ast_valid"):
        selected = [r for r in records if metric == "whether_to_call" or r["expect_call"]]
        correct = sum(ok(r, metric) for r in selected)
        out[metric] = {"n": len(selected), "correct": correct, "accuracy_pct": 100 * correct / len(selected)}
    return out


bonsai_off_rows = rows(OFF_DIR / "bfcl-bonsai-27b-mtp-off-items.jsonl")
bonsai_on_rows = rows(ON_DIR / "bfcl-bonsai-27b-mtp-on-items.jsonl")
ids = [r["id"] for r in bonsai_off_rows]
assert ids == [r["id"] for r in bonsai_on_rows]

off = [{"id": r["id"], "expect_call": r["expect_call"], "possible": r["possible"], "quant": r["output"]} for r in bonsai_off_rows]
on = [{"id": r["id"], "expect_call": r["expect_call"], "possible": r["possible"], "quant": r["output"]} for r in bonsai_on_rows]

eight_rows = rows(W / "Qwen3-8B/bfcl-8b-equal-ffn/bfcl-equal-ffn-off-items.jsonl")
eight = {r["id"]: r for r in eight_rows}
thirty_rows = rows(W / "Qwen3-30B-A3B/bfcl-30b-bs-equal/bfcl-bs-equal-30boff-items.jsonl")
thirty = {r["id"]: r for r in thirty_rows}
assert set(ids) <= set(eight) and set(ids) <= set(thirty)
eight = [eight[i] for i in ids]
thirty = [thirty[i] for i in ids]

passport = json.loads((ON_DIR / "mtp-on-vs-off-passport.json").read_text())
exact = json.loads((ON_DIR / "mtp-exact-summary.json").read_text())
on_timing = json.loads((ON_DIR / "mtp-timing-summary.json").read_text())["on"]
off_started = datetime(2026, 11, 29, 10, 28, 57, tzinfo=timezone.utc).timestamp()
off_finished = (OFF_DIR / "bfcl-bonsai-27b-mtp-off-items.jsonl").stat().st_mtime
off_wall = off_finished - off_started
on_wall = on_timing["wall_seconds"]

summary = {
    "n": len(ids),
    "kv": {"bonsai": "F16", "qwen3_8b_bitsurgeon": "Q8_0", "qwen3_30b_bitsurgeon": "Q8_0"},
    "mtp_off_vs_on": {"passport": passport, "exact": exact,
                      "off_wall_seconds": off_wall, "on_wall_seconds": on_wall,
                      "wall_speedup": off_wall / on_wall},
    "models": {
        "Bonsai 2.5 27B MTP OFF": metrics(off),
        "Bonsai 2.5 27B MTP ON": metrics(on),
        "Qwen3-8B BitSurgeon": metrics(eight),
        "Qwen3-30B-A3B BitSurgeon": metrics(thirty),
    },
}
(ON_DIR / "cross-model-summary.json").write_text(json.dumps(summary, indent=1))

print("| Model | KV | whether-to-call | which-tool | JSON-valid | AST-valid |")
print("|---|---|---:|---:|---:|---:|")
for name, values in summary["models"].items():
    kv = "F16" if name.startswith("Bonsai") else "Q8_0"
    print(f"| {name} | {kv} | {values['whether_to_call']['accuracy_pct']:.3f}% | {values['which_tool']['accuracy_pct']:.3f}% | {values['json_valid']['accuracy_pct']:.3f}% | {values['ast_valid']['accuracy_pct']:.3f}% |")
print(f"wall speedup OFF/ON: {off_wall / on_wall:.3f}x ({off_wall:.1f}s / {on_wall:.1f}s)")
print(json.dumps(summary["mtp_off_vs_on"], indent=1))
