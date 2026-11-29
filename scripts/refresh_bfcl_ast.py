"""Recompute official BFCL AST from immutable raw responses and rebuild passports."""
import json
import subprocess
import sys
from pathlib import Path

from _paths import BS
sys.path.insert(0, str(BS))
import bfcl_runner as br

work = BS / "work/Qwen3-8B"
files = ["bfcl-off-items.jsonl", "bfcl-on-items.jsonl", "bfcl-stock-iq3_s-fairoff-items.jsonl"]
stock_on = work / "bfcl-stock-iq3_s-fairon-items.jsonl"
if stock_on.exists():
    files.append(stock_on.name)
summary = {}
for name in files:
    path = work / name
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    errors = []
    for row in rows:
        for side in ("base", "quant"):
            rec = row[side]
            rec.setdefault("ast_valid_legacy", rec.get("ast_valid"))
            calls = rec.get("tool_calls") or []
            if not calls:
                rec["ast_valid"] = not row["expect_call"]
                continue
            if not rec.get("json_ok"):
                rec["ast_valid"] = False
                continue
            try:
                rec["ast_valid"] = br.ast_valid(row, calls)
            except Exception as exc:
                rec["ast_valid"] = False
                errors.append({"id": row["id"], "side": side, "error": str(exc)})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    stem = name.removesuffix("-items.jsonl")
    pairs = br.pairs_of(rows, [r["base"] for r in rows], [r["quant"] for r in rows])
    pair_path = work / f"{stem}-pairs.json"
    passport_path = work / f"{stem}-passport.json"
    pair_path.write_text(json.dumps(pairs))
    result = subprocess.run([str(BS / "bs-src/target/release/bitsurgeon"), "certify", "--pairs", str(pair_path),
                             "--margin-pp", "2.0", "--out", str(passport_path)], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    summary[name] = {"n": len(rows), "ast_errors": errors}
    if errors:
        raise RuntimeError(f"AST evaluation failed for {len(errors)} saved responses")
(work / "bfcl-ast-refresh.json").write_text(json.dumps(summary, indent=1))
print("AST refresh:", json.dumps(summary, indent=1))
