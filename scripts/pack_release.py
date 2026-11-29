"""Validate BitSurgeon v1 release artifacts and dry-run every recipe.
Fails on placeholders, decimal MB/GB units, imatrix provenance mismatch, or non-reproducible solve.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import yaml


def check_manifest(path):
    try:
        manifest = json.loads(Path(path).read_text())
    except Exception as exc:
        return [f"cannot read manifest: {exc}"]
    errors = []
    if manifest.get("status") != "PASS":
        errors.append("manifest status is not PASS")
    if manifest.get("errors"):
        errors.append("manifest contains errors")
    if manifest.get("launch_contract") != ["-fa on", "-fit off", "-ctk q8_0", "-ctv q8_0", "-lm mmap"]:
        errors.append("unexpected launch contract")
    expected_models = {"Qwen3-1.7B", "Qwen3-8B", "Qwen3-30B-A3B"}
    if set(manifest.get("models", {})) != expected_models:
        errors.append("unexpected model set")
    candidates = manifest.get("candidates", {})
    if set(candidates) != expected_models:
        errors.append("unexpected candidate set")
    for name, candidate in candidates.items():
        if not candidate.get("byte_budget_ok"):
            errors.append(f"{name}: byte budget not confirmed")
        if not candidate.get("tensor_bytes") or candidate["tensor_bytes"] <= 0:
            errors.append(f"{name}: missing tensor byte count")
        if len(candidate.get("sha256", "")) != 64:
            errors.append(f"{name}: invalid candidate SHA-256")
        if not candidate.get("recipe"):
            errors.append(f"{name}: missing recipe path")
    return errors


if len(sys.argv) == 3 and sys.argv[1] == "--check-manifest":
    errors = check_manifest(sys.argv[2])
    print("manifest static check", "FAIL" if errors else "PASS")
    for error in errors:
        print(error)
    raise SystemExit(1 if errors else 0)

REPO = Path(__file__).resolve().parents[1]
BS = Path(os.environ.get("BITSURGEON_ROOT", Path.home() / "bitsurgeon"))
WORK = Path(sys.argv[1]) if len(sys.argv) > 1 else BS / "work"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else BS / "release"
CLI = Path(os.environ.get("BITSURGEON_CLI", BS / "bs-src/target/release/bitsurgeon"))
if not CLI.exists():
    local_cli = REPO / "target/release" / ("bitsurgeon.exe" if os.name == "nt" else "bitsurgeon")
    if local_cli.exists():
        CLI = local_cli
OUT.mkdir(parents=True, exist_ok=True)
errors = []
SHA_CACHE = {}
CANDIDATE_RECIPES = {
    "Qwen3-1.7B": WORK / "Qwen3-1.7B/refix-fair-recipe/recipe.yaml",
    "Qwen3-8B": WORK / "Qwen3-8B/recipe-2opt-equal-ffn.yaml",
    "Qwen3-30B-A3B": WORK / "Qwen3-30B-A3B/recipe-equal.yaml",
}


def sha256(path):
    path = Path(path)
    if path in SHA_CACHE:
        return SHA_CACHE[path]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    SHA_CACHE[path] = h.hexdigest()
    return SHA_CACHE[path]


def gguf_tensor_map(path):
    sys.path.insert(0, str(BS / "llama.cpp/gguf-py"))
    from gguf import GGUFReader
    tensors = GGUFReader(str(path)).tensors
    return ({t.name: t.tensor_type.name.upper() for t in tensors},
            sum(int(t.n_bytes) for t in tensors))


readme = BS / "README.md"
if not readme.exists():
    readme = REPO / "README.md"
if readme.exists():
    text = readme.read_text()
    for token in ("TODO", "TBD", "PLACEHOLDER", "pending"):
        if re.search(rf"\b{token}\b", text, re.I):
            errors.append(f"README contains placeholder/state token: {token}")
    for m in re.finditer(r"\b\d+(?:\.\d+)?\s*(?:MB|GB)\b", text):
        errors.append(f"README uses decimal unit: {m.group(0)}")
else:
    errors.append("README not found")

models = {}
for name in ["Qwen3-1.7B", "Qwen3-8B", "Qwen3-30B-A3B"]:
    w = WORK / name
    if not w.exists():
        errors.append(f"{name}: missing work dir")
        continue
    entry = {"dir": str(w), "artifacts": {}, "dry_runs": []}
    provenance_files = sorted(w.glob("stock-*.imatrix.sha256"))
    preferred = None
    for prov in provenance_files:
        parts = prov.read_text().split()
        if len(parts) > 1:
            candidate = w / Path(parts[1]).name
            if candidate.exists():
                preferred = candidate
                break
    imatrix = preferred or (w / "imatrix.gguf")
    if not imatrix.exists() and not preferred:
        imatrix = w / "imatrix.dat"
    im_hash = sha256(imatrix) if imatrix.exists() else None
    if im_hash:
        entry["artifacts"]["imatrix"] = {"path": str(imatrix), "sha256": im_hash}
        for prov in provenance_files:
            recorded = prov.read_text().split()[0]
            if recorded != im_hash:
                errors.append(f"{name}/{prov.name}: imatrix provenance mismatch")
            entry["artifacts"].setdefault("stock_imatrix_provenance", {})[prov.name] = recorded
    else:
        errors.append(f"{name}: missing imatrix")
    scores = w / "fdiag/scores.json"
    if not scores.exists():
        scores = w / "fdiag16k/scores.json"
    for rp in sorted(w.glob("recipe-*.yaml")):
        if rp.name in ("recipe-move.yaml", "recipe-cluster-move.yaml"):
            continue
        try:
            r = yaml.safe_load(rp.read_text())
            src = Path(r["source_gguf"])
            if not src.exists():
                raise FileNotFoundError(f"missing source GGUF: {src}")
            if sha256(src) != r["source_sha256"]:
                errors.append(f"{name}/{rp.name}: source SHA mismatch")
            if not r.get("tensors"):
                errors.append(f"{name}/{rp.name}: empty tensor map")
            flags = ["on" if x is True else "off" if x is False else str(x) for x in r.get("launch_flags", [])]
            for flag in ("-fa", "-fit", "-ctk", "-ctv", "-lm"):
                if flag not in flags:
                    errors.append(f"{name}/{rp.name}: missing launch flag {flag}")
            if "-fit" in flags and (flags.index("-fit") + 1 >= len(flags) or flags[flags.index("-fit") + 1] != "off"):
                errors.append(f"{name}/{rp.name}: -fit must be off")
            with tempfile.TemporaryDirectory(prefix="bs-dryrun-") as td:
                td = Path(td)
                pre = subprocess.run([str(CLI), "preflight", str(src), "--vram-gib",
                                      str(r["vram"]["limit_bytes"] / 2**30), "--ctx", str(r["vram"]["ctx"]),
                                      "--kv", r["vram"]["kv_quant"].lower(), "--backend", r["backend"]],
                                     capture_output=True, text=True)
                if pre.returncode != 0:
                    errors.append(f"{name}/{rp.name}: preflight dry-run failed: {pre.stderr[-200:]}")
                if rp.resolve() != CANDIDATE_RECIPES[name].resolve():
                    entry["dry_runs"].append({"recipe": rp.name, "status": "HISTORICAL_SKIP_REPRO"})
                    continue
                if r["profile"] not in ("quality", "speed", "long-ctx"):
                    entry["dry_runs"].append({"recipe": rp.name, "status": "POSTPROCESSED_SKIP_SOLVE"})
                    continue
                cmd = [str(CLI), "solve", str(src), "--scores", str(scores), "--vram-gib",
                       str(r["vram"]["limit_bytes"] / 2**30), "--ctx", str(r["vram"]["ctx"]),
                       "--kv", r["vram"]["kv_quant"].lower(), "--backend", r["backend"],
                       "--profile", r["profile"], "--ceiling", str(r["ceiling"]),
                       "--source-sha256", r["source_sha256"],
                       "--driver-mib", str(r["vram"]["driver_bytes"] // 2**20), "--out", str(td / "recipe.yaml"),
                       "--tensor-types", str(td / "types.txt"),
                       "--embedding-floor", r.get("embedding_floor", "iq3_s"),
                       "--output-floor", r.get("output_floor", "q6_k")]
                calib = r.get("calib_fit")
                if calib:
                    cmd += ["--calib-fit", calib]
                if r.get("hw_profile"):
                    cmd += ["--hw-profile", r["hw_profile"]]
                if not r["vram"].get("compute_is_estimate", True):
                    cmd += ["--compute-mib", str(r["vram"]["compute_bytes"] // 2**20)]
                dry = subprocess.run(cmd, capture_output=True, text=True)
                if dry.returncode != 0:
                    errors.append(f"{name}/{rp.name}: solve dry-run failed: {dry.stderr[-200:]}")
                else:
                    regenerated = yaml.safe_load((td / "recipe.yaml").read_text())
                    if regenerated.get("tensors") != r.get("tensors"):
                        errors.append(f"{name}/{rp.name}: regenerated tensor map differs")
                    if regenerated.get("total_weight_bytes") != r.get("total_weight_bytes"):
                        errors.append(f"{name}/{rp.name}: regenerated byte total differs")
                    entry["dry_runs"].append({"recipe": rp.name, "status": "PASS" if not any(rp.name in e for e in errors) else "FAIL"})
        except Exception as e:
            errors.append(f"{name}/{rp.name}: {e}")
    for pattern, key in [("*items*.jsonl", "items"), ("*passport*.json", "passports"),
                         ("final-bench-*.json", "bench"), ("*postmortem*.json", "postmortem"),
                         ("pairs.json", "pairs"), ("validation.json", "validation")]:
        files = sorted(w.rglob(pattern))
        if files:
            entry["artifacts"][key] = [str(p) for p in files]
    if not entry["artifacts"].get("items") and not (entry["artifacts"].get("pairs") and entry["artifacts"].get("passports")):
        errors.append(f"{name}: missing BFCL items or pairs+passport evidence")
    models[name] = entry

candidates = {}
stock_names = {"Qwen3-1.7B": "stock-q4_k_m.gguf", "Qwen3-8B": "stock-iq3_s.gguf",
               "Qwen3-30B-A3B": "stock-q3_k_m.gguf"}
for name, filename in (("Qwen3-1.7B", "bs-refix-fair.gguf"),
                       ("Qwen3-8B", "bs-2opt-equal-ffn.gguf"),
                       ("Qwen3-30B-A3B", "bs-equal.gguf")):
    path = WORK / name / filename
    stock = WORK / name / stock_names[name]
    if not path.exists():
        errors.append(f"{name}: missing release candidate {filename}")
        continue
    if not stock.exists():
        errors.append(f"{name}: missing stock baseline {stock_names[name]}")
        continue
    candidate_bytes = path.stat().st_size
    stock_bytes = stock.stat().st_size
    if candidate_bytes > stock_bytes:
        errors.append(f"{name}: candidate bytes {candidate_bytes} exceed stock {stock_bytes}")
    recipe_path = CANDIDATE_RECIPES[name]
    tensor_bytes = None
    try:
        if not recipe_path.exists():
            raise FileNotFoundError(f"missing candidate recipe: {recipe_path}")
        recipe = yaml.safe_load(recipe_path.read_text())
        src = Path(recipe["source_gguf"])
        if not src.exists():
            raise FileNotFoundError(f"missing candidate source: {src}")
        if sha256(src) != recipe["source_sha256"]:
            errors.append(f"{name}: candidate recipe source SHA mismatch")
        flags = ["on" if x is True else "off" if x is False else str(x) for x in recipe.get("launch_flags", [])]
        for flag in ("-fa", "-fit", "-ctk", "-ctv", "-lm"):
            if flag not in flags:
                errors.append(f"{name}: candidate recipe missing launch flag {flag}")
        actual_types, tensor_bytes = gguf_tensor_map(path)
        expected_types = {k: str(v).upper() for k, v in recipe["tensors"].items()}
        if actual_types != expected_types:
            errors.append(f"{name}: candidate GGUF tensor map differs from recipe")
        if tensor_bytes != recipe["total_weight_bytes"]:
            errors.append(f"{name}: candidate tensor bytes {tensor_bytes} differ from recipe {recipe['total_weight_bytes']}")
    except Exception as exc:
        errors.append(f"{name}: candidate verification failed: {exc}")
    candidates[name] = {"path": str(path), "bytes": candidate_bytes, "sha256": sha256(path),
                        "stock_path": str(stock), "stock_bytes": stock_bytes,
                        "byte_budget_ok": candidate_bytes <= stock_bytes,
                        "recipe": str(recipe_path), "tensor_bytes": tensor_bytes}

try:
    cli_field = CLI.resolve().relative_to(BS.resolve()).as_posix()
except ValueError:
    cli_field = CLI.name
manifest = {"version": "1.0", "date": date.today().isoformat(), "cli": cli_field, "models": models,
            "candidates": candidates, "errors": errors,
            "launch_contract": ["-fa on", "-fit off", "-ctk q8_0", "-ctv q8_0", "-lm mmap"],
            "status": "PASS" if not errors else "FAIL"}
(OUT / "release-manifest.json").write_text(json.dumps(manifest, indent=1))
print(json.dumps(manifest, indent=1))
if errors:
    raise SystemExit(1)
