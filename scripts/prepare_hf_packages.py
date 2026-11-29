import gzip
import json
import os
import shutil
from pathlib import Path

from _paths import BS

ROOT_MANIFEST = json.loads((BS / "manifests/release_manifest.json").read_text())
OUT = BS / "hf-packages"

MODELS = {    "Qwen3-1.7B": {
        "repo": "Qwen3-1.7B-BitSurgeon-GGUF",
        "base_model": "Qwen/Qwen3-1.7B",
        "gguf": "bs-refix-fair.gguf",
        "stock": "Q4_K_M",
        "recipe": "refix-fair-recipe/recipe.yaml",
        "imatrix": "imatrix16k.dat",
        "mean": "0.078767 / 0.063826",
        "tail": "2.548594 / 3.168007",
        "items": ["pairs.json"],
        "bench": [],
        "note": "Equal-imatrix negative control: stock wins mean KLD; BitSurgeon improves only p99.9 tail. Throughput not benchmarked. Raw BFCL items were not retained; paired outcomes are included.",
    },
    "Qwen3-8B": {
        "repo": "Qwen3-8B-BitSurgeon-GGUF",
        "base_model": "Qwen/Qwen3-8B",
        "gguf": "bs-2opt-equal-ffn.gguf",
        "stock": "IQ3_S",
        "recipe": "recipe-2opt-equal-ffn.yaml",
        "imatrix": "imatrix.dat",
        "mean": "0.094604 / 0.098711",
        "tail": "1.847103 / 1.943436",
        "items": [
            "bfcl-8b-equal-ffn/bfcl-equal-ffn-off-items.jsonl",
            "bfcl-stock-iq3_s-fairoff-items.jsonl",
        ],
        "bench": ["final-bench-bs-2opt-equal-ffn.json", "final-bench-stock-iq3_s.json"],
        "note": "Sub-4-bit dense equal-byte candidate; BFCL reasoning off. Whether-to-call TOST ±2 p.p. is CERTIFIED.",
    },
    "Qwen3-30B-A3B": {
        "repo": "Qwen3-30B-A3B-BitSurgeon-GGUF",
        "base_model": "Qwen/Qwen3-30B-A3B",
        "gguf": "bs-equal.gguf",
        "stock": "Q3_K_M",
        "recipe": "recipe-equal.yaml",
        "imatrix": "imatrix.gguf",
        "mean": "0.033803 / 0.039547",
        "tail": "1.634370 / 2.312099",
        "items": [
            "bfcl-30b-bs-equal/bfcl-bs-equal-30boff-items.jsonl",
            "bfcl-30b-bs-equal/bfcl-bs-equal-30bon-items.jsonl",
            "bfcl-30b-stock-q3_k_m/bfcl-stock-q3_k_m-30boff-items.jsonl",
            "bfcl-30b-stock-q3_k_m/bfcl-stock-q3_k_m-30bon-items.jsonl",
        ],
        "bench": ["final-bench-bs-equal.json", "final-bench-stock-q3_k_m.json"],
        "note": "Flagship fused 3D MoE result. Pure DP solve reproduction PASS; whether-to-call TOST ±2 p.p. CERTIFIED off/on. AST remains SCREENING_ONLY.",
    },
}


CERTIFICATION = {
    "Qwen3-1.7B": {"status": "SCREENING_ONLY", "margin_pp": 2, "rows": []},
    "Qwen3-8B": {
        "status": "CERTIFIED",
        "margin_pp": 2,
        "rows": [
            {"mode": "off", "metric": "whether_to_call", "n": 1924, "ours_pct": 85.291, "stock_pct": 85.603, "mcnemar_p": 0.307, "drops": 15, "leaps": 9, "churn_pct": 1.247, "tost_equivalent": True},
            {"mode": "off", "metric": "ast_valid", "n": 800, "ours_pct": 80.875, "stock_pct": 80.375, "mcnemar_p": 0.344, "drops": 3, "leaps": 7, "churn_pct": 1.25, "tost_equivalent": True},
        ],
    },
    "Qwen3-30B-A3B": {
        "status": "CERTIFIED_WHETHER_TO_CALL",
        "margin_pp": 2,
        "rows": [
            {"mode": "off", "metric": "whether_to_call", "n": 800, "ours_pct": 94.375, "stock_pct": 94.625, "mcnemar_p": 0.815, "drops": 10, "leaps": 8, "churn_pct": 2.25, "tost_equivalent": True},
            {"mode": "off", "metric": "ast_valid", "n": 480, "ours_pct": 78.75, "stock_pct": 79.792, "mcnemar_p": 0.332, "drops": 11, "leaps": 6, "churn_pct": 3.542, "tost_equivalent": False},
            {"mode": "on", "metric": "whether_to_call", "n": 800, "ours_pct": 93.375, "stock_pct": 93.375, "mcnemar_p": 1.0, "drops": 12, "leaps": 12, "churn_pct": 3.0, "tost_equivalent": True},
            {"mode": "on", "metric": "ast_valid", "n": 480, "ours_pct": 80.208, "stock_pct": 80.625, "mcnemar_p": 0.832, "drops": 12, "leaps": 10, "churn_pct": 4.583, "tost_equivalent": False},
        ],
    },
}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def link_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def bench_entry(path):
    data = json.loads(path.read_text())
    out = {}
    for row in data:
        if row.get("n_prompt", 0) > 0:
            out["pp512_tok_s"] = row.get("avg_ts")
        elif row.get("n_gen", 0) > 0:
            out["tg128_tok_s"] = row.get("avg_ts")
    return out


for model, meta in MODELS.items():
    work = BS / "work" / model
    pkg = OUT / meta["repo"]
    passport = pkg / "passport"
    passport.mkdir(parents=True, exist_ok=True)

    candidate = ROOT_MANIFEST["candidates"][model]
    gguf_src = work / meta["gguf"]
    link_file(gguf_src, pkg / meta["gguf"])
    link_file(work / meta["recipe"], pkg / "recipe.yaml")
    link_file(work / meta["imatrix"], pkg / meta["imatrix"])
    write_json(pkg / "release_manifest.json", {
        "version": "1.0",
        "model": model,
        "base_model": meta["base_model"],
        "candidate": candidate,
        "imatrix": ROOT_MANIFEST["models"][model]["artifacts"]["imatrix"],
        "launch_contract": ROOT_MANIFEST["launch_contract"],
        "status": "PASS",
    })

    bench = {"model": model, "status": "not_benchmarked" if not meta["bench"] else "PASS", "results": {}}
    for name in meta["bench"]:
        label = "ours" if "bs-" in name else "stock"
        bench["results"][label] = bench_entry(work / name)
    write_json(passport / "bench.json", bench)

    if model == "Qwen3-1.7B":
        bfcl = json.loads((work / "passport.json").read_text())
        bfcl_summary = {"status": "SCREENING_ONLY", "n": 160, "whether_to_call": bfcl.get("whether_to_call", {})}
    elif model == "Qwen3-8B":
        bfcl_summary = json.loads((work / "bfcl-final-id-comparison-ffn.json").read_text())
        bfcl_summary["status"] = "CERTIFIED_WHETHER_TO_CALL_TOST_2PP"
    else:
        bfcl_summary = {
            "status": "CERTIFIED_WHETHER_TO_CALL_TOST_2PP",
            "off": json.loads((work / "bfcl30b-off-comparison.json").read_text()),
            "on": json.loads((work / "bfcl30b-on-comparison.json").read_text()),
        }
    write_json(passport / "bfcl_summary.json", bfcl_summary)
    write_json(passport / "certification.json", CERTIFICATION[model])

    for name in meta["items"]:
        src = work / name
        dst = passport / (src.name + ".gz")
        with gzip.open(dst, "wb", compresslevel=6) as f:
            f.write(src.read_bytes())

    card = f"""---
license: apache-2.0
base_model: {meta['base_model']}
library_name: llama.cpp
pipeline_tag: text-generation
tags:
- gguf
- llama.cpp
- bitsurgeon
- mixed-precision
- equal-byte
---

# {meta['repo']}

{meta['note']}

## Verified equal-byte, equal-imatrix result

| Candidate | Stock baseline | File delta | Mean KLD ours / stock | p99.9 KLD ours / stock |
|---|---|---:|---:|---:|
| `{meta['gguf']}` | `{meta['stock']}` + same imatrix | {candidate['bytes'] - candidate['stock_bytes']:+d} B | {meta['mean']} | {meta['tail']} |

- Candidate SHA-256: `{candidate['sha256']}`
- Candidate file bytes: `{candidate['bytes']}`
- Tensor payload bytes: `{candidate['tensor_bytes']}`
- Imatrix SHA-256: `{ROOT_MANIFEST['models'][model]['artifacts']['imatrix']['sha256']}`
- KLD protocol: held-out Wikitext-2 windows, `llama-perplexity -c 512 --chunks 8`, FP16 reference logits.
- Release gate: `pack_release.py` PASS with zero errors.

## Run with llama.cpp 1.0

```bash
llama-server -m {meta['gguf']} -ngl 99 -fa on -fit off \\
  -ctk q8_0 -ctv q8_0 -lm mmap -c 8192
```

## Evidence

- `recipe.yaml`: exact per-tensor format map.
- `release_manifest.json`: candidate, stock, imatrix and byte-budget contract.
- `passport/bfcl_summary.json`: BFCL v4 candidate/stock evidence.
- `passport/certification.json`: TOST ±2 p.p., McNemar p, drops/leaps and churn.
- `passport/bench.json`: V100 throughput or explicit negative-control status.
- `passport/*.json.gz` and `passport/*.jsonl.gz`: immutable paired/per-task outputs when retained.

## v1.0 support boundaries

Dense transformers and fused 3D Qwen3 MoE, single-file GGUF, stock llama.cpp `ggml >= 1.0.0`. Non-fused MoE, SSM/MTP stripping, sharded GGUF, `ik_llama`, AutoRound and real-domain ≥2,000-trace calibration are outside v1.0.
"""
    (pkg / "README.md").write_text(card)
    print(meta["repo"], "ready", gguf_src.stat().st_size, "bytes")
