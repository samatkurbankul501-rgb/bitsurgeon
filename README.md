# BitSurgeon

Open per-layer mixed-precision GGUF compiler for **dense and fused Qwen3 MoE** models under a real VRAM budget.

BitSurgeon v1.0 combines zero-copy GGUF preflight, streaming diagonal Fisher (`fdiag`), log-headroom allocation, stock `llama-quantize` export, and an agentic degradation passport. It emits standard single-file GGUF artifacts and reproducible `recipe.yaml` manifests. The release prioritizes verified byte, provenance, and statistical contracts over feature breadth.

## Nanbeige 4.3 experiment

[Control V2 and V3 results](experiments/nanbeige-4.3-3b/) compare two mixed-precision builds with the upstream Q4_K_M at nearly equal file sizes. [Download GGUF weights](https://huggingface.co/abooka8/Nanbeige4.3-3B-BitSurgeon-GGUF).

## Verified model collection

- [Qwen3-30B-A3B-BitSurgeon-GGUF](https://huggingface.co/abooka8/Qwen3-30B-A3B-BitSurgeon-GGUF) — flagship fused MoE result.
- [Qwen3-8B-BitSurgeon-GGUF](https://huggingface.co/abooka8/Qwen3-8B-BitSurgeon-GGUF) — sub-4-bit dense equal-byte candidate.
- [Qwen3-1.7B-BitSurgeon-GGUF](https://huggingface.co/abooka8/Qwen3-1.7B-BitSurgeon-GGUF) — equal-imatrix negative control / tail-only result.
- [BitSurgeon v1.0 — Verified Equal-Byte GGUF collection](https://huggingface.co/collections/abooka8/bitsurgeon-v10-verified-equal-byte-gguf-6b0bde6dfd628d08dc130210).

## Verified Equal-Byte, Equal-Imatrix Results (v1.0.0)

Every candidate is compared against a stock `llama-quantize` baseline built from the **same FP16 GGUF source** and the **same `imatrix` (SHA-256 matched)**, with the strict constraint `candidate_bytes <= stock_bytes`. All exports are verified tensor-by-tensor with zero silent `tensor_type_fallback` deviations.

| Model | Candidate vs stock (same `imatrix`) | File Δ | Mean KLD (ours / stock) | p99.9 KLD (ours / stock) | `pp512` / `tg128` (V100) | Solve repro |
|---|---|---:|---:|---:|---:|---|
| **Qwen3-1.7B** | `bs-refix-fair` vs `Q4_K_M` | −0.041 MiB | 0.078767 / **0.063826** (+23.4%) | **2.548594** / 3.168007 (−19.6%) | — | Postprocessed¹ |
| **Qwen3-8B** | `bs-2opt-equal-ffn` vs `IQ3_S` | −1.031 MiB | **0.094604** / 0.098711 (−4.2%) | **1.847103** / 1.943436 (−5.0%) | 1690.2 / 1688.6 · 66.0 / 65.8 | Postprocessed¹ |
| **Qwen3-30B-A3B** (MoE) | `bs-equal` vs `Q3_K_M` | −0.033 MiB | **0.033803** / 0.039547 (−14.5%) | **1.634370** / 2.312099 (−29.3%) | **1788.2** / 1712.8 · 82.11 / **87.79** | **PASS** (pure DP) |

¹ `PASS` means the final recipe is reproduced directly by one `bitsurgeon solve` call. `Postprocessed` means `bitsurgeon solve` followed by logged deterministic 2-opt/equal-byte refinement. For all three candidates, the final GGUF tensor map and tensor-byte total match the recipe. Binary GGUF identity was not re-measured for the postprocessed 1.7B/8B candidates.

**KLD protocol:** immutable held-out Wikitext-2 windows from the 60/20/20 split, `llama-perplexity -c 512 --chunks 8`, FP16 reference logits. The 1.7B held-out split contains 7 windows.

**Throughput protocol:** NVIDIA V100 32 GiB (`sm70`), llama.cpp `ggml 1.0`, `llama-bench -fa on -ctk q8_0 -ctv q8_0 -lm mmap -d 8192 -p 512 -n 128 -r 3`. The 1.7B model is a mean-KLD negative control and was not benchmarked. Volta I-quant decode costs differ from Ampere/Ada/Metal.

### BFCL v4: candidate vs stock

The table below is recomputed from immutable task-ID intersections with `bitsurgeon certify --margin-pp 2`. `drops` means stock correct / ours wrong; `leaps` means ours correct / stock wrong. `CERTIFIED` requires TOST equivalence at ±2 p.p. and at least 749 tasks; otherwise the result is `SCREENING_ONLY`.

| Model / mode | Metric (n) | Ours / stock | McNemar p | Drops / leaps | Churn | TOST ±2 p.p. / status |
|---|---|---:|---:|---:|---:|---|
| Qwen3-8B, reasoning off | whether-to-call (1924) | 85.291% / 85.603% | 0.307 | 15 / 9 | 1.25% | EQUIVALENT / CERTIFIED |
| Qwen3-8B, reasoning off | AST-valid (800) | 80.875% / 80.375% | 0.344 | 3 / 7 | 1.25% | EQUIVALENT / CERTIFIED |
| Qwen3-30B-A3B, reasoning off | whether-to-call (800) | 94.375% / 94.625% | 0.815 | 10 / 8 | 2.25% | EQUIVALENT / CERTIFIED |
| Qwen3-30B-A3B, reasoning off | AST-valid (480) | 78.750% / 79.792% | 0.332 | 11 / 6 | 3.54% | NOT PROVEN / SCREENING_ONLY |
| Qwen3-30B-A3B, reasoning on | whether-to-call (800) | 93.375% / 93.375% | 1.000 | 12 / 12 | 3.00% | EQUIVALENT / CERTIFIED |
| Qwen3-30B-A3B, reasoning on | AST-valid (480) | 80.208% / 80.625% | 0.832 | 12 / 10 | 4.58% | NOT PROVEN / SCREENING_ONLY |

The 1.7B passport has 160/160 identical whether-to-call outcomes, but it is screening-only and is not used as a release certification claim. Full corrected margin/CoT evidence is archived for 30B; the final 8B candidate is reasoning-off, and its pre-fix margin probe is not used as a release claim.

### Key takeaways

- **Where BitSurgeon helps most:** fused 3D MoE. On Qwen3-30B-A3B, pure DP with per-expert `imatrix` and `PL_Alpha_Hill` regularization improves mean KLD by 14.5% and p99.9 tail KLD by 29.3% at equal bytes, while preserving whether-to-call equivalence. The V100 tradeoff is +4.4% `pp512` and −6.5% `tg128`.
- **Small dense control:** once stock `Q4_K_M` receives the exact same `imatrix`, stock wins 1.7B mean KLD. BitSurgeon improves only the p99.9 tail. Equal-imatrix matching is mandatory; mismatched baselines overstate gains.
- **Sub-4-bit dense case:** the 8B FFN-only equal-byte candidate gives a modest −4.2% mean KLD and −5.0% tail improvement with throughput parity and whether-to-call equivalence.
- **Agentic interpretation:** non-significant McNemar `p` alone is not equivalence. The release claim is limited to metrics where TOST ±2 p.p. is actually proven; 30B AST remains screening-only.

## Pipeline

1. **Preflight (Rust):** GGUF v3 mmap, QK_K=256/32 divisibility, protected tensors, real VRAM budget (weights + GQA/SWA KV + compute buffer + driver).
2. **Corpus:** deterministic 60/20/20 calib/search/held-out with a multi-domain anchor.
3. **Sensitivity (Python/PyTorch):** layer streaming, FP32 default (`BS_F16=1` only for the failed FP16 gate), per-layer gradient scaling, sparse embedding Fisher with Laplace prior.
4. **Allocation (Rust):** log-headroom MCKP with per-format alpha calibration and hardware menus.
5. **Export:** stock `llama-quantize --tensor-type-file`, source SHA verification, complete tensor-map verification, and exact tensor-byte checks.
6. **Passport:** BFCL v4 official `ast_checker`, separate whether-to-call / which-tool / JSON-valid / AST metrics, McNemar/TOST, churn, Divergence@32, and failed-only surgical replay.

## Reproduce

Set `BITSURGEON_ROOT` to the lab/project root; it defaults to `~/bitsurgeon`.

```bash
cargo test --all-targets
cargo clippy --all-targets -- -D warnings
cargo fmt -- --check
cargo build --release

BIN=./target/release/bitsurgeon
MODEL=work/Qwen3-8B/model-f16.gguf
SCORES=work/Qwen3-8B/fdiag/scores.json

"$BIN" preflight "$MODEL" --vram-gib 5 --ctx 8192 --kv q8_0 --backend cuda
"$BIN" solve "$MODEL" --scores "$SCORES" --vram-gib 5 --ctx 8192 \
  --kv q8_0 --backend cuda --profile quality \
  --out work/Qwen3-8B/recipe-quality.yaml \
  --tensor-types work/Qwen3-8B/tt-quality.txt
"$BIN" export "$MODEL" --recipe work/Qwen3-8B/recipe-quality.yaml \
  --llama-quantize llama.cpp/build/bin/llama-quantize \
  --imatrix work/Qwen3-8B/imatrix.dat \
  --out work/Qwen3-8B/bs-quality.gguf

.venv/bin/python scripts/pack_release.py work release
.venv/bin/python scripts/pack_release.py --check-manifest manifests/release_manifest.json
```

Canonical llama.cpp 1.0 launch contract:

```bash
llama-server -m model.gguf -ngl 99 -fa on -fit off \
  -ctk q8_0 -ctv q8_0 -lm mmap -c 8192
```

`-fit off` disables argument auto-fitting; `-fitt` only sets the target margin and does not disable the fitter.

## What did not pass the gate / v1.0 boundaries

- **FP16 Phase B on V100 (`sm70`): FAILED.** Spearman rho 0.9808 < 0.998 and peak 16.59 GiB. FP32 remains the default.
- **Naive failed-only on bare user text: FAILED recovery.** On 610 held-out: 52 drops / 1 leap. Kept as a negative control.
- **Budget-neutral surgical v2: FAILED transfer.** The unbalanced v2 recovered 21/59 decisions but exceeded unbumped size by 5,439,488 B. Neutral variants recovered only 6/59 or degraded to 140 drops; no surgical neutral model is released.
- **8B attention-funded equal-byte variant: rejected.** It scored 84.875% whether-to-call versus 85.603% for stock (`p=0.0125`). The final FFN-only variant is the released candidate.
- **30B rescue: rejected.** All six search-KLD moves were worse than the 0.033414 starting point; the final recipe remains `recipe-equal.yaml`.
- **30B Laplace prior:** unseen mass 3.16%, below the 10–30% guideline; accepted with warning because `token_embd` is ~1% of parameters and floored at IQ3_S.
- **Historical BFCL margins:** pre-fix files are invalid and excluded. The corrected 30B run uses the closed `<tool_call>` trigger, direct logprob subtraction, isolated ports, and fail-fast early probes.

### Support scope

v1.0 supports **dense transformers and fused 3D Qwen3 MoE**, using **single-file GGUF** and stock llama.cpp `ggml >= 1.0.0`.

Not supported in v1.0: non-fused MoE, SSM/MTP stripping, sharded GGUF, `ik_llama` profiles, AutoRound, and ≥2,000-trace real domain SQL/JSON calibration. The synthetic 240-trace corpus is not a release claim.

## Safety

All 30B safetensor deletion routes go through `cleanup_30b.sh` with `set -euo pipefail`. Validation checks all 48 layers, 338 scored tensors, finite scores, expert imatrix, and the F16 GGUF header before cleanup.

## License

Apache-2.0. See [LICENSE](LICENSE).
