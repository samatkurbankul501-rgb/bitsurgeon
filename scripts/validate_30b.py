"""Hard validation before deleting 30B safetensors: 48 layers, exps, finite scores, GGUF headers."""
import json
import math
import sys
from pathlib import Path

from _paths import BS
sys.path.insert(0, str(BS / "llama.cpp/gguf-py"))
from gguf import GGUFReader  # noqa: E402

W = BS / "work/Qwen3-30B-A3B"
sf = json.loads((W / "fdiag/scores.json").read_text())
tensors = sf["tensors"]
names = {t["name"] for t in tensors}
assert len(tensors) == 338, f"unexpected MoE scored tensor count: {len(tensors)} (expected 338)"
for t in tensors:
    for fmt, val in t["scores"].items():
        assert math.isfinite(val) and val >= 0, f"non-finite/negative {t['name']} {fmt}={val}"
for layer in range(48):
    for role in ("attn_q", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
        assert f"blk.{layer}.{role}.weight" in names, f"missing blk.{layer}.{role}.weight"
assert "token_embd.weight" in names, "missing honest token_embd scores"
meta = json.loads((W / "fdiag/run_meta.json").read_text())
prior = meta.get("emb_prior_stats")
prior_ok = bool(prior and 0.10 <= prior["unseen_mass_frac"] <= 0.30)
if not prior_ok:
    print(f"WARNING: Laplace mass outside 10-30%: {prior}", flush=True)
im = GGUFReader(str(W / "imatrix.gguf"))
assert any(t.name.endswith("ffn_gate_exps.weight.in_sum2") for t in im.tensors), "no expert imatrix"
f16 = GGUFReader(str(W / "model-f16.gguf"))
assert len(f16.tensors) == 579 and (W / "model-f16.gguf").stat().st_size > 50 * 2**30
ratios_active = [t.get("prior_ratio_active") for t in tensors if t.get("prior_ratio_active") is not None]
ratios_rare = [t.get("prior_ratio_rare") for t in tensors if t.get("prior_ratio_rare") is not None]
import numpy as np
report = {"scored_tensors": len(tensors), "layers": 48, "expert_tensors": sum(n.endswith("_exps.weight") for n in names),
          "emb_prior_stats": prior, "f16_tensors": len(f16.tensors), "f16_bytes": (W / "model-f16.gguf").stat().st_size,
          "imatrix_tensors": len(im.tensors),
          "prior_ratio_active_median": float(np.median(ratios_active)) if ratios_active else "not recorded",
          "prior_ratio_rare_median": float(np.median(ratios_rare)) if ratios_rare else "not recorded",
          "status": "VALID" if prior_ok else "VALID_WITH_PRIOR_WARNING"}
(W / "validation.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))