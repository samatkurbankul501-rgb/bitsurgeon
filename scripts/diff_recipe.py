"""Structural diff of two GGUF recipes: where the bits actually went.

Usage: python diff_recipe.py <a.gguf> <b.gguf>
Prints embedding MB, mean bpw by role and depth, sub-4-bit share.
"""
import sys
from pathlib import Path

from _paths import BS
sys.path.insert(0, str(BS / "llama.cpp" / "gguf-py"))
from gguf import GGUFReader  # noqa: E402

BPW = {"F32": 32.0, "F16": 16.0, "BF16": 16.0, "Q8_0": 8.5, "Q6_K": 6.5625, "Q5_K": 5.5,
       "Q5_0": 5.5, "Q4_K": 4.5, "Q4_0": 4.5, "IQ4_XS": 4.25, "IQ4_NL": 4.5, "Q3_K": 3.4375,
       "IQ3_S": 3.4375, "IQ3_XXS": 3.0625, "Q2_K": 2.625, "IQ2_S": 2.5625, "IQ2_XS": 2.3125,
       "IQ2_XXS": 2.0625, "IQ1_M": 1.75, "IQ1_S": 1.5625}
SUB4 = {"Q2_K", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ3_XXS", "Q3_K", "IQ1_S", "IQ1_M"}
ROLES = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]


def role_of(name):
    for r in ROLES:
        if f".{r}." in name or name.endswith(f".{r}.weight"):
            return r
    return None


def depth_of(name, n_layers):
    if not name.startswith("blk."):
        return None
    i = int(name.split(".")[1])
    if i < 4:
        return "first4"
    if i >= n_layers - 4:
        return "last4"
    return "middle"


def stats(path):
    r = GGUFReader(str(path))
    n_layers = 0
    for t in r.tensors:
        if t.name.startswith("blk."):
            n_layers = max(n_layers, int(t.name.split(".")[1]) + 1)
    emb_mb, rows = 0.0, []
    for t in r.tensors:
        numel = 1
        for d in t.shape:
            numel *= int(d)
        tn = t.tensor_type.name
        bpw = BPW.get(tn, 0.0)
        mb = numel * bpw / 8 / 2**20
        if t.name in ("token_embd.weight", "output.weight"):
            emb_mb += mb
            continue
        role, depth = role_of(t.name), depth_of(t.name, n_layers)
        if role and depth and numel > 1:
            rows.append((role, depth, bpw, tn, numel))
    return emb_mb, rows, n_layers


def report(path):
    emb_mb, rows, n_layers = stats(path)
    print(f"\n=== {Path(path).name} ({n_layers} layers) ===")
    print(f"embeddings+output: {emb_mb:.1f} MiB")
    print(f"{'group':<12}{'first4':>9}{'middle':>9}{'last4':>9}{'all':>9}")
    for role in ROLES:
        cells = []
        for d in ("first4", "middle", "last4", None):
            sel = [r for r in rows if r[0] == role and (d is None or r[1] == d)]
            cells.append(sum(r[2] for r in sel) / len(sel) if sel else float("nan"))
        print(f"{role:<12}" + "".join(f"{c:>9.2f}" for c in cells))
    sub = [r for r in rows if r[3] in SUB4]
    tot_numel = sum(r[4] for r in rows)
    sub_numel = sum(r[4] for r in sub)
    print(f"sub-4-bit tensors: {len(sub)}/{len(rows)} ({100*len(sub)/max(1,len(rows)):.0f}%), "
          f"by params: {100*sub_numel/max(1,tot_numel):.0f}%")
    hist = {}
    for r in rows:
        hist[r[3]] = hist.get(r[3], 0) + 1
    print("histogram:", dict(sorted(hist.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        report(p)