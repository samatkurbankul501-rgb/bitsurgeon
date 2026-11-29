"""One-layer FP32 smoke probe for Qwen3-30B-A3B (default blk.47).
Measures real GPU peak/backward time and full per-layer CPU error-scoring cost before 48-layer fdiag.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM

from _paths import BS
sys.path.insert(0, str(BS / "worker"))
from bitsurgeon_worker.stream import WeightSource, gguf_name, is_protected_gname, build_mask  # noqa: E402
from bitsurgeon_worker.ggml_ffi import Ggml, NEEDS_IMATRIX  # noqa: E402

model_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else BS / "models/Qwen3-30B-A3B"
layer_id = int(sys.argv[2]) if len(sys.argv) > 2 else 47
chunk = int(sys.argv[3]) if len(sys.argv) > 3 else 2
seq = 512
dev = torch.device("cuda:0")
cfg = AutoConfig.from_pretrained(model_dir)
with init_empty_weights():
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
layer = model.model.layers[layer_id]
layer.to_empty(device=dev)
ws = WeightSource(model_dir)
ws.load_module(layer, f"model.layers.{layer_id}.", dtype=torch.float32, device=dev)
rotary = type(model.model.rotary_emb)(cfg).to(dev)
pos = torch.arange(seq, device=dev).unsqueeze(0).expand(chunk, seq)
mask = build_mask(chunk, seq, dev)
h = torch.randn(chunk, seq, cfg.hidden_size, device=dev, requires_grad=True)
g = torch.randn_like(h)
cos, sin = rotary(h, pos)
torch.cuda.reset_peak_memory_stats(dev)
t0 = time.time()
out = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=(cos, sin), use_cache=False)
out = out[0] if isinstance(out, tuple) else out
torch.autograd.backward(out, g)
gpu_s = time.time() - t0
peak = torch.cuda.max_memory_allocated(dev) / 2**30
print(f"GPU layer {layer_id}: backward {gpu_s:.1f}s peak {peak:.2f} GiB", flush=True)

facc = {}
linears = []
for n, m in layer.named_modules():
    if isinstance(m, torch.nn.Linear):
        gn = gguf_name(f"model.layers.{layer_id}.{n}.weight")
        if gn and not is_protected_gname(gn) and not gn.endswith("_exps.weight") and m.weight.grad is not None:
            linears.append((gn, m.weight.detach(), m.weight.grad.detach().float()))
fused = [(n, m) for n, m in layer.named_modules() if n == "mlp.experts" and hasattr(m, "gate_up_proj")]
E = int(getattr(cfg, "num_experts", 0) or 0)
if fused:
    m = fused[0][1]
    I = m.gate_up_proj.shape[1] // 2
    dg, dd = m.gate_up_proj.grad, m.down_proj.grad
    linears += [
        (f"blk.{layer_id}.ffn_gate_exps.weight", m.gate_up_proj.detach()[:, :I].reshape(E * I, cfg.hidden_size), dg[:, :I].detach().float().pow(2).reshape(E * I, cfg.hidden_size)),
        (f"blk.{layer_id}.ffn_up_exps.weight", m.gate_up_proj.detach()[:, I:].reshape(E * I, cfg.hidden_size), dg[:, I:].detach().float().pow(2).reshape(E * I, cfg.hidden_size)),
        (f"blk.{layer_id}.ffn_down_exps.weight", m.down_proj.detach().reshape(E * cfg.hidden_size, I), dd.detach().float().pow(2).reshape(E * cfg.hidden_size, I)),
    ]

# move scored layer tensors to CPU, then probe FP32 lm_head separately
linears = [(gn, wt.cpu(), ft.cpu()) for gn, wt, ft in linears]
layer.to_empty(device="meta")
torch.cuda.empty_cache()
model.lm_head.to_empty(device=dev)
ws.load_module(model.lm_head, "lm_head.", dtype=torch.float32, device=dev)
hh = torch.randn(chunk, seq, cfg.hidden_size, device=dev, requires_grad=True)
logits = torch.cat([hh.reshape(-1, cfg.hidden_size)[st:st+512] @ model.lm_head.weight.t()
                    for st in range(0, chunk * seq, 512)], dim=0)
targets = torch.randint(0, model.lm_head.weight.shape[0], (chunk * seq,), device=dev)
torch.cuda.reset_peak_memory_stats(dev)
thead = time.time()
loss = torch.nn.functional.cross_entropy(logits, targets)
loss.backward()
head_peak = torch.cuda.max_memory_allocated(dev) / 2**30
print(f"GPU FP32 lm_head chunked: {time.time()-thead:.1f}s peak {head_peak:.2f} GiB", flush=True)
model.lm_head.to_empty(device="meta")
torch.cuda.empty_cache()

run_dir = BS / "work/Qwen3-30B-A3B/fdiag-short"
meta = json.loads((run_dir / "run_meta.json").read_text())
ncall = meta["loss_tokens"]
zd = np.load(run_dir / "imatrix.npz")
ze = np.load(run_dir / "exp_imatrix.npz")
zc = np.load(run_dir / "exp_counts.npz")
ggml = Ggml(str(BS / "llama.cpp/build/bin/libggml-base.so"))
formats = ["q8_0", "q6_k", "q5_k", "q4_k", "q3_k", "q2_k", "iq2_xxs", "iq3_s", "iq4_xs"]

def score(item):
    gn, wt, ft = item
    w = wt.cpu().numpy().astype(np.float32)
    f = ft.cpu().numpy().astype(np.float32)
    ne0 = w.shape[-1]
    expert = gn in ze.files
    if expert:
        cnt = zc[gn].astype(np.float32)
        im = np.where(cnt[:, None] > 0, ze[gn] / np.maximum(cnt[:, None], 1.0), 1.0).astype(np.float32)
        rows = w.shape[0] // E
    else:
        im = (zd[gn] / ncall).astype(np.float32) if gn in zd.files else np.ones(ne0, dtype=np.float32)
    total = 0.0
    for fmt in formats:
        if ne0 % ggml.blck_size(fmt) != 0 or (fmt in NEEDS_IMATRIX and im is None):
            continue
        if expert:
            for e in range(E):
                q = ggml.quantize(fmt, np.ascontiguousarray(w[e * rows:(e + 1) * rows]), im[e])
                total += float(np.sum(f[e * rows:(e + 1) * rows] * (q - w[e * rows:(e + 1) * rows]) ** 2, dtype=np.float64))
        else:
            q = ggml.quantize(fmt, w, im)
            total += float(np.sum(f * (q - w) ** 2, dtype=np.float64))
    return gn, total

t1 = time.time()
with ThreadPoolExecutor(max_workers=16) as ex:
    results = list(ex.map(score, linears))
cpu_s = time.time() - t1
print(f"CPU score one layer: {cpu_s:.1f}s, {len(results)} tensors x {len(formats)} formats", flush=True)
print(f"ESTIMATE 48 layers: GPU~{gpu_s*48/60:.1f} min serial; CPU~{cpu_s*48/60:.1f} min serial /3 in-flight", flush=True)
print("LAYER-PROBE-COMPLETE", flush=True)