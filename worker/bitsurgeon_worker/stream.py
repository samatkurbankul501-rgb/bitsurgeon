"""Streaming per-layer Fisher (fdiag) + byte-identical quantization error.

Two passes over the model, one transformer block resident on GPU at a time:
  Phase A (no grad): embed -> blocks -> save boundary hidden states to SSD;
                     accumulate per-linear importance matrices (sum x^2).
  Head: FP32 lm_head, chunked cross-entropy -> g_L = dLoss/dh_L.
  Phase B (reverse): recompute block i with autograd, backward(g_{i+1}) yields
                     weight grads (fdiag += grad^2) and g_i; while the block is
                     resident, ggml_quantize_chunk measures per-format weighted
                     error S[m,l] = sum_j F_j (dW_j)^2 (kmix / llamap recipe).

Peak VRAM ~ one block in FP32 + its grads + one boundary activation + g vector.
Dense llama/qwen2/qwen3 architectures; MoE raises (next iteration).
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from accelerate import init_empty_weights

from .ggml_ffi import Ggml, GGML_TYPE, NEEDS_IMATRIX

# byte-verified against stock llama-quantize (scripts/byte_identity.py, sums/ncall imatrix)
DEFAULT_FORMATS = ["q8_0", "q6_k", "q5_k", "q4_k", "q3_k", "q2_k", "iq2_xxs", "iq3_s", "iq4_xs"]

HF_TO_GGUF = {
    "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
}


def gguf_name(hf_name: str) -> str | None:
    if hf_name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if hf_name == "lm_head.weight":
        return "output.weight"
    if not hf_name.startswith("model.layers."):
        return None
    parts = hf_name.split(".")
    i = parts[2]
    tail = ".".join(parts[3:-1])
    if tail in HF_TO_GGUF:
        return f"blk.{i}.{HF_TO_GGUF[tail]}.weight"
    # MoE: experts stack into single 3D GGUF tensors; router/shared experts are protected
    if tail.startswith("mlp.experts."):
        role = tail.split(".")[-1]
        m = {"gate_proj": "ffn_gate_exps", "up_proj": "ffn_up_exps", "down_proj": "ffn_down_exps"}
        if role in m:
            return f"blk.{i}.{m[role]}.weight"
    return None


def is_protected_gname(g: str) -> bool:
    return g.endswith("ffn_gate_inp.weight") or "_shexp." in g or g.endswith("ssm_out.weight")


def alpha_hill(w: np.ndarray) -> float:
    """PL_Alpha_Hill (AlphaQ Eq.3, Hill estimator) on FARMS 256x256 submatrix.
    Smaller alpha = heavier spectral tail = MORE important (arXiv:2606.04980 §3.2)."""
    rng = np.random.default_rng(0)
    r = rng.choice(w.shape[0], size=min(256, w.shape[0]), replace=False)
    c = rng.choice(w.shape[1], size=min(256, w.shape[1]), replace=False)
    sub = w[np.ix_(r, c)].astype(np.float64)
    ev = np.linalg.svd(sub, compute_uv=False) ** 2
    ev = np.sort(ev[ev > 0])
    k = max(8, len(ev) // 4)
    tail = ev[-k:]
    lmin = tail[0]
    return float(1.0 + 1.0 / np.mean(np.log(tail / lmin)))


class WeightSource:
    def __init__(self, model_dir: Path):
        idx = model_dir / "model.safetensors.index.json"
        self.files: dict[str, Path] = {}
        if idx.exists():
            wm = json.loads(idx.read_text())["weight_map"]
            for k, shard in wm.items():
                self.files[k] = model_dir / shard
        else:
            st = model_dir / "model.safetensors"
            with safe_open(st, framework="pt") as f:
                for k in f.keys():
                    self.files[k] = st
        self._handles: dict[Path, object] = {}

    def get(self, key: str) -> torch.Tensor:
        p = self.files[key]
        if p not in self._handles:
            self._handles[p] = safe_open(p, framework="pt", device="cpu")
        return self._handles[p].get_tensor(key)

    def load_module(self, module: torch.nn.Module, prefix: str, dtype=torch.float32, device="cpu"):
        sd = {}
        for k in list(self.files):
            if k.startswith(prefix):
                sd[k[len(prefix):]] = self.get(k).to(dtype=dtype, device=device)
        # transformers 5.x fused MoE experts: checkpoint stores per-expert weights
        if "mlp.experts.gate_up_proj" in module.state_dict() and "mlp.experts.0.gate_proj.weight" in sd:
            E = max(int(k.split(".")[2]) for k in sd if k.startswith("mlp.experts.")) + 1
            gu, dn = [], []
            for e in range(E):
                g = sd.pop(f"mlp.experts.{e}.gate_proj.weight")
                u = sd.pop(f"mlp.experts.{e}.up_proj.weight")
                d = sd.pop(f"mlp.experts.{e}.down_proj.weight")
                gu.append(torch.cat([g, u], dim=0))
                dn.append(d)
            sd["mlp.experts.gate_up_proj"] = torch.stack(gu)
            sd["mlp.experts.down_proj"] = torch.stack(dn)
        missing, unexpected = module.load_state_dict(sd, strict=False, assign=True)
        real_missing = [m for m in missing if not m.endswith("rotary_emb.inv_freq")]
        if real_missing or unexpected:
            raise RuntimeError(f"load {prefix}: missing={real_missing} unexpected={unexpected}")


def build_mask(b: int, s: int, device) -> torch.Tensor:
    m = torch.full((s, s), torch.finfo(torch.float32).min, device=device)
    m.triu_(1)
    return m.expand(b, 1, s, s).contiguous()


def run(
    model_dir: str,
    calib_ids: np.ndarray,
    out_dir: str,
    libggml: str,
    device: str = "cuda:0",
    formats: list[str] | None = None,
    loss_mask: np.ndarray | None = None,
    log=print,
) -> dict:
    torch.set_float32_matmul_precision("highest")
    dev = torch.device(device)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    formats = formats or DEFAULT_FORMATS
    ggml = Ggml(libggml)

    cfg = AutoConfig.from_pretrained(model_dir)
    moe = bool(getattr(cfg, "num_experts", None)) or "moe" in cfg.model_type
    if moe:
        log(f"MoE detected ({cfg.model_type}): experts scored per-expert and summed into stacked 3D tensors")
    n_layers = cfg.num_hidden_layers
    hidden = cfg.hidden_size
    ids = torch.from_numpy(calib_ids.astype(np.int64)).to(dev)
    b, s = ids.shape
    n_tok = b * (s - 1)
    log(f"model={cfg.model_type} layers={n_layers} hidden={hidden} calib={b}x{s} ({n_tok} loss tokens)")

    with init_empty_weights():
        try:
            model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
        except TypeError:
            model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32)
    model.config.use_cache = False
    ws = WeightSource(Path(model_dir))
    rotary = type(model.model.rotary_emb)(cfg).to(dev)
    pos = torch.arange(s, device=dev).unsqueeze(0).expand(b, s)
    mask = build_mask(b, s, dev)

    boundaries = np.lib.format.open_memmap(
        out / "boundaries.npy", mode="w+", dtype=np.float32, shape=(n_layers + 1, b, s, hidden))
    imatrix: dict[str, np.ndarray] = {}
    exp_acc: dict[str, np.ndarray] = {}
    exp_cnt: dict[str, np.ndarray] = {}
    layer_routing: dict = {}
    n_experts = int(getattr(cfg, "num_experts", 0) or 0)
    scores: dict[str, dict] = {}
    peak_mem = [0]

    def note_mem():
        peak_mem[0] = max(peak_mem[0], torch.cuda.max_memory_allocated(dev))
        if os.environ.get("BS_MEMDBG"):
            import gc
            big = []
            for o in gc.get_objects():
                try:
                    if torch.is_tensor(o) and o.is_cuda and o.numel() * o.element_size() > 2**29:
                        big.append((tuple(o.shape), str(o.dtype), round(o.numel() * o.element_size() / 2**30, 2)))
                except Exception:
                    pass
            big.sort(key=lambda x: -x[2])
            log(f"  [mem] allocated {torch.cuda.memory_allocated(dev)/2**30:.2f} GiB top={big[:6]}")

    def layer_forward(layer, h, m, p):
        cos, sin = rotary(h, p)
        out = layer(h, attention_mask=m.to(h.dtype), position_ids=p,
                    position_embeddings=(cos, sin), use_cache=False)
        return out[0] if isinstance(out, tuple) else out

    # ---- Phase A: forward, boundaries to SSD, imatrix accumulation ----
    t0 = time.time()
    model.model.embed_tokens.to_empty(device=dev)
    ws.load_module(model.model.embed_tokens, "model.embed_tokens.", device=dev)
    h = model.model.embed_tokens(ids)
    boundaries[0] = h.detach().cpu().numpy()
    embed_w_cpu = model.model.embed_tokens.weight.detach().cpu().numpy().astype(np.float32)
    # embedding lookup: each token contributes 1 to every hidden column (ne0), not per vocab row
    imatrix["token_embd.weight"] = np.full(int(model.model.embed_tokens.weight.shape[1]), float(ids.numel()), dtype=np.float64)
    for i in range(n_layers):
        layer = model.model.layers[i]
        layer.to_empty(device=dev)
        ws.load_module(layer, f"model.layers.{i}.", device=dev)
        hooks = []
        for name, mod in layer.named_modules():
            if name == "mlp.gate":
                def rhook(m, args, out, i=i):
                    logits = out[0] if isinstance(out, tuple) else out
                    k = int(getattr(cfg, "num_experts_per_tok", 8))
                    layer_routing[i] = torch.topk(logits.detach(), k, dim=-1).indices.cpu()
                hooks.append(mod.register_forward_hook(rhook))
                continue
            if name == "mlp.experts" and hasattr(mod, "gate_up_proj"):
                def ehook(m, args, i=i, mod=mod):
                    x = args[0].detach()
                    rt = layer_routing.get(i)
                    if rt is None:
                        return
                    xf = x.pow(2).double().cpu().numpy()
                    rtc = rt.numpy()
                    gu = mod.gate_up_proj.detach()
                    I = gu.shape[1] // 2
                    for e in range(n_experts):
                        mask = (rtc == e).any(axis=-1)
                        if not mask.any():
                            continue
                        for gn in (f"blk.{i}.ffn_gate_exps.weight", f"blk.{i}.ffn_up_exps.weight"):
                            a = exp_acc.setdefault(gn, np.zeros((n_experts, x.shape[-1]), dtype=np.float64))
                            a[e] += xf[mask].sum(axis=0)
                            exp_cnt.setdefault(gn, np.zeros(n_experts))[e] += mask.sum()
                        exp_cnt.setdefault(f"blk.{i}.ffn_down_exps.weight", np.zeros(n_experts))[e] += mask.sum()
                        xe = x[mask]
                        inter = torch.nn.functional.silu(xe @ gu[e, :I].t()) * (xe @ gu[e, I:].t())
                        ad = exp_acc.setdefault(f"blk.{i}.ffn_down_exps.weight", np.zeros((n_experts, I), dtype=np.float64))
                        ad[e] += inter.pow(2).sum(dim=0).double().cpu().numpy()
                hooks.append(mod.register_forward_pre_hook(ehook))
                continue
            if not isinstance(mod, torch.nn.Linear):
                continue
            gname = gguf_name(f"model.layers.{i}.{name}.weight")
            if gname is None or is_protected_gname(gname) or gname.endswith("_exps.weight"):
                continue
            if ".mlp.experts." in name:
                e = int(name.split(".mlp.experts.")[1].split(".")[0])
                acc = exp_acc.setdefault(gname, np.zeros((n_experts, mod.in_features), dtype=np.float64))
                cnt = exp_cnt.setdefault(gname, np.zeros(n_experts, dtype=np.float64))
                def hook(m, args, acc=acc, cnt=cnt, e=e):
                    x = args[0].detach()
                    acc[e] += x.pow(2).sum(dim=tuple(range(x.ndim - 1))).double().cpu().numpy()
                    cnt[e] += x.shape[0]
                hooks.append(mod.register_forward_pre_hook(hook))
            else:
                acc = imatrix.setdefault(gname, np.zeros(mod.in_features, dtype=np.float64))
                def hook(m, args, acc=acc):
                    x = args[0].detach()
                    acc += x.pow(2).sum(dim=tuple(range(x.ndim - 1))).double().cpu().numpy()
                hooks.append(mod.register_forward_pre_hook(hook))
        with torch.no_grad():
            h = layer_forward(layer, h, mask, pos)
        for hk in hooks:
            hk.remove()
        boundaries[i + 1] = h.detach().cpu().numpy()
        layer.to_empty(device="meta")
        torch.cuda.empty_cache()
        note_mem()
        if (i + 1) % 8 == 0 or i == n_layers - 1:
            log(f"  forward {i+1}/{n_layers}  {time.time()-t0:.0f}s  peak {peak_mem[0]/2**30:.2f} GiB")
    h_final = torch.from_numpy(boundaries[n_layers].copy()).to(dev)
    del h
    torch.cuda.empty_cache()

    # ---- FP32 head: chunked CE -> g_L ----
    model.model.norm.to_empty(device=dev)
    ws.load_module(model.model.norm, "model.norm.", device=dev)
    model.lm_head.to_empty(device=dev)
    ws.load_module(model.lm_head, "lm_head.", device=dev)
    tied = getattr(cfg, "tie_word_embeddings", False)
    if tied:
        model.lm_head.weight = model.model.embed_tokens.weight
    h_final.requires_grad_(True)
    h_norm = model.model.norm(h_final)
    imatrix["output.weight"] = h_norm.detach().pow(2).sum(dim=(0, 1)).double().cpu().numpy()
    targets = ids[:, 1:].reshape(-1)
    h_loss = h_norm[:, :-1, :].reshape(-1, hidden)
    total = torch.zeros((), device=dev)
    chunk = 512
    flat_mask = None if loss_mask is None else torch.from_numpy(loss_mask[:, 1:].astype(np.float32)).to(dev).reshape(-1)
    for st in range(0, h_loss.shape[0], chunk):
        logits = h_loss[st:st + chunk] @ model.lm_head.weight.t()
        ce = torch.nn.functional.cross_entropy(
            logits, targets[st:st + chunk], reduction="none")
        if flat_mask is None:
            total = total + ce.sum()
        else:
            total = total + (ce * flat_mask[st:st + chunk]).sum()
    denom = n_tok if flat_mask is None else float(flat_mask.sum().item())
    loss = total / max(denom, 1.0)
    loss.backward()
    g_next = h_final.grad.detach().clone()
    # FP16 underflow guard (sm70 has no BF16): scale incoming gradient so RMS~1,
    # undo K^2 on the accumulated Fisher diagonal before scoring.
    rms = float(g_next.pow(2).mean().sqrt())
    K = float(np.clip(1.0 / max(rms, 1e-12), 1.0, 1e4))
    g_next = g_next * K
    head_grad = model.lm_head.weight.grad.detach().clone() if model.lm_head.weight.grad is not None else None
    log(f"head loss {loss.item():.4f}  {time.time()-t0:.0f}s  peak {peak_mem[0]/2**30:.2f} GiB")

    # ---- CPU error pool: GPU does backward only; quantize+error run on CPU ----
    # producer-consumer: outer pool = layers in flight (RAM semaphore), inner pool = formats.
    def cpu_score(gname, w, f, im, cnt=None):
        ne0 = w.shape[-1]
        allowed = formats
        if gname == "output.weight":
            allowed = ["q8_0", "q6_k"]
        elif gname == "token_embd.weight":
            allowed = ["q8_0", "q6_k", "q5_k", "q4_k", "iq4_xs", "q3_k", "iq3_s"]
        menu = [fmt for fmt in allowed if ne0 % ggml.blck_size(fmt) == 0
                and (fmt not in NEEDS_IMATRIX or im is not None)]
        if not menu:
            return None
        if im is not None and im.ndim == 2:
            # stacked 3D experts: per-expert quantize with per-expert normalized imatrix.
            # Rare experts blend noisy fdiag with a spectral prior IN THE SAME UNITS:
            # F_bar = median_{c_e>=64}(S_fdiag_e / (MSE_e*size_e)); prior = F_bar*MSE*size*(alpha_med/alpha_e)^gamma
            E = im.shape[0]
            rows = w.shape[0] // E
            alphas = np.array([alpha_hill(w[e * rows:(e + 1) * rows]) for e in range(E)])
            amed = float(np.median(alphas)) or 1.0
            amin, amax = float(alphas.min()), float(alphas.max())
            va = float(alphas.var())
            gamma = amin * (amax - amin) / va if va > 1e-12 else 1.0
            gamma = float(np.clip(gamma, 0.5, 4.0))
            k = 64.0
            raw = []
            for e in range(E):
                we = w[e * rows:(e + 1) * rows]
                fe = f[e * rows:(e + 1) * rows]
                per_fmt = {}
                for fmt in menu:
                    q = ggml.quantize(fmt, we, im[e])
                    d2 = (q - we) ** 2
                    per_fmt[fmt] = (float(np.sum(fe * d2, dtype=np.float64)),
                                    float(np.mean(d2, dtype=np.float64)) * we.size)
                raw.append(per_fmt)
            fbar = {}
            for fmt in menu:
                ratios = [raw[e][fmt][0] / raw[e][fmt][1] for e in range(E)
                          if cnt is not None and cnt[e] >= k and raw[e][fmt][1] > 0]
                if len(ratios) < 8 and cnt is not None:
                    # short/failed-only runs: fall back to top-25% most active experts
                    order = np.argsort(-cnt)
                    top = [e for e in order[:max(1, E // 4)] if cnt[e] > 0 and raw[e][fmt][1] > 0]
                    ratios = [raw[e][fmt][0] / raw[e][fmt][1] for e in top]
                if not ratios:
                    ratios = [raw[e][fmt][0] / raw[e][fmt][1] for e in range(E) if raw[e][fmt][1] > 0]
                fbar[fmt] = float(np.median(ratios)) if ratios else 0.0
            sc = {}
            for fmt in menu:
                total = 0.0
                for e in range(E):
                    s_f, mse_size = raw[e][fmt]
                    prior = fbar[fmt] * mse_size * (amed / max(alphas[e], 1e-6)) ** gamma
                    ce = float(cnt[e]) if cnt is not None else 0.0
                    total += (ce * s_f + k * prior) / (ce + k)
                sc[fmt] = total
            ratios = []
            if "q4_k" in sc:
                for e in range(E):
                    sf_e, mse_e = raw[e]["q4_k"]
                    prior_e = fbar["q4_k"] * mse_e * (amed / max(alphas[e], 1e-6)) ** gamma
                    if sf_e > 0:
                        ratios.append((float(cnt[e]) if cnt is not None else 0.0, prior_e / sf_e))
            active = [r for c, r in ratios if c >= 64]
            rare = [r for c, r in ratios if c < 16]
            return {"name": gname, "numel": int(w.size), "ne0": int(ne0), "scores": sc,
                    "pl_alpha_hill": float(amed), "alpha_gamma": gamma,
                    "prior_ratio_active": float(np.median(active)) if active else None,
                    "prior_ratio_rare": float(np.median(rare)) if rare else None,
                    "zero_frac": float(np.mean(f == 0)),
                    "expert_counts": cnt.tolist() if cnt is not None else None}

        def one(fmt):
            q = ggml.quantize(fmt, w, im)
            return fmt, float(np.sum(f * (q - w) ** 2, dtype=np.float64))

        with ThreadPoolExecutor(max_workers=min(16, len(menu))) as ex:
            sc = dict(ex.map(one, menu))
        return {"name": gname, "numel": int(w.size), "ne0": int(ne0), "scores": sc,
                "pl_alpha_hill": alpha_hill(w), "zero_frac": float(np.mean(f == 0))}

    def layer_task(items):
        return [r for r in (cpu_score(*it) for it in items) if r is not None]

    def norm_im(gname):
        im = imatrix.get(gname)
        # quantize.cpp divides imatrix sums by counts/ncall before quantizing (byte-identity proven)
        return None if im is None else im.astype(np.float32) / n_tok

    def tensor_items(pairs, div=None):
        # pairs carry (gname, weight, F) where F is ALREADY squared Fisher diagonal
        d = div if div is not None else K * K
        items = []
        for gname, wt, ft in pairs:
            w = wt.detach().cpu().numpy().astype(np.float32)
            f = ft.detach().cpu().numpy().astype(np.float32) / d
            w = np.ascontiguousarray(w.reshape(-1, w.shape[-1]))
            f = np.ascontiguousarray(f.reshape(-1, f.shape[-1]))
            if gname in exp_acc:
                cnt = exp_cnt[gname]
                # quantize.cpp: sums/counts per expert, count<=0 -> 1.0
                im2 = np.where(cnt[:, None] > 0, exp_acc[gname] / np.maximum(cnt[:, None], 1.0), 1.0)
                items.append((gname, w, f, im2.astype(np.float32), cnt.astype(np.float32)))
            else:
                items.append((gname, w, f, norm_im(gname), None))
        return items

    outer = ThreadPoolExecutor(max_workers=max(1, int(os.environ.get("BS_INFLIGHT", "3"))))  # adaptive layers in flight
    futures = []

    # tied: head grad scores both embedding names; untied: output.weight only
    emb_pairs = []
    if head_grad is not None:
        hg2 = head_grad.pow(2)
        if tied:
            emb_pairs = [("token_embd.weight", model.model.embed_tokens.weight, hg2),
                         ("output.weight", model.model.embed_tokens.weight, hg2)]
        else:
            emb_pairs = [("output.weight", model.lm_head.weight, hg2)]
    if emb_pairs:
        futures.append(outer.submit(layer_task, tensor_items(emb_pairs, K * K)))
        # drop GPU refs immediately: holding them pinned ~7.5 GiB through Phase B
        del emb_pairs, head_grad, hg2
    model.lm_head.to_empty(device="meta")
    model.model.norm.to_empty(device="meta")
    model.model.embed_tokens.to_empty(device="meta")
    # force-release GPU storage: to_empty alone left embed/lm_head resident (memdbg proof)
    model.lm_head.weight.data = torch.empty(0, device="meta")
    model.model.embed_tokens.weight.data = torch.empty(0, device="meta")
    torch.cuda.empty_cache()

    # ---- Phase B: reverse streaming backward; GPU never waits for quantization ----
    # Microbatch chunks bound the autograd graph VRAM; F accumulates across chunks.
    CHUNK = int(os.environ.get("BS_CHUNK", "8"))
    n_chunks = (b + CHUNK - 1) // CHUNK
    g_chunks = [g_next[c * CHUNK:(c + 1) * CHUNK].clone() for c in range(n_chunks)]
    layer_div = {}  # per-layer cumulative gradient-scale^2 to undo on fdiag
    cum = K * K
    masks, poss = [], []
    for c in range(n_chunks):
        nc = min(CHUNK, b - c * CHUNK)
        masks.append(build_mask(nc, s, dev))
        poss.append(torch.arange(s, device=dev).unsqueeze(0).expand(nc, s))
    fp16_phase_b = os.environ.get("BS_F16") == "1"
    phase_b_dtypes = set()
    for i in range(n_layers - 1, -1, -1):
        layer = model.model.layers[i]
        layer.to_empty(device=dev)
        # FP32 is the default; FP16 is an explicit kill-gate experiment.
        prefix = f"model.layers.{i}."
        use_fp16 = False
        if fp16_phase_b:
            mx = max(float(ws.get(k).abs().max()) for k in ws.files if k.startswith(prefix))
            use_fp16 = mx <= 65500.0
        ldtype = torch.float16 if use_fp16 else torch.float32
        phase_b_dtypes.add(str(ldtype).removeprefix("torch."))
        ws.load_module(layer, prefix, dtype=ldtype, device=dev)
        linears = [(gguf_name(f"model.layers.{i}.{n}.weight"), m)
                   for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)]
        linears = [(g, m) for g, m in linears if g is not None and not is_protected_gname(g)]
        facc = {}
        for g, m in linears:
            if g not in facc:
                facc[g] = torch.zeros(m.weight.shape, dtype=torch.float32, device=dev)
        fused = [(n, m) for n, m in layer.named_modules() if n == "mlp.experts" and hasattr(m, "gate_up_proj")]
        for n, m in fused:
            I = m.gate_up_proj.shape[1] // 2
            for gn, shp in ((f"blk.{i}.ffn_gate_exps.weight", (n_experts * I, hidden)),
                            (f"blk.{i}.ffn_up_exps.weight", (n_experts * I, hidden)),
                            (f"blk.{i}.ffn_down_exps.weight", (n_experts * hidden, I))):
                facc.setdefault(gn, torch.zeros(shp, dtype=torch.float32, device=dev))
        for c in range(n_chunks):
            sl = slice(c * CHUNK, min((c + 1) * CHUNK, b))
            h_in = torch.from_numpy(boundaries[i][sl].copy()).to(dev).to(ldtype).requires_grad_(True)
            h_out = layer_forward(layer, h_in, masks[c], poss[c])
            # per-layer gradient scale k_l keeps FP16 backward RMS~1 at every depth
            grms = float(g_chunks[c].pow(2).mean().sqrt())
            kl = float(np.clip(1.0 / max(grms, 1e-12), 1.0, 1e3))
            cum *= kl * kl
            torch.autograd.backward(h_out, (g_chunks[c] * kl).to(ldtype))
            g_chunks[c] = h_in.grad.detach().float().clone()
            for g, m in linears:
                if m.weight.grad is not None:
                    facc[g] += m.weight.grad.detach().float().pow(2)
                    m.weight.grad = None
            for n, m in fused:
                I = m.gate_up_proj.shape[1] // 2
                dg = m.gate_up_proj.grad
                dd = m.down_proj.grad
                if dg is not None:
                    facc[f"blk.{i}.ffn_gate_exps.weight"] += dg[:, :I].detach().float().pow(2).reshape(n_experts * I, hidden)
                    facc[f"blk.{i}.ffn_up_exps.weight"] += dg[:, I:].detach().float().pow(2).reshape(n_experts * I, hidden)
                    m.gate_up_proj.grad = None
                if dd is not None:
                    facc[f"blk.{i}.ffn_down_exps.weight"] += dd.detach().float().pow(2).reshape(n_experts * hidden, I)
                    m.down_proj.grad = None
        layer_div[i] = cum
        grouped = {}
        for g, m in linears:
            grouped.setdefault(g, []).append(m.weight.detach())
        pairs = [(g, torch.cat(ws, dim=0) if len(ws) > 1 else ws[0], facc[g])
                 for g, ws in grouped.items()]
        for n, m in fused:
            I = m.gate_up_proj.shape[1] // 2
            gu = m.gate_up_proj.detach()
            pairs.append((f"blk.{i}.ffn_gate_exps.weight", gu[:, :I].reshape(n_experts * I, hidden), facc[f"blk.{i}.ffn_gate_exps.weight"]))
            pairs.append((f"blk.{i}.ffn_up_exps.weight", gu[:, I:].reshape(n_experts * I, hidden), facc[f"blk.{i}.ffn_up_exps.weight"]))
            pairs.append((f"blk.{i}.ffn_down_exps.weight", m.down_proj.detach().reshape(n_experts * hidden, I), facc[f"blk.{i}.ffn_down_exps.weight"]))
        futures.append(outer.submit(layer_task, tensor_items(pairs, layer_div[i])))
        layer.to_empty(device="meta")
        torch.cuda.empty_cache()
        note_mem()
        if i % 8 == 0 or i == 0:
            log(f"  backward {i}  {time.time()-t0:.0f}s  peak {peak_mem[0]/2**30:.2f} GiB")
    # honest token_embd Fisher: sparse index_add of g_0^2 (no synthetic lm_head proxy)
    emb_prior_stats = None
    if embed_w_cpu is not None:
        f_emb = torch.zeros_like(torch.from_numpy(embed_w_cpu), device=dev)
        scale = np.sqrt(layer_div[0])
        for c in range(n_chunks):
            sl = slice(c * CHUNK, min((c + 1) * CHUNK, b))
            fidx = ids[sl].reshape(-1)
            gg = (g_chunks[c] / scale).reshape(-1, hidden)
            f_emb.index_add_(0, fidx, gg.pow(2))
        seen = f_emb.sum(dim=1) > 0
        if seen.any():
            med = float(torch.median(f_emb[seen]))
            seen_mass = float(f_emb[seen].sum())
            unseen_n = int((~seen).sum())
            coeff = 0.05
            frac = unseen_n * coeff * med / (seen_mass + unseen_n * coeff * med)
            if frac < 0.10 or frac > 0.30:
                coeff = float(np.clip(0.15 * seen_mass / max(unseen_n * med, 1e-30), 0.01, 0.5))
            prior = coeff * med
            f_emb[~seen] = prior
            total_mass = float(f_emb.sum())
            emb_prior_stats = {"seen_rows": int(seen.sum()), "unseen_rows": int((~seen).sum()),
                               "unseen_mass_frac": float(f_emb[~seen].sum() / total_mass),
                               "prior_per_row": float(prior), "prior_coefficient": coeff}
        rec = cpu_score("token_embd.weight", embed_w_cpu, f_emb.cpu().numpy(),
                        imatrix.get("token_embd.weight") / n_tok if imatrix.get("token_embd.weight") is not None else None)
        if rec is not None:
            scores[rec["name"]] = rec
    for fut in futures:
        for rec in fut.result():
            scores[rec["name"]] = rec
    outer.shutdown(wait=True)

    # ---- outputs ----
    # raw sums, exactly like stock llama-imatrix (scale cancels inside the quantizers)
    for gname, acc in imatrix.items():
        imatrix[gname] = acc.astype(np.float32)
    np.savez(out / "imatrix.npz", **imatrix)
    if exp_acc:
        np.savez(out / "exp_imatrix.npz", **{k: v.astype(np.float32) for k, v in exp_acc.items()})
        np.savez(out / "exp_counts.npz", **{k: v.astype(np.float32) for k, v in exp_cnt.items()})
    sf = {"model": cfg.model_type, "ceiling": None,
          "tensors": sorted(scores.values(), key=lambda t: t["name"])}
    (out / "scores.json").write_text(json.dumps(sf, indent=1))
    meta = {
        "model_type": cfg.model_type, "n_layers": n_layers, "hidden": hidden,
        "calib_shape": [b, s], "loss_tokens": n_tok, "head_loss": float(loss.item()),
        "peak_vram_gib": peak_mem[0] / 2**30, "seconds": time.time() - t0,
        "formats": formats, "device": str(dev), "grad_scale_K": K,
        "phase_b_dtype_requested": "fp16" if fp16_phase_b else "fp32",
        "phase_b_dtypes": sorted(phase_b_dtypes),
        "emb_prior_stats": emb_prior_stats,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(dev),
    }
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    (out / "boundaries.npy").unlink(missing_ok=True)
    log(f"DONE: {len(scores)} tensors scored, peak {meta['peak_vram_gib']:.2f} GiB, {meta['seconds']:.0f}s")
    return meta