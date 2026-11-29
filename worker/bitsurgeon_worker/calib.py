"""Calibration corpus: token windows + deterministic 60/20/20 calib/search/held-out split."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_texts(path: str) -> list[str]:
    p = Path(path)
    if p.suffix == ".jsonl":
        return [json.loads(l)["text"] for l in p.read_text().splitlines() if l.strip()]
    return [t for t in p.read_text().split("\n\n") if t.strip()]


def make_windows(texts: list[str], tokenizer, n_windows: int, seq_len: int, seed: int = 1337) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for t in texts:
        ids = tokenizer(t, add_special_tokens=False)["input_ids"]
        if len(ids) >= seq_len:
            chunks.append(np.asarray(ids[:seq_len], dtype=np.int32))
        if len(chunks) >= n_windows * 4:
            break
    if len(chunks) < n_windows:
        # pack short texts end-to-end with eos separators
        buf: list[int] = []
        eos = tokenizer.eos_token_id or 0
        for t in texts:
            buf.extend(tokenizer(t, add_special_tokens=False)["input_ids"])
            buf.append(eos)
            while len(buf) >= seq_len:
                chunks.append(np.asarray(buf[:seq_len], dtype=np.int32))
                buf = buf[seq_len:]
            if len(chunks) >= n_windows * 4:
                break
    if len(chunks) < n_windows:
        raise ValueError(f"corpus too small: {len(chunks)} windows < {n_windows}")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(chunks))[:n_windows]
    return np.stack([chunks[i] for i in idx])


def split602020(windows: np.ndarray, seed: int = 1337) -> dict[str, np.ndarray]:
    n = len(windows)
    rng = np.random.default_rng(seed + 1)
    perm = rng.permutation(n)
    a, b = int(n * 0.6), int(n * 0.8)
    return {"calib": windows[perm[:a]], "search": windows[perm[a:b]], "holdout": windows[perm[b:]]}


def load_anchor_multi(wikitext_only: bool = False) -> list[str]:
    """Multi-domain anchor: general chat/text + math + code (anti-overfit per AlphaQ/NariQ)."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    texts = []
    f = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    texts += [r for r in pq.read_table(f).column("text").to_pylist() if r.strip()]
    if wikitext_only:
        return texts
    try:
        f = hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")
        rows = pq.read_table(f).to_pylist()[:400]
        texts += [r["question"] + "\n" + r["answer"] for r in rows]
    except Exception:
        pass
    try:
        f = hf_hub_download("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", repo_type="dataset")
        rows = pq.read_table(f).to_pylist()
        texts += [r["prompt"] + r["canonical_solution"] for r in rows]
    except Exception:
        pass
    return texts


def mix_windows(domain: np.ndarray, anchor: np.ndarray, frac: float, seed: int = 1337) -> np.ndarray:
    if not 0.0 < frac < 1.0:
        raise ValueError("anchor fraction must be between 0 and 1")
    total = len(domain) + len(anchor)
    n_anchor = int(round(total * frac))
    n_domain = total - n_anchor
    if len(domain) < n_domain or len(anchor) < n_anchor:
        raise ValueError(f"cannot satisfy anchor fraction {frac}: domain={len(domain)} anchor={len(anchor)}")
    w = np.concatenate([domain[:n_domain], anchor[:n_anchor]])
    rng = np.random.default_rng(seed + 2)
    return w[rng.permutation(len(w))]