import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description="BitSurgeon streaming fdiag profiler")
    ap.add_argument("--model", required=True, help="HF model dir (safetensors)")
    ap.add_argument("--calib", help="jsonl/txt corpus; omit to use --wikitext")
    ap.add_argument("--wikitext", action="store_true", help="auto-download wikitext-2-raw test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--libggml", required=True, help="path to libggml.so")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--formats", default=None, help="comma list, e.g. q8_0,q6_k,q4_k,q3_k,q2_k")
    ap.add_argument("--save-split", action="store_true", help="also write calib/search/holdout npz")
    ap.add_argument("--failed-only", help="jsonl of failed prompts: surgical fdiag on exactly these")
    ap.add_argument("--failed-only-v2", help="jsonl with prompt_ids/response_ids: full-template response-only Fisher")
    ap.add_argument("--domain", help="jsonl/txt of production traffic (SQL/JSON/tool-call)")
    ap.add_argument("--anchor-frac", type=float, default=0.4, help="multi-domain anchor share 0.3-0.5")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from .calib import load_texts, make_windows, split602020, load_anchor_multi, mix_windows
    from .stream import run

    tok = AutoTokenizer.from_pretrained(args.model)
    n_windows = max(4, args.tokens // args.seq_len)
    loss_mask = None
    if args.failed_only_v2:
        recs = [json.loads(l) for l in Path(args.failed_only_v2).read_text().splitlines() if l.strip()]
        windows, masks = [], []
        eos = tok.eos_token_id or 0
        for r in recs:
            prompt = list(map(int, r["prompt_ids"]))
            response = list(map(int, r["response_ids"]))
            ids = (prompt + response)[:args.seq_len]
            plen = min(len(prompt), args.seq_len)
            if len(ids) < 4:
                continue
            pad = args.seq_len - len(ids)
            ids += [eos] * pad
            # loss_mask is sliced [:, 1:] against next-token targets.
            mask = np.zeros(args.seq_len, dtype=np.float32)
            start = max(1, plen)
            end = min(plen + len(response), args.seq_len - 1)
            for target_idx in range(start, end):
                mask[target_idx - 1] = 4.0 if target_idx < plen + 8 else 1.0
            windows.append(ids); masks.append(mask)
        if not windows:
            raise ValueError("failed-only-v2 produced no windows")
        windows = np.asarray(windows, dtype=np.int32)
        loss_mask = np.asarray(masks, dtype=np.float32)
        print(f"surgical v2: {len(windows)} full-template windows, response-only loss", flush=True)
    elif args.failed_only:
        texts = []
        for l in Path(args.failed_only).read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            texts.append(r.get("text") or r["messages"][0]["content"])
        all_ids = []
        eos = tok.eos_token_id or 0
        for text in texts:
            all_ids.extend(tok(text, add_special_tokens=False)["input_ids"])
            all_ids.append(eos)
        if not all_ids:
            raise ValueError("failed-only corpus produced no tokens")
        chunks = [all_ids[i:i + args.seq_len] for i in range(0, len(all_ids), args.seq_len)]
        chunks[-1] += [eos] * (args.seq_len - len(chunks[-1]))
        windows = np.asarray(chunks, dtype=np.int32)
        print(f"surgical fdiag on {len(windows)} packed failed-prompt windows", flush=True)
    elif args.domain:
        n_anchor = int(round(n_windows * args.anchor_frac))
        dom = make_windows(load_texts(args.domain), tok, n_windows - n_anchor, args.seq_len)
        anc = make_windows(load_anchor_multi(), tok, n_anchor, args.seq_len)
        windows = mix_windows(dom, anc, args.anchor_frac)
        print(f"anti-overfit mix: {len(dom)} domain + {len(anc)} anchor windows", flush=True)
    else:
        if args.calib:
            texts = load_texts(args.calib)
        elif args.wikitext:
            texts = load_anchor_multi(wikitext_only=True)
        else:
            ap.error("provide --calib, --wikitext, --domain or --failed-only")
        windows = make_windows(texts, tok, n_windows, args.seq_len)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if args.save_split:
        sp = split602020(windows)
        np.savez(out / "split.npz", **sp)
        calib = sp["calib"]
        print(f"split: calib={len(sp['calib'])} search={len(sp['search'])} holdout={len(sp['holdout'])} windows")
    else:
        calib = windows
    formats = args.formats.split(",") if args.formats else None
    meta = run(args.model, calib, args.out, args.libggml, args.device, formats, loss_mask)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()