"""Kill Gate: FP16 Phase B vs FP32 reference on identical windows.
Spearman rho over (tensor,format) scores + zero-fraction growth. rho<0.998 or zero growth => underflow.
"""
import json
import sys
from pathlib import Path

import numpy as np


def ranks(x):
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=np.float64)
    r[order] = np.arange(len(x), dtype=np.float64)
    # average ties
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt))
    np.add.at(sums, inv, r)
    return (sums / cnt)[inv]


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ra -= ra.mean(); rb -= rb.mean()
    return float(np.dot(ra, rb) / np.sqrt(np.dot(ra, ra) * np.dot(rb, rb)))


def flat(sf):
    vals, zeros = [], []
    for t in sf["tensors"]:
        for f, s in sorted(t["scores"].items()):
            vals.append(s)
        zeros.append(t.get("zero_frac", 0.0))
    return np.array(vals), float(np.mean(zeros))


a, za = flat(json.loads(Path(sys.argv[1]).read_text()))
b, zb = flat(json.loads(Path(sys.argv[2]).read_text()))
n = min(len(a), len(b))
rho = spearman(a[:n], b[:n])
print(f"pairs={n} spearman={rho:.6f} zero_frac fp32={za:.4f} fp16={zb:.4f}")
ok = rho >= 0.998 and zb <= za + 0.01
print("GATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)