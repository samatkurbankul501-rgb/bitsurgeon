"""Audit whether the measured 30B rescue funding pool could cancel its own target."""
import json
from pathlib import Path
import yaml

W = Path.home() / "bitsurgeon/work/Qwen3-30B-A3B"
BPW = {"q8_0": 8.5, "q6_k": 6.5625, "q5_k": 5.5, "q4_k": 4.5, "q3_k": 3.4375, "q2_k": 2.625,
       "iq2_xxs": 2.0625, "iq3_s": 3.4375, "iq4_xs": 4.25}
ORDER = sorted(BPW, key=lambda k: BPW[k])
r = yaml.safe_load((W / "recipe-equal.yaml").read_text())
tmap = r["tensors"]
sf = json.loads((W / "fdiag/scores.json").read_text())["tensors"]
scores = {t["name"]: {k.lower(): v for k, v in t["scores"].items()} for t in sf}
numel = {t["name"]: t["numel"] for t in sf}
rescue = {}
for n, cur in tmap.items():
    if cur == "Q2_K" and n.endswith("_exps.weight"):
        nxt = next((f for f in ORDER[ORDER.index(cur.lower()) + 1:] if f in scores[n]), None)
        if nxt:
            rescue[n] = nxt.upper()
need = sum((BPW[rescue[n].lower()] - BPW[tmap[n].lower()]) * numel[n] / 8 for n in rescue)
pool = sorted(((scores[n].get(tmap[n].lower(), 0), n) for n in tmap
               if n in scores and (".ffn_up_exps." in n or ".attn_k." in n)), key=lambda x: x[0])
freed = 0.0
selected = []
for _, n in pool:
    cl = tmap[n].lower()
    if cl not in ORDER:
        continue
    prv = next((f for f in reversed(ORDER[:ORDER.index(cl)]) if f in scores[n]), None)
    if not prv:
        continue
    selected.append((n, cl, prv, n in rescue))
    freed += (BPW[cl] - BPW[prv]) * numel[n] / 8
    if freed >= need:
        break
print("rescue", rescue, "need", need, "freed", freed, "self_cancel", any(x[3] for x in selected))
print("selected", selected)
