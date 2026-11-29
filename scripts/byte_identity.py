"""Phase-0 Kill Gate: byte-identity of ggml_quantize_chunk vs stock llama-quantize output.

Compares raw quantized bytes for the same tensor + format + imatrix, testing both
raw sums and sums/ncall (quantize.cpp normalizes by counts/ncall before quantizing).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

from _paths import BS
sys.path.insert(0, str(BS / "llama.cpp" / "gguf-py"))
sys.path.insert(0, str(BS / "worker"))
from gguf import GGUFReader  # noqa: E402
from bitsurgeon_worker.ggml_ffi import Ggml  # noqa: E402

work = BS / "work" / os.environ.get("BS_WORK_MODEL", "Qwen3-1.7B")
if sys.argv[1] == "--expert":
    work = BS / "work/Qwen3-30B-A3B"
    fmt = sys.argv[2]
    tensor = sys.argv[3]
    ref_name = sys.argv[4]
elif sys.argv[1] == "--expert1":
    work = BS / "work/Qwen3-30B-A3B"
    fmt = sys.argv[2]
    tensor = sys.argv[3]
    ref_name = sys.argv[4]
else:
    fmt = sys.argv[1] if len(sys.argv) > 1 else "iq3_s"
    tensor = sys.argv[2] if len(sys.argv) > 2 else None
    ref_name = sys.argv[4] if len(sys.argv) > 4 else "bs-equal.gguf"

src = GGUFReader(str(work / "model-f16.gguf"))
ref_name = sys.argv[4] if len(sys.argv) > 4 else "bs-equal.gguf"
ref_path = Path(ref_name)
if not ref_path.exists():
    ref_path = work / ref_path
ref = GGUFReader(str(ref_path))
run_dir = work / "fdiag-short" if (work / "fdiag-short/run_meta.json").exists() else (work / "fdiag16k" if (work / "fdiag16k/run_meta.json").exists() else work / "fdiag")
meta = json.loads((run_dir / "run_meta.json").read_text())
ncall = meta["loss_tokens"]
div_override = float(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[1] not in ("--expert", "--expert1") else None
z = np.load(run_dir / "imatrix.npz")
ggml = Ggml(str(BS / "llama.cpp/build/bin/libggml-base.so"))

# pick a tensor whose bs-equal format matches requested fmt
if tensor is None:
    needs_im = fmt in ("iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq1_s", "iq1_m")
    for t in ref.tensors:
        if t.tensor_type.name.lower() == fmt and (t.name in z.files or not needs_im):
            tensor = t.name
            break
assert tensor, f"no tensor with format {fmt}"
st = next(t for t in src.tensors if t.name == tensor)
rt = next(t for t in ref.tensors if t.name == tensor)
d = st.data
if d.dtype == np.uint16:
    d = d.view(np.float16)
# gguf-py shape = [ne0, ne1, ...]: row length is shape[0], rows = numel/ne0
ne0 = int(st.shape[0])
w = np.ascontiguousarray(d.astype(np.float32).reshape(-1, ne0))
raw = z[tensor].astype(np.float32) if tensor in z.files else None
ref_bytes = rt.data.tobytes()
print(f"tensor={tensor} fmt={fmt} shape={st.shape} ref_bytes={len(ref_bytes)} ncall={ncall}")
if tensor.endswith("_exps.weight"):
    fd = run_dir
    if not (fd / "exp_imatrix.npz").exists():
        fd = work / "fdiag-short" if (work / "fdiag-short/exp_imatrix.npz").exists() else fd
    ez = np.load(fd / "exp_imatrix.npz")[tensor].astype(np.float32)
    cz = np.load(fd / "exp_counts.npz")[tensor].astype(np.float32)
    E = ez.shape[0]
    rows = w.shape[0] // E
    fmts = ["q8_0", "q6_k", "q5_k", "q4_k", "q3_k", "q2_k", "iq2_xxs", "iq3_s", "iq4_xs"] \
        if sys.argv[1] == "--expert" else [fmt]
    nok = 0
    for f in fmts:
        got = b""
        zero_experts = 0
        for e in range(E):
            if cz[e] <= 0:
                zero_experts += 1
            im_e = np.where(cz[e] > 0, ez[e] / max(cz[e], 1.0), 1.0).astype(np.float32)
            got += ggml.quantize_bytes(f, np.ascontiguousarray(w[e * rows:(e + 1) * rows]), im_e)
        same = got == ref_bytes
        ndiff = sum(a != b for a, b in zip(got, ref_bytes)) if not same else 0
        print(f"  {f} per-expert (zero-count experts={zero_experts}): "
              f"{'IDENTICAL' if same else f'DIFFERS ({ndiff}/{len(ref_bytes)} bytes)'}")
        nok += same
    print(f"EXPERT GATE {nok}/{len(fmts)}")
    sys.exit(0 if nok == len(fmts) else 1)
variants = [("no imatrix", None)]
if raw is not None:
    variants = [("raw sums", raw), ("sums/ncall", raw / ncall)] + variants
    if div_override:
        variants.insert(2, (f"sums/{div_override:.0f}", raw / div_override))
for label, im in variants:
    if im is None and fmt in ("iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq1_s", "iq1_m"):
        print(f"  {label}: skipped (required)")
        continue
    try:
        got = ggml.quantize_bytes(fmt, np.ascontiguousarray(w), im)
        same = got == ref_bytes
        ndiff = sum(a != b for a, b in zip(got, ref_bytes)) if not same else 0
        print(f"  {label}: {'IDENTICAL' if same else f'DIFFERS ({ndiff}/{len(ref_bytes)} bytes)'}")
    except Exception as e:
        print(f"  {label}: ERROR {e}")