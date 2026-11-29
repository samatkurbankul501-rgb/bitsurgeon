"""Write stock-format imatrix.gguf: <name>.in_sum2 [ncounts, ne0] F32 + <name>.counts [ncounts] F32.

Dense tensors: ncounts=1, counts=n_tok. Stacked MoE experts: ncounts=E, per-expert routed counts.
Raw sums are stored; common/imatrix-loader divides by counts (quantize.cpp semantics).
"""
import json
import sys
from pathlib import Path

import numpy as np

from _paths import BS
sys.path.insert(0, str(BS / "llama.cpp" / "gguf-py"))
from gguf import GGUFWriter  # noqa: E402

run_dir = Path(sys.argv[1])
out_path = Path(sys.argv[2])
meta = json.loads((run_dir / "run_meta.json").read_text())
n_tok = meta["loss_tokens"]
z = np.load(run_dir / "imatrix.npz")
ez = np.load(run_dir / "exp_imatrix.npz") if (run_dir / "exp_imatrix.npz").exists() else None
cz = np.load(run_dir / "exp_counts.npz") if (run_dir / "exp_counts.npz").exists() else None

w = GGUFWriter(str(out_path), arch="imatrix")
w.add_uint32("imatrix.chunk_count", max(1, n_tok // 512))
w.add_uint32("imatrix.chunk_size", 512)
w.add_array("imatrix.datasets", ["bitsurgeon-stream"])
n = 0
for name in sorted(z.files):
    sums = z[name].astype(np.float32).reshape(1, -1)
    w.add_tensor(f"{name}.in_sum2", sums)
    w.add_tensor(f"{name}.counts", np.array([n_tok], dtype=np.float32).reshape(1, 1))
    n += 1
if ez is not None:
    for name in sorted(ez.files):
        sums = ez[name].astype(np.float32)
        cnt = cz[name].astype(np.float32).reshape(1, -1)
        w.add_tensor(f"{name}.in_sum2", sums)
        w.add_tensor(f"{name}.counts", cnt)
        n += 1
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"wrote {out_path}: {n} entries ({0 if ez is None else len(ez.files)} per-expert)")