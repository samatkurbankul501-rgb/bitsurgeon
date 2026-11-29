"""Convert worker imatrix.npz -> legacy llama-imatrix .dat (accepted by common/imatrix-loader)."""
import json
import struct
import sys
from pathlib import Path

import numpy as np

run_dir = Path(sys.argv[1])
out_path = Path(sys.argv[2])
meta = json.loads((run_dir / "run_meta.json").read_text())
ncall = meta["loss_tokens"]
z = np.load(run_dir / "imatrix.npz")
names = sorted(z.files)
with open(out_path, "wb") as f:
    f.write(struct.pack("<i", len(names)))
    for name in names:
        vals = z[name].astype(np.float32)
        nb = name.encode()
        f.write(struct.pack("<i", len(nb)))
        f.write(nb)
        f.write(struct.pack("<ii", ncall, len(vals)))
        f.write(vals.tobytes())
print(f"wrote {out_path}: {len(names)} entries, ncall={ncall}")