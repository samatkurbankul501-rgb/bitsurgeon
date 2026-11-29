"""ctypes bridge to libggml: byte-identical quantization via ggml_quantize_chunk.

Only two stable C functions are used (ggml.h); everything else goes through stock
llama.cpp binaries. This is the ABI-stable seam identified in the audit.
"""
import ctypes as C
from pathlib import Path

import numpy as np

# ggml_type ids (ggml.h) — mirror of src/quant.rs
GGML_TYPE = {
    "f32": 0, "f16": 1, "q4_0": 2, "q4_1": 3, "q5_0": 6, "q5_1": 7, "q8_0": 8,
    "q2_k": 10, "q3_k": 11, "q4_k": 12, "q5_k": 13, "q6_k": 14,
    "iq2_xxs": 16, "iq2_xs": 17, "iq3_xxs": 18, "iq1_s": 19, "iq4_nl": 20,
    "iq3_s": 21, "iq2_s": 22, "iq4_xs": 23, "iq1_m": 29, "bf16": 30,
}
NEEDS_IMATRIX = {"iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s"}


class Ggml:
    def __init__(self, lib_path: str):
        p = Path(lib_path)
        if not p.exists():
            raise FileNotFoundError(f"libggml not found: {p}")
        self.lib = C.CDLL(str(p))
        f = self.lib.ggml_quantize_chunk
        f.argtypes = [C.c_int, C.POINTER(C.c_float), C.c_void_p,
                      C.c_int64, C.c_int64, C.c_int64, C.POINTER(C.c_float)]
        f.restype = C.c_size_t
        ts = self.lib.ggml_type_size
        ts.argtypes = [C.c_int]; ts.restype = C.c_size_t
        bs = self.lib.ggml_blck_size
        bs.argtypes = [C.c_int]; bs.restype = C.c_int64
        self._type_size, self._blck_size = ts, bs
        self._deq: dict[str, object] = {}

    def _dequantizer(self, name: str):
        # ggml 1.0 dropped ggml_dequantize_row from the public header, but the exact
        # per-type stock kernels remain exported symbols in libggml-base.
        if name not in self._deq:
            sym = "dequantize_row_" + (name[:-1] + "K" if name.endswith("_k") else name)
            fn = getattr(self.lib, sym)
            fn.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.c_int64]
            fn.restype = None
            self._deq[name] = fn
        return self._deq[name]

    def type_size(self, name: str) -> int:
        return int(self._type_size(GGML_TYPE[name]))

    def blck_size(self, name: str) -> int:
        return int(self._blck_size(GGML_TYPE[name]))

    def quantize_bytes(self, name: str, w: np.ndarray, imatrix: np.ndarray | None) -> bytes:
        """Raw quantized block bytes, exactly as stock kernels write them."""
        assert w.dtype == np.float32 and w.flags["C_CONTIGUOUS"]
        nrows, ne0 = w.shape
        bs = self.blck_size(name)
        if ne0 % bs != 0:
            raise ValueError(f"{name}: ne0={ne0} not divisible by block {bs}")
        if name in NEEDS_IMATRIX and imatrix is None:
            raise ValueError(f"{name} requires an importance matrix")
        nbytes = nrows * ne0 // bs * self.type_size(name)
        dst = np.empty(nbytes, dtype=np.uint8)
        im = np.ascontiguousarray(imatrix, dtype=np.float32) if imatrix is not None else None
        if im is not None and (im.ndim != 1 or im.shape[0] != ne0):
            raise ValueError(f"imatrix shape {im.shape} != ({ne0},)")
        written = self.lib.ggml_quantize_chunk(
            GGML_TYPE[name], w.ctypes.data_as(C.POINTER(C.c_float)),
            dst.ctypes.data_as(C.c_void_p), 0, nrows, ne0,
            im.ctypes.data_as(C.POINTER(C.c_float)) if im is not None else None)
        if written != nbytes:
            raise RuntimeError(f"ggml_quantize_chunk wrote {written}, expected {nbytes}")
        return dst.tobytes()

    def quantize(self, name: str, w: np.ndarray, imatrix: np.ndarray | None) -> np.ndarray:
        """w: contiguous float32 [nrows, ne0]. Returns dequantized float32, same shape.

        Quantizes with the exact stock kernels (imatrix required for I-quants < 4bpw),
        then dequantizes so the caller can measure weighted error.
        """
        assert w.dtype == np.float32 and w.flags["C_CONTIGUOUS"]
        nrows, ne0 = w.shape
        bs = self.blck_size(name)
        if ne0 % bs != 0:
            raise ValueError(f"{name}: ne0={ne0} not divisible by block {bs}")
        if name in NEEDS_IMATRIX and imatrix is None:
            raise ValueError(f"{name} requires an importance matrix")
        nbytes = nrows * ne0 // bs * self.type_size(name)
        dst = np.empty(nbytes, dtype=np.uint8)
        im = None
        if imatrix is not None:
            im = np.ascontiguousarray(imatrix, dtype=np.float32)
            if im.ndim != 1 or im.shape[0] != ne0:
                raise ValueError(f"imatrix shape {im.shape} != ({ne0},)")
        written = self.lib.ggml_quantize_chunk(
            GGML_TYPE[name],
            w.ctypes.data_as(C.POINTER(C.c_float)),
            dst.ctypes.data_as(C.c_void_p),
            0, nrows, ne0,
            im.ctypes.data_as(C.POINTER(C.c_float)) if im is not None else None,
        )
        if written != nbytes:
            raise RuntimeError(f"ggml_quantize_chunk wrote {written}, expected {nbytes}")
        out = np.empty(nrows * ne0, dtype=np.float32)
        self._dequantizer(name)(
            dst.ctypes.data_as(C.c_void_p),
            out.ctypes.data_as(C.POINTER(C.c_float)),
            nrows * ne0,
        )
        return out.reshape(nrows, ne0)