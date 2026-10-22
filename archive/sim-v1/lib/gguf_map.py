"""Parse a GGUF into tensor address maps; helpers that turn (tensor, block, field, bit) into a file byte+bit.

Block layout (ggml-common.h @ pinned commit, static_assert sizeof == 144):
    off  0  d       fp16   super-block scale for the 6-bit scales
    off  2  dmin    fp16   super-block scale for the 6-bit mins
    off  4  scales  u8[12] eight 6-bit scales + eight 6-bit mins, packed (get_scale_min_k4)
    off 16  qs      u8[128] 256 x 4-bit quants
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .paths import use_pinned_gguf_py

use_pinned_gguf_py()
import gguf  # noqa: E402  (pinned copy)

BLOCK_BYTES = 144
BLOCK_WEIGHTS = 256
OFF_D, OFF_DMIN, OFF_SCALES, OFF_QS = 0, 2, 4, 16
Q4_K = gguf.GGMLQuantizationType.Q4_K

ATTN = {"attn_q", "attn_k", "attn_v", "attn_output"}
FFN = {"ffn_gate", "ffn_up", "ffn_down"}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    qtype: str          # e.g. "Q4_K", "Q6_K", "F32"
    shape: tuple        # ggml order (ne0, ne1, ...)
    n_bytes: int
    data_offset: int    # absolute file offset of first byte
    layer: int | None   # blk.N -> N
    role: str           # attn_q ... ffn_down | token_embd | output | other

    @property
    def n_blocks(self) -> int:
        return self.n_bytes // BLOCK_BYTES if self.qtype == "Q4_K" else 0

    @property
    def group(self) -> str:
        """attention | ffn | embedding | head | other"""
        if self.role in ATTN:
            return "attention"
        if self.role in FFN:
            return "ffn"
        return {"token_embd": "embedding", "output": "head"}.get(self.role, "other")


_blk = re.compile(r"^blk\.(\d+)\.(.+)\.weight$")


def classify(name: str) -> tuple[int | None, str]:
    m = _blk.match(name)
    if m:
        return int(m.group(1)), m.group(2)
    if name == "token_embd.weight":
        return None, "token_embd"
    if name == "output.weight":
        return None, "output"
    return None, "other"


def load_tensors(path) -> list[TensorInfo]:
    r = gguf.GGUFReader(str(path), "r")
    out = []
    try:
        for t in r.tensors:
            layer, role = classify(t.name)
            out.append(TensorInfo(t.name, t.tensor_type.name, tuple(int(x) for x in t.shape),
                                  int(t.n_bytes), int(t.data_offset), layer, role))
        n_layers = None
        for k, f in r.fields.items():
            if k.endswith(".block_count"):
                n_layers = int(f.contents())
        tie = not any(t.name == "output.weight" for t in out)
    finally:
        del r  # release the memmap (Windows keeps the file locked otherwise)
    load_tensors.meta = {"n_layers": n_layers, "tied_embeddings": tie}
    return out


def model_meta(path) -> dict:
    load_tensors(path)
    return dict(load_tensors.meta)


def q4k_tensors(path) -> list[TensorInfo]:
    return [t for t in load_tensors(path) if t.qtype == "Q4_K"]


def dequant_block(block_bytes) -> "np.ndarray":
    """256 float32 weights of one 144-byte Q4_K block (gguf-py reference dequantiser)."""
    import numpy as np
    b = np.asarray(block_bytes, dtype=np.uint8).reshape(1, BLOCK_BYTES)
    return gguf.quants.dequantize(b, Q4_K).reshape(BLOCK_WEIGHTS)
