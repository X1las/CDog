"""`weight_delta`: how much the flips changed the weights, without running the model (sim v1 C12, 02 §3.6).

Every block a flip touches (one element for F32/F16) is dequantised before and after with gguf-py, all flips
in it applied together. Over those blocks: `dw_l2` = ‖Δw‖₂, `dw_rel` = dw_l2 / ‖w‖₂, `dw_max` = max |Δw|, and
`n_w_changed` = weights whose value changed (NaN to NaN counts as unchanged). A non-finite Δw gives inf.
For one flip in one Q4_K block these are sim v1's numbers. They predicted v1's damage: 0 % of flips above the
noise floor at dw_rel <= 1, 97 % at dw_rel >= 1e4. `dw_skipped` counts flips in tensor types gguf-py can't
dequantise.
"""
from __future__ import annotations

import math
from collections import defaultdict

import gguf
import numpy as np

from ..blocks import Measure
from ..registry import register


NONE = {"dw_l2": 0.0, "dw_rel": 0.0, "dw_max": 0.0, "n_w_changed": 0}


def weight_delta(gmap, bits) -> dict:
    if not bits:
        return {**NONE, "dw_skipped": 0}
    by_tensor: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for b in bits:
        t = gmap[b.tensor]
        type_size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[t.qtype]][1]
        rel = b.byte_offset - t.data_offset
        by_tensor[b.tensor][rel // type_size].append((rel % type_size, b.bit_in_byte))

    raw = np.memmap(gmap.path, dtype=np.uint8, mode="r")
    w0s, w1s, skipped = [], [], 0
    try:
        for name, blocks in by_tensor.items():
            t = gmap[name]
            qtype = gguf.GGMLQuantizationType[t.qtype]
            type_size = gguf.GGML_QUANT_SIZES[qtype][1]
            idx = sorted(blocks)
            starts = t.data_offset + np.array(idx) * type_size
            clean = np.stack([np.array(raw[s:s + type_size]) for s in starts])
            flipped = clean.copy()
            for row, i in enumerate(idx):
                for byte, bit in blocks[i]:
                    flipped[row, byte] ^= np.uint8(1 << bit)
            try:
                with np.errstate(all="ignore"):   # a flipped scale may be inf or NaN: that is the point
                    w0s.append(gguf.quants.dequantize(clean, qtype).astype(np.float64).ravel())
                    w1s.append(gguf.quants.dequantize(flipped, qtype).astype(np.float64).ravel())
            except NotImplementedError:
                skipped += sum(len(v) for v in blocks.values())
    finally:
        del raw
    if not w0s:   # every flip was in a type gguf-py can't read: unknown, not zero
        return {**dict.fromkeys(NONE), "dw_skipped": skipped}
    w0, w1 = np.concatenate(w0s), np.concatenate(w1s)
    with np.errstate(all="ignore"):
        dw = w1 - w0
        same = (w1 == w0) | (np.isnan(w1) & np.isnan(w0))
        finite = bool(np.isfinite(dw).all())
        l2 = float(np.sqrt(np.sum(dw ** 2))) if finite else math.inf
        norm = float(np.linalg.norm(w0))
        rel = l2 / norm if norm else (0.0 if l2 == 0 else math.inf)
        return {"dw_l2": l2, "dw_rel": rel, "dw_max": float(np.max(np.abs(dw))) if finite else math.inf,
                "n_w_changed": int((~same).sum()), "dw_skipped": skipped}


@register("measure", "weight_delta")
class WeightDelta(Measure):
    """Size of the weight change the flips caused, computed from the file without running the model."""

    def run(self, backend, ctx, p) -> dict:
        return weight_delta(ctx.gmap, ctx.bits)

    def estimate_s(self, p, model, threads):
        return 0.0
