"""What a byte of a GGUF file is: header, the padding between tensors, a block scale, quant data, or a float.

A flip of the stored file (`where: stored`) can land anywhere, so its effect is labelled after decoding, from
the byte offsets that changed (docs/at-rest/PLAN.md, decision D1). A scale byte rescales a whole block of
weights; a quant byte changes one or two. The scale bytes follow ggml-common.h; the same table is in
scripts/at_rest_mechanism.py, which measured step 1 with it.
"""
from __future__ import annotations

import gguf
import numpy as np

from .map import GGUFMap

HEADER, GAP, SCALE, QUANT, FLOAT = "header", "gap", "scale", "quant", "float"
PRECEDENCE = (HEADER, SCALE, QUANT, FLOAT, GAP)   # a change's class: the first of these it touched

# Bytes of one block that scale many weights; every other byte of the block is quant data.
SCALE_BYTES = {
    "Q4_0": range(0, 2), "Q5_0": range(0, 2), "Q8_0": range(0, 2),          # d
    "Q4_1": range(0, 4), "Q5_1": range(0, 4),                               # d, m
    "Q4_K": range(0, 16), "Q5_K": range(0, 16),                             # d, dmin, scales[12] (scales and mins)
    "Q6_K": range(192, 210),                                                # scales int8[16] @192, d @208
}
FLOATS = {"F32", "F16", "BF16"}


def type_size(qtype: str) -> int:
    return gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[qtype]][1]


def locate(gmap: GGUFMap, offsets: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """For each file offset: the name of the tensor holding it ('' = none) and its class. A tensor type with
    no scale table (none of our models has one) is all `quant`."""
    offsets = np.asarray(offsets, np.int64)
    ts = sorted(gmap.tensors, key=lambda t: t.data_offset)
    starts = np.array([t.data_offset for t in ts], np.int64)
    ends = starts + np.array([t.n_bytes for t in ts], np.int64)
    i = np.searchsorted(starts, offsets, side="right") - 1
    inside = (i >= 0) & (offsets < ends[np.maximum(i, 0)])
    first = starts.min() if len(starts) else 0
    classes, index = [], np.where(inside, i, -1)
    for off, k in zip(offsets.tolist(), index.tolist()):
        if k < 0:
            classes.append(HEADER if off < first else GAP)
            continue
        t = ts[k]
        if t.qtype in FLOATS:
            classes.append(FLOAT)
        else:
            byte = (off - t.data_offset) % type_size(t.qtype)
            classes.append(SCALE if byte in SCALE_BYTES.get(t.qtype, ()) else QUANT)
    names = [ts[k].name if k >= 0 else "" for k in index.tolist()]
    return np.array(names, dtype=object), classes


def field_class(classes: list[str]) -> str:
    """The one label of a change: the first class in PRECEDENCE it touched, `none` for no change."""
    return next((c for c in PRECEDENCE if c in classes), "none")
