"""`decode_status`: did the flipped file decode, and what did it become (docs/at-rest/PLAN.md, D1 and D2)?

`where: stored` flips the stored bytes and decodes them. A decoder that refuses leaves the backend a file it
can't load, which the other measures record as `load_failed`; this measure says it was a refusal, so refusals are
counted instead of lost among broken loads. It also labels what changed in the decoded file: bytes and bits, the
region they are in (header, block scale, quant data, float tensor, the padding between tensors), how many
tensors, and the weight change by weight_delta's maths, the decoded changes taken as bit flips of the pristine
file. Under any other where (`file`), the decoded file is the flipped file, so the same labels come from the
flips themselves and the arms compare column for column.
"""
from __future__ import annotations

import numpy as np

from ..blocks import BitSpec, Measure
from ..gguf import regions
from ..registry import register
from .weight_delta import weight_delta

MAX_LABELLED = 1_000_000    # changed bytes labelled one by one; beyond that only their count is kept
EMPTY = {"decode_bytes_changed": None, "decode_bits_changed": None, "decode_class": None, "decode_header_bytes": None,
         "decode_scale_bytes": None, "decode_n_tensors": None, "decode_dw_rel": None, "decode_dw_max": None,
         "decode_n_w_changed": None}


def _from_bits(gmap, bits) -> dict:
    """What a plain flip of the file changes: each byte's bits XORed together (two flips of one bit cancel)."""
    mask: dict[int, int] = {}
    for b in bits:
        mask[b.byte_offset] = mask.get(b.byte_offset, 0) ^ (1 << b.bit_in_byte)
    pos = np.array(sorted(o for o, m in mask.items() if m), np.int64)
    raw = np.memmap(gmap.path, dtype=np.uint8, mode="r")
    try:
        old = np.array(raw[pos]) if len(pos) else np.zeros(0, np.uint8)
    finally:
        del raw
    new = old ^ np.array([mask[int(o)] for o in pos], np.uint8)
    return {"codec": "file", "status": "ok", "error": "", "positions": pos, "new": new, "old": old,
            "n_changed": len(pos), "length": None, "decode_s": None}


def label(gmap, d: dict) -> dict:
    """The columns for one decode record (where/stored.py `last_decode`, or `_from_bits`)."""
    cols = {"decode_codec": d["codec"], "decode_status": d["status"], "decode_error": d["error"] or None,
            "decode_s": d["decode_s"], "decode_length": d["length"] if d["status"] == "length_changed" else None,
            **EMPTY}
    if d["status"] == "refused":
        return cols
    cols["decode_bytes_changed"] = d["n_changed"]
    pos = d["positions"]
    if pos is None or len(pos) > MAX_LABELLED:
        return cols
    xor = d["old"] ^ d["new"]
    names, classes = regions.locate(gmap, pos)
    cols.update(decode_bits_changed=int(np.unpackbits(xor).sum()), decode_class=regions.field_class(classes),
                decode_header_bytes=classes.count(regions.HEADER), decode_scale_bytes=classes.count(regions.SCALE),
                decode_n_tensors=len({n for n in names if n}))
    flips = [BitSpec(name, int(off), k) for name, off, x in zip(names, pos.tolist(), xor.tolist()) if name
             for k in range(8) if x >> k & 1]
    dw = weight_delta(gmap, flips)
    cols.update(decode_dw_rel=dw["dw_rel"], decode_dw_max=dw["dw_max"], decode_n_w_changed=dw["n_w_changed"])
    return cols


@register("measure", "decode_status")
class DecodeStatus(Measure):
    """Whether the flipped file decoded (ok), was refused, or changed length; and what changed in it."""

    def run(self, backend, ctx, p) -> dict:
        if ctx.clean is None:   # the clean reference, shared by every arm: the pristine file, nothing decoded
            return label(ctx.gmap, {"codec": None, "status": "ok", "error": "", "positions": np.zeros(0, np.int64),
                                    "new": np.zeros(0, np.uint8), "old": np.zeros(0, np.uint8), "n_changed": 0,
                                    "length": None, "decode_s": None})
        d = getattr(ctx.session, "last_decode", None)
        return label(ctx.gmap, d if d is not None else _from_bits(ctx.gmap, ctx.bits))

    def estimate_s(self, p, model, threads):
        return 0.0
