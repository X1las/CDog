"""`float_field`: flip the sign / exponent / mantissa bits of F32 or F16 elements (01 C2).

Only float tensors are candidates; a quantized tensor is never picked. Like `random_bits`, the draw is
uniform over every candidate bit of the selected float tensors (spread by size, B3). On the team model
this reaches almost nothing (its weights are ~99.8 % Q8_0), which is the point of comparing it with a
real targeted attack on the quantized scales (01 §4.2, B5).
"""
from __future__ import annotations

import bisect
import random
from itertools import accumulate
from typing import Iterable

from pydantic import BaseModel, ConfigDict, Field

from ..blocks import Attack, BitSpec, CheckContext, Finding
from ..registry import register

# (lo, hi) are LSB-based, end-exclusive, per IEEE-754 (01 C2).
LAYOUT = {
    "F32": {"bytes": 4, "sign": (31, 32), "exponent": (23, 31), "mantissa": (0, 23)},
    "F16": {"bytes": 2, "sign": (15, 16), "exponent": (10, 15), "mantissa": (0, 10)},
}


def _candidate_bits(t, field: str) -> int:
    lo, hi = LAYOUT[t.qtype][field]
    return (t.n_bytes // LAYOUT[t.qtype]["bytes"]) * (hi - lo)


@register("attack", "float_field")
class FloatField(Attack):
    """Sign / exponent / mantissa bit flips in the F32 and F16 tensors of the selection."""

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")
        field: str = Field("exponent", description="sign, exponent or mantissa")
        num_flips: int = Field(1, ge=1, description="How many distinct bits to flip")

    def _floats(self, gmap):
        return [t for t in self.candidates(gmap) if t.qtype in LAYOUT]

    def choose(self, gmap, p: "FloatField.Params", n: int, rng: random.Random) -> list[BitSpec]:
        cands = self._floats(gmap)
        starts = list(accumulate((_candidate_bits(t, p.field) for t in cands), initial=0))
        total = starts[-1]
        chosen = rng.sample(range(total), min(n, total))
        out = []
        for g in sorted(chosen):
            i = bisect.bisect_right(starts, g) - 1
            t = cands[i]
            lo, hi = LAYOUT[t.qtype][p.field]
            elem, bit_in_field = divmod(g - starts[i], hi - lo)
            byte_in_elem, bib = divmod(lo + bit_in_field, 8)
            byte_off = elem * LAYOUT[t.qtype]["bytes"] + byte_in_elem
            out.append(BitSpec(t.name, t.data_offset + byte_off, bib, field=p.field, bit=lo + bit_in_field,
                               role=t.role, exercised=t.exercised))
        return out

    @classmethod
    def check(cls, cc: CheckContext, p) -> Iterable[Finding]:
        if cc.gmap is None:
            return
        spec = cc.resolved.sim.attack
        if p.field not in ("sign", "exponent", "mantissa"):
            yield Finding("refuse", f"field {p.field!r} is not sign, exponent or mantissa")
        floats = [t for t in cls().for_spec(spec).candidates(cc.gmap) if t.qtype in LAYOUT]
        if not floats:
            yield Finding("refuse", "the selection has no F32/F16 tensors to flip "
                                    "(float_field never touches quantized tensors)")
