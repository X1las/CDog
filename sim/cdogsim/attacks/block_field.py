"""`block_field`: flip one field+bit inside a quantized block (sim v1 C2, B5).

Two block types: Q4_K (`d`, `dmin`, `scales`, `mins`, `quants`) and Q8_0 (`d`, `quants`). The addressing
is `gguf.offsets`. This is the attack that carries sim v1's EXP-1 (which Q4_K field/bit does damage) and
the real targeted arm of the CDog experiment (the fp16 scale `d` of the team model's Q8_0 blocks, B5).

Two ways to use it:
  * grid    `field` and `bit` are fixed (often swept); `choose` draws `num_flips` blocks across the
            selected tensors of the chosen quant type, like a size-proportional random fault.
  * sampled the `design: sampled` sweep has already drawn the exact (tensor, block, field, bit, coords)
            and set them as parameters; `choose` returns that one flip. (sweep.py builds those draws.)
"""
from __future__ import annotations

import bisect
import random
from itertools import accumulate
from typing import Iterable

from pydantic import BaseModel, ConfigDict, Field

from ..blocks import Attack, BitSpec, CheckContext, Finding
from ..gguf import offsets
from ..registry import register


def resolve_qtype(qtype_param: str | None, fields_used: Iterable[str], cand_tensors) -> str | None:
    """The one quant type the attack flips: the explicit `qtype`, or the only present type that has every
    field used. None means ambiguous or absent (the caller refuses with a message)."""
    present = {t.qtype for t in cand_tensors if t.qtype in offsets.SPECS}
    fields_used = [f for f in fields_used if f]
    if qtype_param:
        return qtype_param if qtype_param in present else None
    fit = {q for q in present if all(f in offsets.SPECS[q]["fields"] for f in fields_used)}
    return next(iter(fit)) if len(fit) == 1 else None


@register("attack", "block_field")
class BlockField(Attack):
    """One field+bit inside a Q4_K or Q8_0 block."""

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")
        field: str = Field("d", description="Q4_K: d, dmin, scales, mins, quants · Q8_0: d, quants")
        bit: int | None = Field(None, description="Bit within the field (grid mode needs it; sampled sets it)")
        qtype: str | None = Field(None, description="Q4_K or Q8_0; inferred when only one fits the field")
        num_flips: int = Field(1, ge=1, description="Blocks to flip in grid mode (ignored when a sampled draw sets `tensor`)")
        # Exact coordinates, set by a `design: sampled` sweep. Leave unset in a hand-written grid simulation.
        tensor: str | None = Field(None, description="Set by the sampler: the exact tensor to flip")
        block: int | None = Field(None, description="Set by the sampler: the block index in that tensor")
        j: int | None = Field(None, description="Set by the sampler: sub-block 0..7 (scales/mins)")
        qs_byte: int | None = Field(None, description="Set by the sampler: quant index in the block (quants)")
        qs_hi: int | None = Field(None, description="Set by the sampler: nibble 0/1 (Q4_K quants)")

    def _spec(self, qtype, field, bit, block, coords, t) -> BitSpec:
        fs = offsets.FlipSpec(qtype, field, bit, **coords)
        rel, bib = offsets.tensor_relative_offset(block, fs)
        return BitSpec(t.name, t.data_offset + rel, bib, field=field, bit=bit, block=block,
                       coords={k: v for k, v in coords.items()} or None, role=t.role, exercised=t.exercised)

    def choose(self, gmap, p: "BlockField.Params", n: int, rng: random.Random) -> list[BitSpec]:
        cands = self.candidates(gmap)
        qtype = resolve_qtype(p.qtype, [p.field], cands)
        if qtype is None:
            raise ValueError(f"block_field: can't tell which quant type to flip for field {p.field!r}; set `qtype`")

        if p.tensor is not None:                         # a sampled draw: the one exact flip
            coords = {k: v for k, v in (("j", p.j), ("qs_byte", p.qs_byte), ("qs_hi", p.qs_hi)) if v is not None}
            return [self._spec(qtype, p.field, p.bit, p.block, coords, gmap[p.tensor])]

        if p.bit is None:
            raise ValueError("block_field grid mode needs a `bit` (e.g. attack.bit: 14, or sweep attack.bit)")
        tensors = [t for t in cands if t.qtype == qtype]
        starts = list(accumulate((t.n_blocks for t in tensors), initial=0))
        total = starts[-1]
        out = []
        for g in sorted(rng.sample(range(total), min(n, total))):
            i = bisect.bisect_right(starts, g) - 1
            t = tensors[i]
            coords = offsets.random_coords(qtype, p.field, rng)
            out.append(self._spec(qtype, p.field, p.bit, g - starts[i], coords, t))
        return out

    @classmethod
    def check(cls, cc: CheckContext, p: "BlockField.Params") -> Iterable[Finding]:
        if cc.gmap is None:
            return
        spec = cc.resolved.sim.attack
        cands = cls().for_spec(spec).candidates(cc.gmap)
        present = sorted({t.qtype for t in cands if t.qtype in offsets.SPECS and t.n_blocks})
        if p.qtype:
            if p.qtype not in offsets.SPECS:
                yield Finding("refuse", f"unknown quant type {p.qtype!r}; block_field handles {', '.join(offsets.SPECS)}")
                return
            if p.qtype not in present:
                yield Finding("refuse", f"{p.qtype} on a selection with no {p.qtype} blocks "
                                        f"(present: {', '.join(present) or 'none'}; the team model is Q8_0, the q4km models Q4_K)")
                return
            qtype = p.qtype
        else:
            qtype = resolve_qtype(None, [p.field], cands)
            if qtype is None:
                yield Finding("refuse", f"can't pick a quant type for field {p.field!r} (the selection has: "
                                        f"{', '.join(present) or 'none'}); set `qtype`")
                return
        if p.field not in offsets.SPECS[qtype]["fields"]:
            yield Finding("refuse", f"{qtype} has no field {p.field!r}; fields: {', '.join(offsets.fields(qtype))}")
            return
        nbits = offsets.field_bits(qtype, p.field)
        if p.bit is not None and not 0 <= p.bit < nbits:
            yield Finding("refuse", f"{qtype} {p.field} bit {p.bit} is out of 0..{nbits - 1}")
        swept = "attack.bit" in cc.resolved.sim.sweep.axes
        if cc.resolved.sim.sweep.design == "grid" and p.tensor is None and p.bit is None and not swept:
            yield Finding("refuse", f"grid block_field needs a `bit` (field {p.field} has bits 0..{nbits - 1})")
