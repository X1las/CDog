"""`target_row`: a targeted bit-flip on the output projection tensor, aimed at one vocabulary token.

The inverse-test attack from OneFlip (references/2025-USENIX-OneFlip-Li.pdf), adapted to an LLM. The output
projection (the untied `output.weight` head, or `token_embd.weight` when the model ties the two, as
qwen3.5-0.8b does) holds one row of `n_embd` weights per vocabulary token, stored as consecutive quantized
blocks (Q8_0: 32 weights/block; Q4_K and Q6_K: 256/super-block). Flipping the top exponent bit (bit 14) of
a block's fp16 scale `d` multiplies that block's weights by 2**16 = 65536, so that token's logit
contribution from the block is multiplied by the same factor, at every generated position. `d` keeps the
sign, so one block whose clean contribution is positive is enough to make the token's logit dominate every
other token - the model then answers with that token whatever the prompt. This is the targeted analogue of
`block_field`'s size-proportional random flip of the same scale bit.

`choose` draws one random block from the target token's row (reproducible from the condition's rng).
`target_search`'s guided arm tries several blocks per step and keeps one that raises `target_logprob`'s
score - picking, in effect, a positive-contribution block in the row. `random` would keep any usable one.
"""
from __future__ import annotations

import random
from typing import Iterable

from pydantic import BaseModel, ConfigDict, Field

from ..blocks import Attack, BitSpec, CheckContext, Finding
from ..gguf import offsets
from ..registry import register

# Quantizations whose block scale this attack can amplify. Each stores the block
# scale as an fp16 field `d` (Q8_0: 32 weights/block; Q4_K and Q6_K: 256
# weights/super-block), so flipping an exponent bit of `d` multiplies that block's
# weights by the same factor. Q6_K is here because a Q4_K_M model keeps its
# `token_embd` in Q4_K but its untied `output.weight` head in Q6_K, and the head is
# the tensor this attack must hit. Other quantizations have no single fp16 block
# scale to flip this way.
SUPPORTED_QTYPES = ("Q8_0", "Q4_K", "Q6_K")


def _output_tensor(cands):
    """The tied output / embedding tensor among the selection (a real `output.weight` if present, else
    the tied `token_embd.weight`)."""
    for role in ("output", "token_embd"):
        hit = [t for t in cands if t.role == role]
        if hit:
            return hit[0]
    return None


@register("attack", "target_row")
class TargetRow(Attack):
    """One block scale/quant bit inside the chosen vocabulary token's row of the output tensor (a real
    `output.weight` head if present, else the tied `token_embd.weight`). Works on Q8_0 (32 weights/block),
    Q4_K and Q6_K (256 weights/super-block); each amplifies via the fp16 block scale `d`."""

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")
        token_id: int = Field(..., ge=0, description="Vocabulary row to amplify (the target token's id)")
        field: str = Field("d", description="Block field to flip: d (the fp16 block scale) or quants")
        bit: int = Field(14, ge=0, description="Bit within the field (d bit 14 = top exponent, x65536)")
        num_flips: int = Field(1, ge=1, description="Blocks flipped per candidate (1 is usually enough)")

    def choose(self, gmap, p: "TargetRow.Params", n: int, rng: random.Random) -> list[BitSpec]:
        t = _output_tensor(self.candidates(gmap))
        if t is None:
            raise ValueError("target_row: no output/token_embd tensor in the selection")
        if t.qtype not in SUPPORTED_QTYPES:
            raise ValueError(f"target_row: {t.name} is {t.qtype}, not one of {SUPPORTED_QTYPES}")
        per_row = t.shape[0] // t.block_size   # blocks in one token's row (ne0 / weights-per-block)
        lo = p.token_id * per_row
        if lo + per_row > t.n_blocks:
            raise ValueError(f"target_row: token_id {p.token_id} past {t.name}'s {t.n_blocks // per_row} rows")
        out = []
        for block in rng.sample(range(lo, lo + per_row), min(n, per_row)):
            coords = offsets.random_coords(t.qtype, p.field, rng)
            fs = offsets.FlipSpec(t.qtype, p.field, p.bit, **coords)
            rel, bib = offsets.tensor_relative_offset(block, fs)
            out.append(BitSpec(t.name, t.data_offset + rel, bib, field=p.field, bit=p.bit, block=block,
                               coords=coords or None, role=t.role, exercised=t.exercised))
        return out

    @classmethod
    def check(cls, cc: CheckContext, p: "TargetRow.Params") -> Iterable[Finding]:
        if cc.gmap is None:
            return
        t = _output_tensor(cls().for_spec(cc.resolved.sim.attack).candidates(cc.gmap))
        if t is None:
            yield Finding("refuse", "target_row: the selection has no output/token_embd tensor to flip")
            return
        if t.qtype not in SUPPORTED_QTYPES:
            yield Finding("refuse", f"target_row: {t.name} is {t.qtype}; this attack flips the fp16 block "
                                    f"scale of {', '.join(SUPPORTED_QTYPES)}")
            return
        if p.field not in offsets.SPECS[t.qtype]["fields"]:
            yield Finding("refuse", f"target_row: {t.qtype} has no field {p.field!r}; "
                                    f"fields: {', '.join(offsets.fields(t.qtype))}")
            return
        nbits = offsets.field_bits(t.qtype, p.field)
        if not 0 <= p.bit < nbits:
            yield Finding("refuse", f"target_row: {t.qtype} {p.field} bit {p.bit} out of 0..{nbits - 1}")
            return
        per_row = t.shape[0] // t.block_size
        nrows = t.n_blocks // per_row
        if not 0 <= p.token_id < nrows:
            yield Finding("refuse", f"target_row: token_id {p.token_id} out of 0..{nrows - 1} (n_vocab rows)")
