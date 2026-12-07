"""`random_bits`: flip raw bits anywhere in the selected tensors, whatever their type.

The draw is uniform over every candidate bit of every selected tensor, so a tensor's share is
proportional to its size, like a real memory fault. This is the bit-picking of CDog's `archive/code-v1/code/lib/`,
kept as the default attack.
"""
from __future__ import annotations

import bisect
import random
from itertools import accumulate

from pydantic import BaseModel, ConfigDict, Field

from ..blocks import Attack, BitSpec
from ..registry import register


@register("attack", "random_bits")
class RandomBits(Attack):
    """Raw bit flips anywhere in the selected tensors, spread by tensor size."""

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")
        num_flips: int = Field(1, ge=0, description="How many distinct bits to flip (usually swept, e.g. [8, 64, 512]). "
                                                    "0 = none: a clean condition, e.g. for determinism checks")

    def choose(self, gmap, p: "RandomBits.Params", n: int, rng: random.Random) -> list[BitSpec]:
        cands = self.candidates(gmap)
        starts = list(accumulate((t.n_bytes * 8 for t in cands), initial=0))
        total = starts[-1]
        if n and total == 0:
            raise ValueError("the tensor selection has no eligible bits to flip")
        chosen = rng.sample(range(total), min(n, total))
        out = []
        for g in sorted(chosen):
            i = bisect.bisect_right(starts, g) - 1
            t = cands[i]
            byte_off, bib = divmod(g - starts[i], 8)
            out.append(BitSpec(t.name, t.data_offset + byte_off, bib, role=t.role, exercised=t.exercised))
        return out
