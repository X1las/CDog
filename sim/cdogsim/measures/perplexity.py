"""`perplexity`: the model's perplexity on a fixed text, with no clean reference needed (sim v1 C7).

`kld` already reports the same number as `ppl_q`; use this one when only perplexity is wanted.
"""
from __future__ import annotations

from ..blocks import Measure
from ..registry import register
from . import dataset, dataset_findings, score_s
from .kld import TextParams


@register("measure", "perplexity")
class Perplexity(Measure):
    """Perplexity on a fixed text (llama-perplexity)."""
    needs = frozenset({"perplexity"})
    Params = TextParams

    def run(self, backend, ctx, p: TextParams) -> dict:
        r = backend.perplexity(dataset(p.text), ctx=p.ctx, chunks=p.chunks)
        return {"ppl": r.get("ppl"), "ppl_status": r["status"], "ppl_wall_s": round(r["wall_s"], 3),
                "ppl_error": r.get("error", "")}

    def estimate_s(self, p, model, threads):
        return score_s(model, threads, p.ctx * p.chunks)

    @classmethod
    def check(cls, cc, p):
        return dataset_findings(p.text)
