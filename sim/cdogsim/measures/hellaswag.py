"""`hellaswag`: common-sense accuracy on the first N HellaSwag tasks (`llama-perplexity --hellaswag`, sim v1 C10).

The tasks are llama.cpp's fixed shuffle of the validation set, so the same N gives the same tasks every time.
At N = 100 the standard error is about 5 points; sim v1's clean 1.5B model scored 63 %, and chance is 25 %.
It is slow (about a second per task natively, about 4 s in the `standard` VM with 2 workers), so v1 ran it on a
few chosen flips only, not on every condition, and it has its own `timeout_s` instead of the backend's (P6: 100
tasks never fit in the backend's 300 s). A clean model that doesn't finish is an error, not a reference.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ..blocks import Measure
from ..registry import register
from . import dataset, dataset_findings, score_s

DATASET = "hellaswag"
TOKENS_PER_TASK = 4 * 50   # four endings of about 50 tokens each, for the cost estimate


@register("measure", "hellaswag")
class HellaSwag(Measure):
    """Accuracy on the first N HellaSwag tasks."""
    needs = frozenset({"perplexity", "hellaswag"})   # `hellaswag` also sizes check's RAM rule: it peaks higher

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")
        tasks: int = Field(100, ge=1, description="Tasks scored (sim v1: 100)")
        timeout_s: float = Field(1800, gt=0, description="Seconds before one run counts as `timeout` "
                                 "(replaces the backend's timeout_s, which is sized for one short text)")

    def run(self, backend, ctx, p: "HellaSwag.Params") -> dict:
        r = backend.perplexity(dataset(DATASET), hellaswag_tasks=p.tasks, timeout_s=p.timeout_s)
        if ctx.clean is None and r["status"] != "ok":
            raise RuntimeError(f"the clean model failed HellaSwag: {r['status']} {r.get('error', '')}")
        return {"hellaswag_acc": r.get("acc"), "hellaswag_n": r.get("n"), "hellaswag_status": r["status"],
                "hellaswag_wall_s": round(r["wall_s"], 3), "hellaswag_error": r.get("error", "")}

    def estimate_s(self, p, model, threads):
        return score_s(model, threads, p.tasks * TOKENS_PER_TASK)

    @classmethod
    def check(cls, cc, p):
        return dataset_findings(DATASET)
