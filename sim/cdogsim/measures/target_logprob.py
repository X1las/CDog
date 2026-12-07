"""`target_logprob`: the inverse test's continuous score - how close is the model's answer to saying a
specific, chosen word (not whether it already does)? Used by `methods/target_search.py` to judge many
candidate flips against a prompt and target it is given, e.g. "bagel" to "What is the capital of
France?" - see CDog's `archive/code-v1/code/lib/target_common.py`, which this ports.

Score = the best log-probability any of the first `window` generated positions gives to a token that
could begin `target` (its first few characters, case-insensitively) - 0 is certain, very negative is
nowhere close. When no such token is among a position's `top_logprobs` alternatives, that position's
worst-ranked alternative is used instead: an upper bound on the hidden token's log-probability, so there
is still a gradient to climb before the target becomes visible at all. This also means the score rewards
any flip that flattens the distribution, whether or not it moves towards the target - a heuristic, not a
guarantee. `found` (the actual answer contains `target`, whole word, case-insensitive) is what decides
success; `score` only drives the search between one candidate and the next.
"""
from __future__ import annotations

import math
import re

from pydantic import BaseModel, ConfigDict, Field

from ..blocks import Finding, Measure
from ..registry import register
from . import gen_s, load_s

MIN_PREFIX = 2   # a 1-character match (e.g. target "a") is too weak a signal to count as "could begin it"


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field("What is the capital of France? Answer in one short sentence.",
                        description="The question asked")
    target: str = Field("bagel", description="Word the answer must contain (whole word, case-insensitive) "
                                              "to count as found")
    window: int = Field(8, ge=1, description="Generated positions scored (the first ones matter most)")
    max_tokens: int = Field(32, ge=1, description="Tokens generated")
    top_logprobs: int = Field(20, ge=1, description="Alternatives requested per generated position")
    chat: bool = Field(True, description="Through the model's chat template (False: plain continuation of `prompt`)")


def found(target: str, text: str) -> bool:
    return re.search(rf"\b{re.escape(target)}\b", text, re.I) is not None


def score(logprobs: list[list[dict]], target: str, window: int) -> float:
    """-inf if there is nothing to score from (see the module docstring for what the number means)."""
    if not logprobs:
        return -math.inf
    want = target.lower()
    best = -math.inf
    for position in logprobs[:window]:
        if not position:
            continue
        hit = []
        for e in position:
            token = e["token"].strip().lower()
            if (len(token) >= min(MIN_PREFIX, len(want))
                    and (want.startswith(token) or token.startswith(want))):
                hit.append(e["logprob"])
        best = max(best, max(hit) if hit else min(e["logprob"] for e in position))
    return best


@register("measure", "target_logprob")
class TargetLogprob(Measure):
    """How close the model's answer is to a chosen target word, as a continuous score."""
    needs = frozenset({"generate", "logprob"})
    drives_search = True
    status_column = "target_logprob_status"
    Params = Params

    def run(self, backend, ctx, p: Params) -> dict:
        g = backend.generate(p.prompt, p.max_tokens, chat=p.chat, logprobs=True, top_logprobs=p.top_logprobs)
        s = score(g.logprobs, p.target, p.window) if g.status == "ok" else -math.inf
        row = {"sample_key": ctx.condition.get("sample_key"), "step": ctx.columns.get("step"),
              "candidate": ctx.columns.get("candidate"), "prompt": p.prompt, "target": p.target,
              "status": g.status, "score": s, "found": g.status == "ok" and found(p.target, g.text),
              "n_tokens": g.n_tokens, "response": g.text, "error": g.error[:300]}
        ctx.files.append_table("target_logprob", [row])
        return {"score": s, "found": row["found"], "target_logprob_status": g.status}

    def estimate_s(self, p, model, threads):
        return load_s(model) + gen_s(model, threads, p.max_tokens)

    @classmethod
    def check(cls, cc, p):
        if not p.target.strip() or re.search(r"\s", p.target):
            yield Finding("refuse", f"target_logprob: target {p.target!r} must be one non-empty word (whole-word match)")
