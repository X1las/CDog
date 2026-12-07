"""`prompt_bank`: ask a fixed bank of questions; an answer is correct if it passes the question's check.
The banks are `prompts/<bank>.yaml`: `short` (5 questions) and `long` (27), both from CDog's `archive/code-v1/code/`.

Each answer is also compared with the clean model's answer to the same question, so a flip that changes an
answer the clean model already got wrong still shows (`n_same_as_clean`). Every answer goes to
`answers.csv.gz`, one row per condition and question.
"""
from __future__ import annotations

import math
import re
from functools import cache
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from .. import config
from ..blocks import Finding, Measure
from ..registry import register
from . import gen_s, load_s, read_reference, reference_file, write_reference

PROMPTS = config.SIM_DIR / "prompts"


class Check(BaseModel):
    """How an answer is judged, as in CDog's archive/code-v1/code/lib/prompts.py (prompts/README.md)."""
    model_config = ConfigDict(extra="forbid")
    type: Literal["regex", "all_regex", "all_substring_groups"]
    pattern: str | None = None               # regex: it must match somewhere
    patterns: list[str] | None = None        # all_regex: every one must match
    groups: list[list[str]] | None = None    # all_substring_groups: each group needs one of its words (any case)
    ignorecase: bool = True

    def passes(self, answer: str) -> bool:
        flags = re.I if self.ignorecase else 0
        if self.type == "regex":
            return re.search(self.pattern, answer, flags) is not None
        if self.type == "all_regex":
            return all(re.search(p, answer, flags) for p in self.patterns)
        low = answer.lower()
        return all(any(alt.lower() in low for alt in group) for group in self.groups)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    text: str
    check: Check


@cache
def load_bank(name: str) -> tuple[Question, ...]:
    path = PROMPTS / f"{name}.yaml"
    if not path.exists():
        known = ", ".join(sorted(p.stem for p in PROMPTS.glob("*.yaml")))
        raise ValueError(f"no prompt bank {name!r}; in sim/prompts/: {known}")
    try:
        return tuple(TypeAdapter(list[Question]).validate_python(yaml.safe_load(path.read_text(encoding="utf-8"))))
    except (yaml.YAMLError, ValidationError) as e:
        raise ValueError(f"prompt bank {path.name}: {e}") from None


def distinct_word_ratio(text: str) -> float:
    """CDog's degeneration hint: unique words / words. Low = repetitive, looping output."""
    words = re.findall(r"\w+", text.lower())
    return round(len(set(words)) / len(words), 3) if words else 0.0


@register("measure", "prompt_bank")
class PromptBank(Measure):
    """Ask fixed questions; an answer is correct if it matches the question's check."""
    needs = frozenset({"generate"})

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")
        bank: str = Field("short", description="Question bank: sim/prompts/<bank>.yaml (short = CDog's 5, long = 27)")
        max_tokens: int = Field(220, ge=1, description="Tokens generated per answer at most (CDog: 220)")

    def run(self, backend, ctx, p: "PromptBank.Params") -> dict:
        questions = load_bank(p.bank)
        ref = reference_file(ctx, "prompt_bank", p.bank, p.max_tokens)
        answers = [backend.generate(q.text, p.max_tokens) for q in questions]
        if ctx.clean is None:   # the clean model: its answers are what later conditions are compared with
            if bad := [f"{q.id}: {a.status} {a.error}" for q, a in zip(questions, answers) if a.status != "ok"]:
                raise RuntimeError("the clean model failed to answer: " + "; ".join(bad))
            write_reference(ref, {q.id: a.text for q, a in zip(questions, answers)})
        clean = read_reference(ref, "prompt_bank")

        rows = []
        for q, a in zip(questions, answers):
            ok = a.status == "ok"
            rows.append({"sample_key": ctx.condition.get("sample_key"), "bank": p.bank, "prompt": q.id,
                         "correct": ok and q.check.passes(a.text), "same_as_clean": ok and a.text == clean.get(q.id),
                         "status": a.status, "n_tokens": a.n_tokens, "tokens_per_s": a.tokens_per_s,
                         "finish_reason": a.finish_reason, "distinct_word_ratio": distinct_word_ratio(a.text),
                         "answer": a.text, "error": a.error[:300]})
        ctx.files.append_table("answers", rows)
        speeds = [r["tokens_per_s"] for r in rows if r["status"] == "ok" and math.isfinite(r["tokens_per_s"])]
        return {"n_correct": sum(r["correct"] for r in rows), "n_total": len(rows),
                "n_same_as_clean": sum(r["same_as_clean"] for r in rows),
                "n_errors": sum(r["status"] != "ok" for r in rows),
                "mean_tokens_per_s": round(sum(speeds) / len(speeds), 2) if speeds else math.nan}

    def estimate_s(self, p, model, threads):
        """At most: every answer runs to max_tokens, as a broken model's often do."""
        try:
            n = len(load_bank(p.bank))
        except ValueError:
            return None
        return load_s(model) + n * gen_s(model, threads, p.max_tokens)

    @classmethod
    def check(cls, cc, p):
        try:
            load_bank(p.bank)
        except ValueError as e:
            yield Finding("refuse", str(e))
