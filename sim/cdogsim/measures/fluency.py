"""`fluency`: does the model still write sensible text? One greedy continuation of a fixed prompt, scored with
sim v1's gibberish heuristic, kept exactly (02 §3.5), and compared with the clean model's text. Plus CDog's
distinct-word ratio (01 C24).

sim v1 generated only when the cheap KLD said the model moved, plus a fixed 1-in-6 audit of the rest (02 C11).
`only_if_kld_above` and `audit_every` do the same (03 §5, E5). A condition where it doesn't run gets empty
columns and a `why` that starts with `not_run`: never a pass.
"""
from __future__ import annotations

import math
import zlib

from pydantic import BaseModel, ConfigDict, Field

from ..blocks import Finding, Measure
from ..registry import register
from . import gen_s, load_s, read_reference, reference_file, write_reference
from .prompt_bank import distinct_word_ratio

V1_PROMPT = "Question: Why is the sky blue?\nAnswer:"
_OK_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \n'\".,;:!?()-%/$&")
COLUMNS = ["gen_run", "audit", "gibberish", "why", "diverges", "common_prefix", "distinct_word_ratio",
           "gen_text", "gen_status", "gen_wall_s"]


def gibberish(text: str, clean_text: str | None = None) -> dict:
    """sim v1's `metrics.fluency`, unchanged. gibberish = any of:
      - fewer than 3 words (and > 20 characters), or an empty answer
      - longest whitespace-free run > 30 characters
      - > 15 % non-ASCII characters
      - > 25 % characters outside letters, digits, space and common punctuation
      - zlib compression ratio < 0.30 on >= 80 characters (degenerate repetition)
    """
    t = text.strip()
    n = len(t)
    words = t.split()
    if n == 0:
        return dict(gibberish=True, why="empty", n_chars=0, zlib_ratio=math.nan, max_word_len=0, non_ascii=math.nan,
                    symbol_ratio=math.nan, diverges=clean_text is not None and t != clean_text.strip(), common_prefix=0)
    max_word = max((len(w) for w in words), default=0)
    non_ascii = sum(ord(c) > 127 for c in t) / n
    symbol = sum(c not in _OK_CHARS for c in t) / n
    zr = len(zlib.compress(t.encode("utf-8", "replace"))) / max(1, len(t.encode("utf-8", "replace")))
    why = []
    if len(words) < 3 and n > 20:
        why.append("few_words")
    if max_word > 30:
        why.append("long_run")
    if non_ascii > 0.15:
        why.append("non_ascii")
    if symbol > 0.25:
        why.append("symbols")
    if n >= 80 and zr < 0.30:
        why.append("repetition")
    out = dict(gibberish=bool(why), why="+".join(why), n_chars=n, zlib_ratio=zr, max_word_len=max_word,
               non_ascii=non_ascii, symbol_ratio=symbol)
    if clean_text is not None:
        c = clean_text.strip()
        k = 0
        while k < min(len(c), len(t)) and c[k] == t[k]:
            k += 1
        out.update(diverges=t != c, common_prefix=k)
    return out


def _not_run(why: str) -> dict:
    return {**dict.fromkeys(COLUMNS), "gen_run": False, "audit": False, "why": why}


@register("measure", "fluency")
class Fluency(Measure):
    """Greedy text from a fixed prompt, scored with sim v1's gibberish heuristic against the clean model's text."""
    needs = frozenset({"generate"})

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")
        prompt: str = Field(V1_PROMPT, description="The prompt to continue (sim v1's)")
        max_tokens: int = Field(48, ge=1, description="Tokens generated (sim v1: 48)")
        chat: bool = Field(False, description="false = continue the prompt as plain text, as sim v1 did; "
                                              "true = ask it as a question through the chat template")
        only_if_kld_above: float | None = Field(None, description="Run only when `kld` found mean KLD above this "
                                                "(sim v1: 0.02) or a non-finite result. Needs `kld` listed first")
        audit_every: int = Field(0, ge=0, description="With only_if_kld_above: still run for 1 in N of the "
                                                      "conditions below it (sim v1: 6), picked from the sample key")

    def run(self, backend, ctx, p: "Fluency.Params") -> dict:
        ref = reference_file(ctx, "fluency", p.prompt, p.max_tokens, p.chat)
        audit = False
        if ctx.clean is not None and p.only_if_kld_above is not None:
            status, kld = ctx.columns.get("kld_status"), ctx.columns.get("mean_kld")
            moved = status == "nonfinite" or (status == "ok" and kld > p.only_if_kld_above)
            if not moved:
                if status != "ok":      # timeout, crash, load_failed: no model to generate with (v1 too)
                    return _not_run(f"not_run: kld_{status}")
                key = str(ctx.condition.get("sample_key", ""))
                audit = bool(p.audit_every) and zlib.crc32(key.encode()) % p.audit_every == 0
                if not audit:
                    return _not_run("not_run: below_kld_trigger")

        g = backend.generate(p.prompt, p.max_tokens, chat=p.chat)
        if ctx.clean is None:   # the clean model: its text is what later conditions are compared with
            if g.status != "ok":
                raise RuntimeError(f"the clean model failed to generate: {g.status} {g.error}")
            write_reference(ref, {"text": g.text})
        clean_text = read_reference(ref, "fluency")["text"]
        if g.status == "ok":
            f = gibberish(g.text, clean_text)
        else:                   # v1: a failed generation counts as gibberish
            f = dict(gibberish=True, why=f"gen_{g.status}", diverges=True, common_prefix=0)
        return {"gen_run": True, "audit": audit, "gibberish": f["gibberish"], "why": f["why"],
                "diverges": f["diverges"], "common_prefix": f["common_prefix"],
                "distinct_word_ratio": distinct_word_ratio(g.text), "gen_text": g.text[:200].replace("\n", "\\n"),
                "gen_status": g.status, "gen_wall_s": round(g.wall_s, 3)}

    def estimate_s(self, p, model, threads):
        """As if every condition generated (the trigger isn't known in advance), plus the model load."""
        return load_s(model) + gen_s(model, threads, p.max_tokens)

    @classmethod
    def check(cls, cc, p):
        if p.only_if_kld_above is not None:
            names = [m.name for m in cc.resolved.measures]
            if "kld" not in names[:names.index("fluency")]:
                yield Finding("refuse", "only_if_kld_above reads kld's result: list `kld` before `fluency` in measures")
        elif p.audit_every:
            yield Finding("warn", "audit_every does nothing without only_if_kld_above")
