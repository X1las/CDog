"""`kld`: how far the model's next-token predictions moved from the clean model's, on a fixed text (sim v1 C7).

The reference run saves the clean model's logits (`llama-perplexity --kl-divergence-base`); every condition is
then one llama-perplexity run against them. Columns keep sim v1's names: `mean_kld` (nats) and its spread,
`same_top_p` (% of tokens whose top-1 prediction is unchanged), `rms_dp`, perplexity `ppl_q` against the
clean `ppl_base`. `kld_status` is ok, timeout, load_failed, crash or nonfinite: a broken model is a result.
`lost_output` (llama.cpp printed nothing, three times; see `perplexity_status`) is missing data, not a result.

Clean against clean prints a mean KLD of about -1e-6, not 0 (llama.cpp's float sums round, 05a §4), so treat
|mean_kld| <= 1e-5 as zero.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ..blocks import Measure
from ..registry import register
from . import dataset, dataset_findings, reference_file, score_s

NUMBERS = ["mean_kld", "kld_se", "kld_median", "kld_p99", "max_kld", "same_top_p", "rms_dp", "mean_dp",
           "ppl_q", "ppl_base", "dppl", "ln_ppl_ratio"]


class TextParams(BaseModel):
    """The scored text: shared by `kld` and `perplexity`."""
    model_config = ConfigDict(extra="forbid")
    text: str = Field("wikitext_512", description="Dataset name in configs/datasets.yaml")
    ctx: int = Field(512, ge=16, description="Context length in tokens (sim v1: 512)")
    chunks: int = Field(1, ge=1, description="Chunks of `ctx` tokens to score (sim v1: 1, so the first 512 tokens)")


@register("measure", "kld")
class KLD(Measure):
    """KL divergence of the next-token distribution against the clean model, on a fixed text."""
    needs = frozenset({"perplexity"})
    Params = TextParams

    def run(self, backend, ctx, p: TextParams) -> dict:
        text = dataset(p.text)
        logits = reference_file(ctx, "kld", p.text, p.ctx, p.chunks, suffix=".logits")
        if ctx.clean is None:   # the clean model: save its logits, which every condition is compared with
            r = backend.perplexity(text, ctx=p.ctx, chunks=p.chunks, save_logits=logits)
            if r["status"] != "ok":
                logits.unlink(missing_ok=True)
                raise RuntimeError(f"the clean model failed to score {p.text}: {r['status']} {r.get('error', '')}")
            return {"kld_status": "ok", "ppl_q": r["ppl"], "ppl_base": r["ppl"], "kld_wall_s": round(r["wall_s"], 3)}
        if not logits.exists():
            raise RuntimeError(f"kld: no clean logits at {logits}; the method measures the clean model first")
        r = backend.perplexity(text, ctx=p.ctx, chunks=p.chunks, base_logits=logits)
        return {**{k: r.get(k) for k in NUMBERS}, "kld_status": r["status"], "kld_wall_s": round(r["wall_s"], 3),
                "kld_attempts": r.get("attempts", 1), "kld_error": r.get("error", "")}

    def estimate_s(self, p, model, threads):
        return score_s(model, threads, p.ctx * p.chunks)

    @classmethod
    def check(cls, cc, p):
        return dataset_findings(p.text)
