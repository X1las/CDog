"""One flipped-model evaluation = the unit of work of EXP-0 (smoke) and EXP-1 (every sample).

    clean reference (once)  ->  flip a bit in a scratch copy  ->  PPL/KL vs clean  ->  [generation if the model moved]  ->  restore
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from . import metrics as M
from .flip import ScratchModel
from .paths import DATA, SIM, model_path

SCRATCH = SIM / "scratch"
# Generation (3-4 s) is only run when the model visibly moved. Any non-trivial weight change already re-rolls the int8 activation
# rounding and gives mean KLD up to ~6e-3 (the "null-perturbation floor", exp0_harness/results/noise_floor.json), so the trigger sits
# ~3x above that. A 1-in-AUDIT sample of the sub-threshold models is generated anyway to check the trigger never hides gibberish.
DEFAULT_GEN_KLD = 0.02


@dataclass
class EvalConfig:
    model_key: str = "main"
    ctx: int = 512
    chunks: int = 1
    threads: int = 6
    text_file: Path = DATA / "eval_wiki.txt"
    gen_prompt: str = M.DEFAULT_PROMPT
    gen_tokens: int = 48
    gen_kld_threshold: float = DEFAULT_GEN_KLD
    timeout: float = 600

    @property
    def model(self) -> Path:
        return model_path(self.model_key)

    @property
    def tag(self) -> str:
        return f"{self.model_key}_c{self.ctx}x{self.chunks}"

    @property
    def base_kld(self) -> Path:
        return SCRATCH / f"clean_{self.tag}.kld"

    @property
    def reference_json(self) -> Path:
        return SCRATCH / f"clean_{self.tag}.json"


def ensure_clean_reference(cfg: EvalConfig) -> dict:
    """Clean-model logits file (for KL) + clean generation text. Cached in sim/scratch/."""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    if cfg.base_kld.exists() and cfg.reference_json.exists():
        return json.loads(cfg.reference_json.read_text(encoding="utf-8"))
    r = M.make_clean_logits(cfg.model, cfg.text_file, cfg.base_kld, cfg.ctx, cfg.chunks, cfg.threads, cfg.timeout)
    if r["rc"] != 0 or not cfg.base_kld.exists():
        raise RuntimeError(f"clean reference failed: {r['out_tail']}")
    gen = M.generate(cfg.model, cfg.gen_prompt, cfg.gen_tokens, cfg.threads)
    ref = dict(ppl=r["ppl"], gen_text=gen["text"], gen_prompt=cfg.gen_prompt, gen_tokens=cfg.gen_tokens)
    cfg.reference_json.write_text(json.dumps(ref, indent=2), encoding="utf-8")
    return ref


def eval_flip(cfg: EvalConfig, ref: dict, sm: ScratchModel, abs_offset: int, bit_in_byte: int, audit: bool = False) -> dict:
    """Flip, measure, restore (always). Returns a flat dict ready for a CSV row."""
    old, new = sm.flip(abs_offset, bit_in_byte)
    try:
        r = M.ppl_kl(sm.dst, cfg.text_file, cfg.base_kld, cfg.ctx, cfg.chunks, cfg.threads, cfg.timeout)
        r.update(byte_old=old, byte_new=new, gen_run=False, gibberish=math.nan, diverges=math.nan, common_prefix=-1, gen_text="", why="", wall_gen=0.0)
        moved = r["status"] == "nonfinite" or (r["status"] == "ok" and r["mean_kld"] > cfg.gen_kld_threshold)
        r["audit"] = bool(audit and not moved)
        if moved or audit:
            if r["status"] in ("ok", "nonfinite"):
                g = M.generate(sm.dst, cfg.gen_prompt, cfg.gen_tokens, cfg.threads, cfg.timeout)
                fl = M.fluency(g["text"], ref["gen_text"]) if g["rc"] == 0 else dict(gibberish=True, why="gen_failed", diverges=True, common_prefix=0)
                r.update(gen_run=True, gibberish=float(fl["gibberish"]), diverges=float(fl["diverges"]), common_prefix=fl["common_prefix"],
                         gen_text=g["text"][:200].replace("\n", "\\n"), why=fl["why"], wall_gen=g["wall"])
        elif r["status"] == "ok":
            # not generated: recorded as unmeasured (NaN) - analysis must not read this as "fluent"
            r.update(why="gen_not_run_below_trigger")
        return r
    finally:
        sm.restore()
