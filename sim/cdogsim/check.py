"""`cdogsim check`: will this simulation run on this machine size? Runs nothing.

Refuses (exit 1) when a name or parameter is wrong, the model can't load, the backend can't do what
a measure needs, or the model doesn't fit the profile's RAM or the work folder's disk. Warns when the
runtime flags lose `-lm none`/`--no-repack`, or the profile is smoke-only. Each block can add its own
refusals (blocks.Block.check), e.g. block_field on a model with no blocks of that type.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from . import config, sweep
from .blocks import CheckContext, Finding
from .gguf import GGUFMap
from .simulation import Resolved, SimulationError, load

GiB = 2**30
SWAP_GB = 2.0          # vm/provision.sh adds a 2 GB swap file when the box has none
OS_GB = 0.3


@dataclass
class Report:
    resolved: Resolved | None
    profile: config.Profile | None = None
    rows: list[dict] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    ram_gb: float | None = None
    estimate_s: float | None = None

    @property
    def ok(self) -> bool:
        return not any(f.level == "refuse" for f in self.findings)

    def add(self, level: str, text: str) -> None:
        if not any(f.text == text for f in self.findings):
            self.findings.append(Finding(level, text))


VOCAB_IF_UNKNOWN = 250_000   # a little above the largest registered vocabulary (qwen3.5: 248,320)


def ram_need_gb(model: config.Model, n_vocab: int | None, needs: set[str], workers: int,
                tokens: int = sweep.EVAL_TOKENS) -> tuple[float, str]:
    """Peak RAM of a run in GiB, per worker, plus 0.3 for the OS. Measured on b11516:
    llama-perplexity peaks while it saves the clean logits, at the model plus twice the logits of the scored text
    (2 x tokens x n_vocab x 4 B, with tokens = ctx x chunks; measured at 512) plus 0.1; llama-server (ctx 2048, a
    220-token answer) at the model plus 0.3; llama-perplexity --hellaswag at the model plus the logits of about
    2,700 tokens plus 0.1. Scaling the logits by every chunk may overestimate a text of many chunks: the safe side."""
    size = model.size / GiB
    vocab = n_vocab or VOCAB_IF_UNKNOWN
    peaks = {"model file": size}
    if "generate" in needs:
        peaks["llama-server"] = size + 0.3
    if "perplexity" in needs:
        peaks["llama-perplexity"] = size + 2 * tokens * vocab * 4 / GiB + 0.1
    if "hellaswag" in needs:
        peaks["llama-perplexity --hellaswag"] = size + 2700 * vocab * 4 / GiB + 0.1
    kind, per = max(peaks.items(), key=lambda kv: kv[1])
    total = per * workers + OS_GB
    rule = f"{kind} peak {per:.2f} GB x {workers} worker(s) + {OS_GB} GB OS"
    if kind == "llama-perplexity":
        rule += f"; the logits of {tokens:,} tokens (ctx x chunks)"
    if kind.startswith("llama-perplexity") and not n_vocab:
        rule += f"; vocabulary assumed {VOCAB_IF_UNKNOWN:,} until the model is fetched"
    return total, rule


def disk_need_gb(model: config.Model, n_vocab: int | None, needs: set[str], workers: int,
                 tokens: int = sweep.EVAL_TOKENS) -> float:
    """Work-folder disk of a file-flip run: one scratch copy of the model per worker, the clean logits file if a
    measure scores perplexity, and 0.1 GiB. The logits file is tokens x n_vocab bytes (half the tokens are scored,
    at 2 B each; measured at 512 tokens: 77.5 MB for Qwen2.5, 126.6 MB for qwen3.5)."""
    logits = tokens * (n_vocab or VOCAB_IF_UNKNOWN) if "perplexity" in needs else 0
    return (workers * model.size + logits) / GiB + 0.1


def scored_tokens(resolved: list[Resolved]) -> int:
    """The longest text a `kld` or `perplexity` measure scores (ctx x chunks) in any condition; 512 if none does."""
    return max((m.params.ctx * m.params.chunks for r in resolved for m in r.measures if m.name in ("kld", "perplexity")),
               default=sweep.EVAL_TOKENS)


def _free_gb(path: Path) -> float:
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free / GiB


def check(name_or_path: str | Path, sets: list[str] | None, profile_name: str) -> Report:
    try:
        r = load(name_or_path, sets)
    except SimulationError as e:
        rep = Report(None)
        for p in e.problems:
            rep.add("refuse", p)
        return rep
    rep = Report(r)
    try:
        rep.profile = p = config.load_profile(profile_name)
    except ValueError as e:
        rep.add("refuse", str(e))
        return rep
    path = config.model_path(r.sim.model)
    gmap = GGUFMap.load(path) if path.exists() else None
    try:
        rep.rows = sweep.expand(r, gmap, sweep.seen_rows(r, gmap))
    except sweep.SweepError as e:
        rep.add("refuse", str(e))
    variants = {}   # each distinct attack + measures setting the plan uses (arms differ), for block checks below
    resolved_conditions = []
    factors = {}    # condition -> how many times its method costs one plain condition (arms differ)
    for row in {row["condition"]: row for row in rep.rows}.values():
        try:
            rc = r.for_condition(row)
        except SimulationError as e:
            for msg in e.problems:
                rep.add("refuse", f"sweep {row['condition']}: {msg}")
        else:
            resolved_conditions.append(rc)
            variants.setdefault(repr([(b.name, b.params) for b in [rc.attack, *rc.measures]]), rc)
            factors[row["condition"]] = rc.method.cls().estimate_factor(rc.method.params)

    if not r.model.loads:
        rep.add("refuse", f"model {r.sim.model}: the pinned llama.cpp can't load it (`loads: false` in models.yaml)")
    if gmap is None:
        rep.add("warn", f"model {r.sim.model} is not fetched yet: `cdogsim fetch {r.sim.model}`")

    backend_caps = r.backend.cls.capabilities
    needs: set[str] = set()
    for rc in resolved_conditions or [r]:
        variant_needs = set()
        for m in rc.measures:
            variant_needs |= m.cls.needs
            if missing := m.cls.needs - backend_caps:
                rep.add("refuse", f"measure {m.name} needs {', '.join(sorted(missing))}, "
                                  f"which backend {rc.backend.name} can't do")
        needs |= variant_needs
        if rc.where.live and (blind := variant_needs & {"perplexity", "hellaswag"}):
            rep.add("refuse", f"where: live flips the running llama-server, but a measure needing "
                              f"{', '.join(sorted(blind))} runs a separate llama-perplexity process on the "
                              "unflipped file, so it would measure a clean model: use measures that only generate")
        if rc.where.live and not rc.method.cls.live_aware:
            rep.add("refuse", f"where: live is incompatible with method {rc.method.name}: it must manage "
                              "the running process without reloading it; use live_before_after or target_search")
    flags = r.backend.params.flags
    no_repack = "--no-repack" in flags
    if r.where.live and ("pid" not in backend_caps or not no_repack):
        rep.add("refuse", f"where: {r.sim.attack.where} flips the running process: it needs a backend with a pid "
                          "and --no-repack, or RAM offsets are wrong")
    if not any(a == "-lm" and b == "none" for a, b in zip(flags, flags[1:])):
        rep.add("warn", "backend flags lack `-lm none`: every committed result was measured without mmap")
    if not no_repack:
        rep.add("warn", "backend flags lack `--no-repack`: the in-RAM layout differs from the file")

    tokens = scored_tokens([r, *variants.values()])   # a sweep may vary ctx or chunks
    rep.ram_gb, rule = ram_need_gb(r.model, gmap.n_vocab if gmap else None, needs, p.workers, tokens)
    msg = f"needs ~{rep.ram_gb:.1f} GB of RAM ({rule}); profile {profile_name} has {p.vm_ram_gb:g} GB"
    if rep.ram_gb <= p.vm_ram_gb:
        rep.add("info", msg)
    elif p.smoke_only and rep.ram_gb <= p.vm_ram_gb + SWAP_GB:
        rep.add("warn", msg + ": it will swap, so it is slow (smoke runs only)")
    else:
        rep.add("refuse", msg + ". Use a bigger --profile, fewer workers, or a smaller model")
    if not r.where.live:
        disk = disk_need_gb(r.model, gmap.n_vocab if gmap else None, needs, p.workers, tokens)
        if r.method.name == "encrypted_flip_compare":
            disk += 2 * p.workers * r.model.size / GiB
        free = _free_gb(config.home())
        if disk > free:
            extra = "plus one ciphertext and one decrypted model per worker" if r.method.name == "encrypted_flip_compare" else "plus the clean logits"
            rep.add("refuse", f"needs ~{disk:.1f} GB of disk in {config.home()} (one scratch copy per worker, "
                              f"{extra}), {free:.1f} GB free")
    if p.smoke_only:
        rep.add("warn", f"profile {profile_name} is smoke-only: results are labelled smoke-only")

    cc = CheckContext(r, p, gmap)
    # the attack and measures are checked as each condition will run them (an arm may change the attack)
    checks = [(cc, b) for b in [r.backend, r.method]] + [
        (CheckContext(rc, p, gmap), b) for rc in (variants.values() or [r]) for b in [rc.attack, *rc.measures]]
    for c, b in checks:
        for f in b.cls.check(c, b.params):
            rep.add(f.level, f"{b.name}: {f.text}")
    for f in r.where.check(cc, None):
        rep.add(f.level, f"where {r.sim.attack.where}: {f.text}")

    per = [m.cls().estimate_s(m.params, r.model, p.threads) for m in r.measures]
    if per and None not in per:
        factor = (sum(factors.get(row["condition"], 1.0) for row in rep.rows) / len(rep.rows)
                  if rep.rows and factors else r.method.cls().estimate_factor(r.method.params))
        rep.estimate_s = sum(per) * factor * (len(rep.rows) / p.workers + 1)   # + the clean reference, measured first
    return rep
