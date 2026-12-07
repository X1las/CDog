"""`target_search`: the inverse test. Instead of asking how much a flip breaks the model, search for
flip(s) that make it give a specific, chosen answer - e.g. "bagel" to "What is the capital of France?"
(CDog's `archive/code-v1/code/lib/target_experiment.py` and `runtime_target_experiment.py`, unified: the search itself
doesn't care whether `attack.where` is `file` or `live`, only how often it must reload the backend to see
a candidate's effect).

One condition is one full search, driven entirely by existing blocks:
  - the simulation's own `attack` draws each candidate's bits (so any attack - `random_bits`,
    `block_field`, `float_field` - can be the search's move, and its own `tensors`/`exercised_only`
    restrict where it may look);
  - `measures:` must list a search-driver measure first (one with `drives_search = True`, such as
    `target_logprob` or `command_swap`; checked below): it scores how close the candidate's answer is to
    the target, and says whether it actually got there (`found`). Its `status_column` names the column
    whose value `ok` marks a usable candidate (`target_logprob_status`, `status`, ...): only a usable
    candidate can be kept. Any measures after it run
    once, on the winning state, before it is undone - a collateral-damage check (e.g. `prompt_bank`: does
    it still answer everything else?), using whichever measures the simulation already asked for.

Each step draws `--candidates` (guided) or 1 (random) independent candidates from the *current* state:
  1. `attack.choose()` draws bits with the condition's own `ctx.rng` (so the search is reproducible,
     like every other condition);
  2. `where.apply(bits)` writes them (`file`: into the scratch copy; `live`: into the backend's memory);
  3. `where: file` must reload the backend to see the new file bytes - `-lm none` only reads them once,
     at process start - so it restarts before every candidate. `where: live` never does, except after a
     crash (below): this is the entire reason a live search is far cheaper per candidate;
  4. `target_logprob` scores the candidate;
  5. if it is not the step's best (`guided`) or not usable (`random`), `where.restore(bits)` undoes it
     immediately, so the next candidate starts from the same state. `guided` keeps only the best
     candidate of the step - reapplied once more, for real, after every candidate has been tried - if it
     beats the step's starting score; `random` keeps every usable one, however bad.
`patience` (`guided` only): after that many steps with no improving candidate, every flip accepted so
far is undone and the search starts over from the clean model - a stuck trajectory doesn't just run out
the budget sitting still.

`where: live` only: a crash (the backend's pid changes, or a flip/undo can no longer reach it -
`ProcessGone`) throws away whatever was accepted so far (it only ever existed in that process's RAM) and
forces a fresh, known-clean reload before the next candidate. A target answer produced by the very
request that triggers the crash still counts as found; `winner_live` says whether a live process is still
around afterwards for the collateral-damage measures to run against (e.g. for `cdogsim run`'s per-row
`status`, or manual inspection, when it ends the condition still running - `where: file` always restores
its scratch copy, `where: live`'s backend is left running only until the next condition reloads it).
A live tensor that cannot be located is a skipped candidate, not a process crash. Collateral measures
disable automatic respawn and stop as soon as the winning process changes or exits.

The row: `found`, `score` (the winning/last score), `steps_used`, `flips_total`, `resets` (how many times
progress was thrown away, live crash or patience), `n_tensors`, plus whatever the collateral measures
added. The manifest (`manifests/<sample_key>.jsonl.gz`) lists every flip accepted into the final state,
with the step it was accepted on - there's no single corrupted file/process state to snapshot otherwise,
as there is for `flip_measure_restore`'s one-shot conditions.
"""
from __future__ import annotations

import math
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..blocks import Finding, MeasureContext, Method, RunContext
from ..methods.flip_measure_restore import manifest, measure_all
from ..notify import fmt_minutes
from ..registry import register
from ..where.live import ProcessGone, TensorNotLocated
from .flip_measure_restore import reference

NO_SIGNAL = -math.inf
MAX_CONSECUTIVE_LIVE_RESETS = 3


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid")
    strategy: Literal["guided", "random"] = Field(
        "guided", description="guided = hill-climb, keeping only a step's best improving candidate; "
        "random = accept every usable candidate blindly, however bad (the luck baseline)")
    max_steps: int = Field(20, ge=0, description="Search steps, each drawing `candidates` flip(s) with the "
                                                 "configured attack; 0 = no limit, run until found or stopped")
    candidates: int = Field(8, ge=1, description="guided only: candidates tried per step, each independently "
                                                 "drawn from the step's starting state")
    patience: int = Field(10, ge=0, description="guided only: after this many consecutive steps with no "
                                                "improving candidate, undo every accepted flip and start over "
                                                "from the clean model; 0 = never reset")
    notify_every: int = Field(10, ge=0, description="send a Discord progress ping every this many steps when a "
                                                    "webhook is set (CDOG_DISCORD_WEBHOOK); start, found and finish "
                                                    "pings fire regardless; 0 = no periodic progress ping")


def _score(cols: dict) -> float:
    s = cols.get("score")
    return s if isinstance(s, (int, float)) and not math.isnan(s) else NO_SIGNAL


def _check_live_pid(backend, expected_pid: int) -> None:
    if backend.pid() != expected_pid:
        raise ProcessGone("the backend restarted or exited during collateral measurement")


@register("method", "target_search")
class TargetSearch(Method):
    """Search for bit-flip(s) that make the model give a chosen answer, instead of measuring how much
    flips break it (see the module docstring)."""
    Params = Params
    live_aware = True

    def run(self, ctx: RunContext, p: Params):
        rc, backend, session = ctx.resolved, ctx.backend, ctx.session
        sm, a = rc.measures[0], rc.attack
        status_column = sm.cls.status_column
        live = type(session).live
        guided = p.strategy == "guided"
        n_candidates = p.candidates if guided else 1
        clean = reference(ctx)

        current_score = _score(clean)
        result = {"strategy": p.strategy, "found": bool(clean.get("found")), "score": current_score,
                 "steps_used": 0, "flips_total": 0, "resets": 0, "winner_live": False}
        accepted: list = []            # every patch entry ever accepted, for one final undo
        inflight: list | None = None   # a candidate's patch between apply() and its restore/accept
        accepted_bits: list[tuple[int, object]] = []   # (step, BitSpec), for the manifest
        accepted_patches: list[tuple[int, list, list]] = []
        resets_without_usable = 0

        if result["found"] or ctx.condition.get("baseline"):
            # found already, or a `baseline_every` row: nothing to search, just the clean reference's columns
            yield result
            return

        def reload_backend() -> None:
            """A fresh, known load. `where: live` must also force the actual spawn (the server starts
            lazily, on its first request) - otherwise `backend.pid()` would still be `None` and the very
            next candidate's pid check would wrongly read as a crash."""
            backend.start(session.path)
            if live:
                backend.generate(sm.params.prompt, max_tokens=1)

        def forget_and_reload(*, live_crash: bool = False) -> None:
            """A live crash, or a patience reset: whatever was accepted (or was leading, mid-step) is gone
            (live) or undone (file); either way the next candidate starts from a known-clean, responsive
            backend, comparing against the clean score again."""
            nonlocal current_score, accepted, accepted_bits, accepted_patches, best, inflight
            nonlocal resets_without_usable
            current_score, accepted, accepted_bits, accepted_patches, best, inflight = (
                _score(clean), [], [], [], None, None)
            result["score"] = current_score
            result["resets"] += 1
            if live_crash:
                resets_without_usable += 1
                if resets_without_usable >= MAX_CONSECUTIVE_LIVE_RESETS:
                    raise RuntimeError(f"target_search aborted after {resets_without_usable} consecutive live "
                                       "resets without a usable candidate")
            reload_backend()

        def should_stop() -> bool:
            if ctx.deadline is not None and time.monotonic() >= ctx.deadline:
                if ctx.stop is not None:
                    ctx.stop.set()
                return True
            return ctx.stop is not None and ctx.stop.is_set()

        step = 0
        stalled = 0
        best = None
        cfg0, threads0 = backend.cfg, backend.threads   # this condition's swept backend settings, as flip_measure_restore
        backend.cfg, backend.threads = rc.backend.params, rc.backend.params.threads or threads0
        notify = ctx.notify if (ctx.notify and ctx.notify.enabled) else None
        clean_score = _score(clean)
        max_label = p.max_steps if p.max_steps > 0 else "∞"   # ∞ when there is no step limit
        t_loop0 = time.time()
        try:
            reload_backend()   # one fresh, known load before the search begins
            while p.max_steps <= 0 or step < p.max_steps:
                if should_stop():
                    result["status"] = "stopped"
                    break
                step += 1
                best = None   # (bits, patch, score): the step's best candidate so far
                for c in range(n_candidates):
                    if should_stop():
                        break
                    bits = a.cls().for_spec(rc.sim.attack).choose(ctx.gmap, a.params, getattr(a.params, "num_flips", 1), ctx.rng)
                    pid_before = backend.pid() if live else None
                    try:
                        patch = session.apply(bits)
                    except TensorNotLocated:
                        continue
                    except ProcessGone:
                        forget_and_reload(live_crash=live)
                        continue
                    inflight = patch
                    if not live:
                        backend.start(session.path)   # file: must reload to see the new bytes
                    mc = MeasureContext(ctx.condition, clean, {"step": step, "candidate": c}, ctx.files, ctx.cache, bits, ctx.gmap)
                    cols = sm.cls().run(backend, mc, sm.params)
                    if live and backend.pid() != pid_before:   # the request itself crashed the backend
                        if cols.get("found"):   # still caused it, even though the process is already gone
                            result.update(found=True, score=_score(cols), winner_live=False)
                            accepted_bits.append((step, bits))
                            accepted_patches.append((step, bits, patch))
                            inflight = None
                            break
                        forget_and_reload(live_crash=True)   # not found: recover and keep searching
                        continue
                    if cols.get(status_column) == "ok":
                        resets_without_usable = 0
                    if cols.get("found"):
                        result.update(found=True, score=_score(cols), winner_live=live)
                        accepted.extend(patch)
                        accepted_bits.append((step, bits))
                        accepted_patches.append((step, bits, patch))
                        inflight = None
                        best = None
                        break
                    usable = cols.get(status_column) == "ok"
                    score = _score(cols)
                    better = (guided and usable and score > current_score) or (not guided and usable)
                    if usable and better and (best is None or score > best[2]):
                        best = (bits, patch, score)
                    try:
                        session.restore(patch)
                        inflight = None
                    except ProcessGone:
                        forget_and_reload(live_crash=live)
                        continue

                result["steps_used"] = step
                result["flips_total"] = sum(len(bits) for _, bits in accepted_bits)
                if result["found"]:
                    if notify:
                        notify.send(f"🚨 CDog — {rc.name}: FLIP FOUND at step {step}/{max_label} · "
                                    f"score {result['score']:.3f} · {result['flips_total']} flip(s) · "
                                    f"run continues (collateral check) then stops")
                    break
                if should_stop():
                    result["status"] = "stopped"
                    break
                if best is not None:
                    bits, _, score = best
                    try:
                        patch = session.apply(bits)   # reapply the step's winner, for real this time
                    except TensorNotLocated:
                        stalled += 1
                        continue
                    except ProcessGone:
                        forget_and_reload(live_crash=live)
                        stalled = 0
                        continue
                    accepted.extend(patch)
                    accepted_bits.append((step, bits))
                    accepted_patches.append((step, bits, patch))
                    current_score = result["score"] = score
                    stalled = 0
                else:
                    stalled += 1
                    if guided and p.patience and stalled >= p.patience and accepted:
                        try:
                            session.restore(accepted)
                        except ProcessGone:
                            pass   # forget_and_reload() below still leaves everything clean either way
                        forget_and_reload()
                result["flips_total"] = sum(len(bits) for _, bits in accepted_bits)

                if notify and p.notify_every and step % p.notify_every == 0 and not result["found"]:
                    eta = ""
                    if p.max_steps > 0:
                        remaining = (p.max_steps - step) * (time.time() - t_loop0) / step
                        eta = f" · ETA {fmt_minutes(remaining)}"
                    notify.send(f"⏳ CDog — {rc.name} · step {step}/{max_label} · "
                                f"best score {current_score:.3f} (clean {clean_score:.3f}) · "
                                f"{result['flips_total']} flips · found: no{eta}")

            if result["found"] and (not live or result["winner_live"]):
                # the winning state is still there (file: the scratch copy; live: the running process) -
                # run every OTHER configured measure on it once, before undoing it, for "what else broke"
                flat_bits = [b for _, bits in accepted_bits for b in bits]
                respawn0 = backend.prevent_respawn
                backend.prevent_respawn = live
                try:
                    pid_winner = backend.pid() if live else None
                    if live and pid_winner is None:
                        result["winner_live"] = False
                    else:
                        check_pid = None if not live else lambda: _check_live_pid(backend, pid_winner)
                        result.update(measure_all(ctx, ctx.condition, clean, {}, flat_bits,
                                                  measures=rc.measures[1:], after_measure=check_pid))
                except ProcessGone:
                    result["winner_live"] = False
                finally:
                    backend.prevent_respawn = respawn0
        finally:
            # leave the model clean, found or not (or even on an unexpected error), for whatever runs
            # next in this worker's lane - the same guarantee flip_measure_restore gives
            for undo in (inflight, accepted):   # the in-flight candidate sits on top of what was accepted
                if undo:
                    try:
                        session.restore(undo)
                    except ProcessGone:
                        pass   # live: already gone; the next condition's own backend.start() reloads fresh anyway
            if not live:
                backend.stop()
            backend.cfg, backend.threads = cfg0, threads0

        if accepted_bits:
            records = [{"step": s, **record} for s, bits, patch in accepted_patches
                       for record in manifest(bits, patch)]
            ctx.files.save_manifest(ctx.condition["sample_key"], records)
            result["n_tensors"] = len({b.tensor for _, bits in accepted_bits for b in bits})
        yield result

    def estimate_factor(self, p: Params) -> float:
        """`max_steps: 0` (no limit) has no honest estimate; 50 is a clearly-arbitrary placeholder so
        `check` still gives a number instead of silently guessing low. `check`'s cost model applies this
        factor to every configured measure, including any collateral ones after `target_logprob` - those
        actually run once, not once per candidate, so the estimate overcounts them. Safe (it is already
        documented as an upper bound), just loose when a collateral measure's own cost is large."""
        return (p.max_steps or 50) * (p.candidates if p.strategy == "guided" else 1)

    @classmethod
    def check(cls, cc, p):
        ms = cc.resolved.measures
        if not ms or not getattr(ms[0].cls, "drives_search", False):
            yield Finding("refuse", "target_search needs a search-driver measure listed first (one with "
                                    "drives_search = True, e.g. target_logprob or command_swap): it returns the "
                                    "score and found columns this method drives on; any measures after it run "
                                    "once, on the winning state, as a collateral-damage check")
        elif not getattr(ms[0].cls, "status_column", None):
            yield Finding("refuse", f"{ms[0].name} drives the search but declares no status_column: target_search "
                                    "can't tell a usable candidate from a failed one, so it would never keep any")
