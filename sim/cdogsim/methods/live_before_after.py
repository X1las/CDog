"""`live_before_after`: compare the SAME already-running process's measures immediately before and after
a live flip, and again once it is undone - showing it recovers without a reload. Ports CDog's
`archive/code-v1/code/lib/runtime_experiment.py`'s control/before/during/after harness to `where: live`, with two
simplifications:
  - "control" (a separately-reloaded clean run, repeated every round to show host drift) is dropped: the
    framework already does this generically (`sweep.baseline_every`), against the one shared clean
    reference every condition is compared with, not just this method's own conditions.
  - "during" (racing requests against an attack subprocess still writing, to catch a torn read) doesn't
    translate: a live flip here is a handful of synchronous in-process `/proc/<pid>/mem` writes, already
    done - not "in progress" - by the time any measure could run. "restored" takes its place instead,
    showing `where: live`'s actual advantage over `file`: no reload needed to recover.

Requires `attack.where: live`. Runs every configured measure, in order, three times on the one already-
running process - `before` the flip, `after` it, and `restored` (once it is undone) - columns prefixed
accordingly (`before_n_correct`, `after_n_correct`, `restored_n_correct`, ...). A crash at any point (the
backend's pid changes, or a flip/undo can no longer reach it - `ProcessGone`) is recorded as `crashed`;
the remaining phase(s) are skipped rather than measured against a different, respawned process.
"""
from __future__ import annotations

from ..blocks import Finding, MeasureContext, Method, NoParams, RunContext
from ..registry import register
from ..where.live import ProcessGone

PHASES = ("before", "after", "restored")


def _measure_all(ctx: RunContext, bits, phase: str) -> dict:
    """Every configured measure, in order, each seeing the columns the ones before it in this phase
    returned - the same rule `flip_measure_restore` uses - with its columns prefixed by the phase."""
    out = {}
    for m in ctx.resolved.measures:
        mc = MeasureContext(ctx.condition, None, dict(out), ctx.files, ctx.cache, bits, ctx.gmap)
        out.update(m.cls().run(ctx.backend, mc, m.params))
    return {f"{phase}_{k}": v for k, v in out.items()}


@register("method", "live_before_after")
class LiveBeforeAfter(Method):
    """Measure an already-running process before, after and once restored from, a live flip (see the
    module docstring)."""
    Params = NoParams

    def run(self, ctx: RunContext, p):
        backend, rc = ctx.backend, ctx.resolved
        cfg0, threads0 = backend.cfg, backend.threads   # this condition's swept backend settings, as flip_measure_restore
        backend.cfg, backend.threads = rc.backend.params, rc.backend.params.threads or threads0
        try:
            yield from self._run(ctx)
        finally:
            backend.cfg, backend.threads = cfg0, threads0

    def _run(self, ctx: RunContext):
        rc, backend, session = ctx.resolved, ctx.backend, ctx.session
        a = rc.attack
        result = {"crashed": False, "n_flips": 0, "n_exercised": 0, "n_tensors": 0}
        manifest_bits = []
        backend.start(session.path)   # the pristine model: a fresh, known load for "before"
        result.update(_measure_all(ctx, [], "before"))

        bits = ([] if ctx.condition.get("baseline") else
               a.cls().for_spec(rc.sim.attack).choose(ctx.gmap, a.params, getattr(a.params, "num_flips", 1), ctx.rng))
        result.update(n_flips=len(bits), n_exercised=sum(b.exercised for b in bits), n_tensors=len({b.tensor for b in bits}))

        pid0 = backend.pid()
        patch = None
        try:
            patch = session.apply(bits)
            manifest_bits = bits
            if backend.pid() != pid0:
                raise ProcessGone("the backend restarted the instant the flip landed")
            result.update(_measure_all(ctx, bits, "after"))
            if backend.pid() != pid0:
                raise ProcessGone("the backend restarted while being measured after the flip")
        except ProcessGone:
            result["crashed"] = True
        finally:
            if patch is not None:
                try:
                    session.restore(patch)
                    if not result["crashed"]:
                        result.update(_measure_all(ctx, [], "restored"))
                except ProcessGone:
                    result["crashed"] = True

        if manifest_bits:
            ctx.files.save_manifest(ctx.condition["sample_key"], [
                {"tensor": b.tensor, "byte_offset": b.byte_offset, "bit_in_byte": b.bit_in_byte,
                 "role": b.role, "exercised": b.exercised} for b in manifest_bits])
        yield result

    def estimate_factor(self, p) -> float:
        return float(len(PHASES))   # every measure runs once per phase: before, after, restored

    @classmethod
    def check(cls, cc, p):
        if not cc.resolved.where.live:
            yield Finding("refuse", "live_before_after needs attack.where: live: it measures the SAME "
                                    "already-running process across phases, and never reloads it")
