"""`flip_measure_restore`: measure the clean model once, then for each condition flip, measure, restore.

The clean reference is measured once per run, on the pristine model file, by whichever worker gets there
first; the others wait for it. Every measure runs on it with `ctx.clean = None` and keeps what later
conditions compare against (clean logits, clean answers). Its merged columns are cached next to
those files and copied to the run folder's `reference.json`. Two settings of the measures (a swept measure
parameter) get two references. The reference uses the simulation's own backend settings: a swept backend
value such as `backend.threads` applies to the conditions only, so it is compared against the same reference.

Per condition:
  1. the attack chooses the bits (none for a `baseline#NNN` row, or for `num_flips: 0`);
  2. `where` writes them into this worker's copy of the model, and the backend loads that copy;
  3. the measures run in file order, each seeing the columns of the ones before (fluency reads kld's);
  4. the backend stops and the copy is restored, even when a measure raised.
The row gets `n_flips`, `n_exercised` (flips in tensors text measures run) and `n_tensors`, and the
flips go to `manifests/<sample_key>.jsonl.gz` with the old and new byte of each.
"""
from __future__ import annotations

import hashlib
import json
import time

from ..blocks import MeasureContext, Method, RunContext
from ..measures import write_reference
from ..registry import register

REFERENCE_ROW = {"sample_key": "clean", "condition": "clean", "seed": -1, "baseline": True}


def reference_key(rc) -> str:
    """The measures and their parameters: what a clean reference depends on within one run."""
    settings = {m.name: m.params.model_dump(mode="json") for m in rc.measures}
    return hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]


def measure_all(ctx: RunContext, condition: dict, clean: dict | None, columns: dict, bits, *,
                measures=None, after_measure=None) -> dict:
    """Run the condition's measures in order; each sees the columns returned so far."""
    out = dict(columns)
    for m in (ctx.resolved.measures if measures is None else measures):
        mc = MeasureContext(condition, clean, dict(out), ctx.files, ctx.cache, list(bits), ctx.gmap)
        try:
            result = m.cls().run(ctx.backend, mc, m.params)
        finally:
            if after_measure is not None:
                after_measure()
        out.update(result)
    return out


def reference(ctx: RunContext) -> dict:
    """The clean model's columns for this condition's measure settings, measured once per run."""
    key = reference_key(ctx.resolved)
    path = ctx.cache / f"clean_{key}.json"
    with ctx.files.reference_lock:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["columns"]
        ctx.backend.start(ctx.session.pristine)
        try:
            cols = measure_all(ctx, REFERENCE_ROW, None, {}, [])
        finally:
            ctx.backend.stop()
        record = {"measures": {m.name: m.params.model_dump(mode="json") for m in ctx.resolved.measures},
                  "columns": cols, "worker": ctx.worker, "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        write_reference(path, record)
        shown = ctx.files.dir / "reference.json"   # small: committed with the run, read by `report`
        refs = json.loads(shown.read_text(encoding="utf-8")) if shown.exists() else {}
        write_reference(shown, {**refs, key: record})
        return cols


def manifest(bits, patch) -> list[dict]:
    """One record per flip: where it is, the byte before and after (all flips in that byte applied), what it hit."""
    extra = ("field", "bit", "block", "coords")
    if patch and isinstance(patch[0], dict):
        return [{"tensor": b.tensor, "byte_offset": b.byte_offset, "bit_in_byte": b.bit_in_byte,
                 "old_byte": p["old_byte"], "new_byte": p["new_byte"], "role": b.role,
                 "exercised": b.exercised, **{k: getattr(b, k) for k in extra if getattr(b, k) is not None}}
                for b, p in zip(bits, patch)]
    old = ({int(off): int(byte) for off, byte in patch}
           if patch and isinstance(patch[0], tuple) else {})
    new = dict(old)
    for b in bits:
        if b.byte_offset in new:
            new[b.byte_offset] ^= 1 << b.bit_in_byte
    return [{"tensor": b.tensor, "byte_offset": b.byte_offset, "bit_in_byte": b.bit_in_byte,
             "old_byte": old.get(b.byte_offset), "new_byte": new.get(b.byte_offset), "role": b.role,
             "exercised": b.exercised, **{k: getattr(b, k) for k in extra if getattr(b, k) is not None}} for b in bits]


@register("method", "flip_measure_restore")
class FlipMeasureRestore(Method):
    """Measure the clean model once per run; then per condition: flip, run every measure in order, restore."""

    def run(self, ctx: RunContext, p):
        rc, backend, session = ctx.resolved, ctx.backend, ctx.session
        clean = reference(ctx)
        bits = []
        if not ctx.condition.get("baseline"):
            a = rc.attack
            bits = a.cls().for_spec(rc.sim.attack).choose(ctx.gmap, a.params, getattr(a.params, "num_flips", 1), ctx.rng)
        cols = {"n_flips": len(bits), "n_exercised": sum(b.exercised for b in bits), "n_tensors": len({b.tensor for b in bits})}
        cfg0, threads0 = backend.cfg, backend.threads
        patch = session.apply(bits)               # if it fails partway, apply restores what it wrote before raising
        try:
            backend.cfg, backend.threads = rc.backend.params, rc.backend.params.threads or threads0
            backend.start(session.path)           # llama-server must load the flipped copy, not keep the last model
            cols = measure_all(ctx, ctx.condition, clean, cols, bits)
        finally:
            backend.stop()
            backend.cfg, backend.threads = cfg0, threads0
            session.restore(patch)
        if bits:
            ctx.files.save_manifest(ctx.condition["sample_key"], manifest(bits, patch))
        yield cols
