"""The sweep -> the explicit list of conditions, plan.csv.

`design: grid` (the default) is every combination of the listed values, `seeds` times, seed-major: all
combinations with seed 0, then all with seed 1, so any prefix of a run is a set of complete rounds.
`arms` are named variants inside a round (CDog's random and targeted attacks, each with its own flip
counts): each arm fixes some parameters and sweeps others, and its rows carry an `arm` column.

`design: sampled` is sim v1's balanced plan: for each (field, bit) cell, draw `k` flips, dealing
locations round-robin so every location appears equally at any `k`. The draws are prefix-stable (sample i
of a cell is the same for any larger k) and the execution order is a fixed shuffle, so a prefix is a
balanced sub-experiment and raising `k` only adds keys. The sweep draws the exact (tensor, block, field,
bit, coords) and writes them into plan.csv; `block_field` then just flips what the row names.

`baseline_every: N` inserts a clean-baseline row after every N conditions. A row's `sample_key`
is its resume key and the only input (with `sweep.seed`) to the condition's own random draws.
"""
from __future__ import annotations

import csv
import itertools
import json
import random
import re
import zlib
from pathlib import Path

import numpy as np

from . import config
from .gguf import offsets
from .simulation import Resolved

FIXED = ["sample_key", "condition", "seed", "baseline"]
SAMPLED_META = ["location", "role", "layer", "abs_offset", "bit_in_byte", "direction", "qtype"]   # qtype: as resolved, even when inferred
DEPTH = ["early", "mid", "late"]
# Cell keys spell fields as sim v1 did (sc/m/qs). The key seeds a cell's draws and sorts the run order,
# so with v1's spelling a sampled plan reproduces v1's plan flip for flip, and the two can be compared row by row.
V1_KEY = {"scales": "sc", "mins": "m", "quants": "qs"}
FROM_V1 = {v: k for k, v in V1_KEY.items()}


def cell_key(field: str, bit: int) -> str:
    return f"{V1_KEY.get(field, field)}.b{bit:02d}"


class SweepError(ValueError):
    pass


def _control_cell(cell: str) -> tuple[str, int]:
    """`sc.b5` or `scales.b5` -> ("scales", 5)."""
    field, sep, bit = cell.partition(".b")
    if not sep or not bit.isdigit():
        raise SweepError(f"control cell {cell!r}: write it as field.bNN, e.g. d.b14")
    return FROM_V1.get(field, field), int(bit)


def _text(v) -> str:
    return json.dumps(v) if isinstance(v, (list, dict)) else str(v)


def condition_key(values: dict) -> str:
    """{"attack.num_flips": 64, "attack.type": "random_bits"} -> "num_flips=64,type=random_bits".
    A parameter is named by its last path part, unless two swept paths share it."""
    last = [p.rsplit(".", 1)[-1] for p in values]
    names = [s if last.count(s) == 1 else p for s, p in zip(last, values)]
    return ",".join(f"{n}={_text(v)}" for n, v in zip(names, values.values())) or "all"


# ---- grid ---------------------------------------------------------------------------------------

def _expand_grid(r: Resolved) -> list[dict]:
    """Seed-major: for each seed, every arm in file order, then every combination of its lists. An arm's
    scalar values are fixed for it; they go into plan.csv but not into the key (`arm=random,num_flips=8#00`).
    An arm with its own `seeds: N` stops after seed N-1; its keys are the ones it would have had anyway."""
    sw = r.sim.sweep
    arms = sw.arms or {"": {}}
    rows = []
    for seed in range(sw.seeds):
        for arm, spec in arms.items():
            if seed >= sw.arm_seeds(arm):
                continue
            spec = {p: v for p, v in spec.items() if p != config.ARM_SEEDS}
            fixed = {p: v for p, v in spec.items() if not isinstance(v, list)}
            axes = {**sw.axes, **{p: v for p, v in spec.items() if isinstance(v, list)}}
            for combo in itertools.product(*axes.values()):
                values = dict(zip(axes, combo))
                cond = condition_key({"arm": arm, **values} if arm else values)
                rows.append({"sample_key": f"{cond}#{seed:02d}", "condition": cond, "seed": seed, "baseline": False,
                             **({"arm": arm} if arm else {}), **fixed, **values})
    every = len(rows) // sw.seeds if sw.baseline_every == "round" else sw.baseline_every
    return _interleave_baselines(rows, every, columns(r)[len(FIXED):])


# ---- sampled (sim v1's plan.py) -----------------------------------------------------------------

def _depth(layer: int, n_layers: int) -> str:
    return DEPTH[min(2, layer * 3 // max(1, n_layers))]


def _cell_rng(seed: int, key: str):
    return np.random.default_rng([seed, zlib.crc32(key.encode())])


def _coords(field: str, qtype: str, rng) -> dict:
    """The field's extra coordinates, drawn uniformly (v1's j / qs_byte / qs_hi)."""
    if field in ("scales", "mins"):
        return {"j": int(rng.integers(8))}
    if field == "quants":
        if qtype == "Q8_0":
            return {"qs_byte": int(rng.integers(32))}
        return {"qs_byte": int(rng.integers(128)), "qs_hi": int(rng.integers(2))}
    return {}


def build_buckets(gmap, qtype: str, strata: str, tensors, seen_rows) -> dict[str, list]:
    """location (or role) bucket -> list of (TensorInfo, block indices). Big tensors are drawn in
    proportion to size, like a random fault; the embedding splits into emb_seen / emb_unseen (needs the
    eval-token set). Follows v1's build_buckets, widened to any quant type and to the `role` strata."""
    n_layers = gmap.n_layers or 1
    weights = offsets.SPECS[qtype]["weights"]
    out: dict[str, list] = {}
    for t in tensors:
        if t.group == "embedding":
            if seen_rows is None:
                continue                         # can't split without the eval-token set (see seen_rows)
            blocks_per_row = max(1, t.shape[0] // weights)   # ne0 = row length
            rows = np.arange(t.n_blocks) // blocks_per_row
            seen = np.isin(rows, list(seen_rows))
            allb = np.arange(t.n_blocks)
            out.setdefault("emb_seen", []).append((t, allb[seen]))
            out.setdefault("emb_unseen", []).append((t, allb[~seen]))
        elif t.group in ("attention", "ffn"):
            pre = "attn" if t.group == "attention" else "ffn"
            name = {"role": t.role, "layer": f"L{t.layer:02d}"}.get(strata, f"{pre}_{_depth(t.layer, n_layers)}")
            out.setdefault(name, []).append((t, np.arange(t.n_blocks)))
    return {k: [(t, b) for t, b in v if len(b)] for k, v in out.items() if any(len(b) for _, b in v)}


def _draw_block(bucket, rng):
    sizes = np.array([len(b) for _, b in bucket])
    k = rng.integers(int(sizes.sum()))
    i = int(np.searchsorted(np.cumsum(sizes), k, side="right"))
    t, blocks = bucket[i]
    return t, int(blocks[rng.integers(len(blocks))])


def _sampled_row(raw, qtype, field, bit, loc, t, blk, coords, cellkey, draw) -> dict:
    fs = offsets.FlipSpec(qtype, field, bit, **coords)
    rel, bib = offsets.tensor_relative_offset(blk, fs)
    off = t.data_offset + rel
    orig = (int(raw[off]) >> bib) & 1
    return {"sample_key": f"{cellkey}#{draw:03d}", "condition": cellkey, "seed": draw, "baseline": False,
            "location": loc, "role": t.role, "layer": -1 if t.layer is None else t.layer,
            "abs_offset": off, "bit_in_byte": bib, "direction": "1to0" if orig else "0to1", "qtype": qtype,
            "attack.field": field, "attack.bit": bit, "attack.block": blk, "attack.tensor": t.name,
            "attack.j": coords.get("j"), "attack.qs_byte": coords.get("qs_byte"), "attack.qs_hi": coords.get("qs_hi")}


def _expand_sampled(r: Resolved, gmap, seen_rows) -> list[dict]:
    from .attacks.block_field import resolve_qtype
    sw = r.sim.sweep
    if gmap is None:
        raise SweepError("a sampled sweep needs the model's tensor map; fetch the model first "
                         f"(`cdogsim fetch {r.sim.model}`)")
    if isinstance(sw.strata, list):
        raise SweepError("sampled `strata` as a list isn't supported yet; use `location` or `role`")
    spec = r.sim.attack
    cands = gmap.select(spec.tensors, spec.exercised_only)
    controls = [_control_cell(c) for c in sw.controls.cells] if sw.controls else []
    fields_used = list(sw.cells.field) + [f for f, _ in controls]
    qtype = resolve_qtype(r.attack.params.qtype if hasattr(r.attack.params, "qtype") else None, fields_used, cands)
    if qtype is None:
        raise SweepError(f"can't tell which quant type to sample for fields {sorted(set(fields_used))}; "
                         "set `attack.qtype` (Q4_K or Q8_0)")
    for f in set(fields_used):
        if f not in offsets.SPECS[qtype]["fields"]:
            raise SweepError(f"{qtype} has no field {f!r}; fields: {', '.join(offsets.fields(qtype))}")
    listed_bits = [] if sw.cells.bit == "all" else [(f, b) for f in sw.cells.field for b in sw.cells.bit]
    for field, bit in listed_bits + controls:
        if not 0 <= bit < offsets.field_bits(qtype, field):
            raise SweepError(f"{qtype} {field} has bits 0..{offsets.field_bits(qtype, field) - 1}, not {bit}")

    tensors = [t for t in cands if t.qtype == qtype]
    buckets = build_buckets(gmap, qtype, sw.strata, tensors, seen_rows)
    control_bucket = sw.controls.bucket if sw.controls else None
    sample_controls = bool(controls and sw.controls.k)
    # a location the file names must be sampled: dropping it would quietly change the experiment
    named = (sw.locations or []) + ([control_bucket] if sample_controls else [])
    if missing := [l for l in named if l not in buckets]:
        why = ""
        if seen_rows is None and any(l.startswith("emb_") for l in missing):
            why = ("; emb_seen/emb_unseen need the eval text's token ids, which `llama-tokenize` didn't give "
                   "(are llama.cpp and the dataset fetched?)")
        raise SweepError(f"no {qtype} blocks to sample in {', '.join(missing)}{why}; "
                         f"buckets with {qtype} blocks: {', '.join(sorted(buckets)) or 'none'}")
    locs = sw.locations or sorted(b for b in buckets if b != control_bucket)
    if not locs:
        raise SweepError("no location buckets to sample from" +
                         ("; emb_seen/emb_unseen need the eval tokens (seen_rows)" if seen_rows is None else ""))

    raw = np.memmap(gmap.path, dtype=np.uint8, mode="r")
    rows: list[dict] = []
    try:
        for field in sw.cells.field:
            bits = range(offsets.field_bits(qtype, field)) if sw.cells.bit == "all" else sw.cells.bit
            for bit in bits:
                cell = cell_key(field, bit)
                if sw.deal == "balanced":
                    rng = _cell_rng(sw.seed, cell)
                    perm = None
                    for i in range(sw.k):
                        if i % len(locs) == 0:
                            perm = rng.permutation(len(locs))   # every location once per cycle -> balanced at any k
                        loc = locs[perm[i % len(locs)]]
                        t, blk = _draw_block(buckets[loc], rng)
                        rows.append(_sampled_row(raw, qtype, field, bit, loc, t, blk, _coords(field, qtype, rng), cell, i))
                else:  # full: every cell x location
                    for loc in locs:
                        rng = _cell_rng(sw.seed, f"{cell}|{loc}")
                        for i in range(sw.k):
                            t, blk = _draw_block(buckets[loc], rng)
                            rows.append(_sampled_row(raw, qtype, field, bit, loc, t, blk,
                                                     _coords(field, qtype, rng), f"{cell}|{loc}", i))
        if sample_controls:
            for field, bit in controls:
                cell = cell_key(field, bit)
                rng = _cell_rng(sw.seed, f"control|{cell}")
                for i in range(sw.controls.k):
                    t, blk = _draw_block(buckets[control_bucket], rng)
                    rows.append(_sampled_row(raw, qtype, field, bit, control_bucket, t, blk,
                                             _coords(field, qtype, rng), f"{cell}|control", i))
    finally:
        del raw
    # fixed pseudo-random order: a key's position never depends on k, so any prefix stays balanced
    rows.sort(key=lambda row: zlib.crc32(f"{sw.seed}:{row['sample_key']}".encode()))
    return _interleave_baselines(rows, sw.baseline_every, {c: None for c in SAMPLED_META + config.SAMPLED_PARAM_PATHS})


# ---- shared -------------------------------------------------------------------------------------

def _interleave_baselines(rows: list[dict], every: int, blank: dict) -> list[dict]:
    if not every:
        return rows
    out, k = [], 0
    for n, row in enumerate(rows, 1):
        out.append(row)
        if n % every == 0:
            k += 1
            out.append({"sample_key": f"baseline#{k:03d}", "condition": "baseline", "seed": k, "baseline": True,
                        **{c: None for c in blank}})
    return out


def expand(r: Resolved, gmap=None, seen_rows=None) -> list[dict]:
    """The ordered list of conditions. Grid ignores `gmap`; sampled needs it (and `seen_rows` for the
    embedding buckets)."""
    return _expand_grid(r) if r.sim.sweep.design == "grid" else _expand_sampled(r, gmap, seen_rows)


def columns(r: Resolved) -> list[str]:
    sw = r.sim.sweep
    if sw.design == "grid":
        return FIXED + (["arm"] if sw.arms else []) + sw.grid_paths
    return FIXED + SAMPLED_META + config.SAMPLED_PARAM_PATHS


def uses_eval_tokens(r: Resolved) -> bool:
    """True when a sampled sweep may draw from emb_seen / emb_unseen, which need the eval-token set.
    Conservatively true when no explicit `locations` are given, since the default set includes them."""
    sw = r.sim.sweep
    if sw.design != "sampled":
        return False
    named = list(sw.locations or []) + ([sw.controls.bucket] if sw.controls else [])
    return not sw.locations or any(l.startswith("emb_") for l in named)


EVAL_DATASET = "wikitext_512"   # the text whose tokens define emb_seen, when no `kld` measure names one
EVAL_TOKENS = 512               # ctx x chunks; v1 scored the first 512 tokens


def eval_text(r: Resolved) -> tuple[str, int]:
    """(dataset, tokens) the measures read: the `kld` measure's text and ctx x chunks, else the defaults."""
    for m in r.measures:
        if m.name == "kld":
            return m.params.text, m.params.ctx * m.params.chunks
    return EVAL_DATASET, EVAL_TOKENS


def seen_rows(r: Resolved, gmap) -> set[int] | None:
    """Embedding rows the eval text exercises, so the sampler can tell emb_seen from emb_unseen. None when
    it isn't needed or can't be computed (then the embedding buckets are simply skipped)."""
    if gmap is None or not uses_eval_tokens(r):
        return None
    name, n_tokens = eval_text(r)
    ds = config.load_datasets().get(name)
    text = config.dataset_path(ds) if ds else None
    if text is None or not text.exists():
        return None
    from .backends import llamacpp
    ids = llamacpp.tokenize_ids(r.backend.params, config.model_path(r.sim.model), text, n_tokens)
    return set(ids) or None


def rng(r: Resolved, row: dict) -> random.Random:
    """The draws of one condition: a function of sweep.seed and the sample key only."""
    return random.Random(f"{r.sim.sweep.seed}:{row['sample_key']}")


def safe_name(sample_key: str) -> str:
    """A sample key as a file name that every OS can store (results land in the host's checkout)."""
    return re.sub(r"[^A-Za-z0-9._=,#+-]", "_", sample_key)


def write(rows: list[dict], cols: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({c: "" if row.get(c) is None else _text(row[c]) for c in cols})
