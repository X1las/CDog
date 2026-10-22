#!/usr/bin/env python3
"""EXP-0 gate: prove the offset math. For real blocks of the model, flip *every* addressable bit and check, against
gguf-py's independent dequantiser, that (1) exactly one bit of the 144 bytes changed, (2) the changed weights are
exactly the set `weights_affected()` claims, (3) the size of the change matches the dequantisation formula
    w = (d*sc_j)*q - (dmin*m_j)

    python exp0_harness/test_flip_semantics.py [--blocks 4] [--model main]
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import gguf_map as g  # noqa: E402
from lib.flip import FIELD_BITS, FlipSpec, block_byte_bit, weights_affected  # noqa: E402
from lib.paths import model_path  # noqa: E402

Q4K = g.gguf.GGMLQuantizationType.Q4_K


def deq(block: np.ndarray) -> np.ndarray:
    return g.gguf.quants.dequantize(block.reshape(1, g.BLOCK_BYTES), Q4K).reshape(256)


def fields(block: np.ndarray):
    d = block[0:2].copy().view(np.float16)[0].astype(np.float32)
    dmin = block[2:4].copy().view(np.float16)[0].astype(np.float32)
    sc, m = g.gguf.quants.Q4_K.get_scale_min(block[4:16].reshape(1, 12))
    qs = block[16:].reshape(4, 32)
    q = np.concatenate([np.stack([qs[i] & 15, qs[i] >> 4]) for i in range(4)]).reshape(256).astype(np.float32)
    return d, dmin, sc.reshape(8).astype(np.float32), m.reshape(8).astype(np.float32), q


def all_specs():
    for fld, nb in FIELD_BITS.items():
        for bit in range(nb):
            if fld in ("d", "dmin"):
                yield FlipSpec(fld, bit)
            elif fld in ("sc", "m"):
                for j in range(8):
                    yield FlipSpec(fld, bit, j=j)
            else:
                for by, hi in itertools.product(range(128), (0, 1)):
                    yield FlipSpec(fld, bit, qs_byte=by, qs_hi=hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--model", default="main")
    a = ap.parse_args()
    path = model_path(a.model)
    tensors = g.q4k_tensors(path)
    rng = np.random.default_rng(0)
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    n_checked = n_bad = 0
    for _ in range(a.blocks):
        t = tensors[rng.integers(len(tensors))]
        b = int(rng.integers(t.n_blocks))
        o = t.data_offset + b * g.BLOCK_BYTES
        base = np.array(raw[o:o + g.BLOCK_BYTES], dtype=np.uint8)
        w0 = deq(base)
        d, dmin, sc, mn, q = fields(base)
        for s in all_specs():
            by, bit = block_byte_bit(s)
            blk = base.copy()
            blk[by] ^= np.uint8(1 << bit)
            n_checked += 1
            ok = True
            # (1) exactly one bit differs
            if int(np.unpackbits(blk ^ base).sum()) != 1:
                ok = False
            w1 = deq(blk)
            changed = set(np.flatnonzero(~((w1 == w0) | (np.isnan(w1) & np.isnan(w0)))).tolist())
            claimed = set(weights_affected(s))
            # (2) changed weights are a subset of the claim, and equal to it whenever the formula says the change is non-zero
            if not changed <= claimed:
                ok = False
            # (3) value check against the formula, computed from the flipped *fields* (independent of the dequantiser)
            d1, dmin1, sc1, mn1, q1 = fields(blk)
            sub = np.arange(256) // 32
            expect = (d1 * sc1[sub]) * q1[:256] - (dmin1 * mn1[sub])
            if not np.allclose(w1, expect, rtol=1e-5, atol=1e-6, equal_nan=True):
                ok = False
            # the flip must have hit the intended logical quantity
            if s.field == "sc" and not (sc1[s.j] == (int(sc[s.j]) ^ (1 << s.bit)) and (np.delete(sc1, s.j) == np.delete(sc, s.j)).all() and (mn1 == mn).all()):
                ok = False
            if s.field == "m" and not (mn1[s.j] == (int(mn[s.j]) ^ (1 << s.bit)) and (np.delete(mn1, s.j) == np.delete(mn, s.j)).all() and (sc1 == sc).all()):
                ok = False
            if s.field == "qs":
                w = weights_affected(s)[0]
                if not (q1[w] == (int(q[w]) ^ (1 << s.bit)) and (np.delete(q1, w) == np.delete(q, w)).all()):
                    ok = False
            if s.field in ("d", "dmin"):
                h = np.array(base[0:4]).view(np.uint16) ^ np.array(blk[0:4]).view(np.uint16)
                if int(h[0 if s.field == "d" else 1]) != (1 << s.bit) or int(h[1 if s.field == "d" else 0]) != 0:
                    ok = False
            # sanity: if the claimed set is non-empty and the formula predicts a change, it must show up
            predicted = {i for i in claimed if not np.isclose(expect[i], w0[i], rtol=0, atol=0)}
            if not predicted <= changed:
                ok = False
            if not ok:
                n_bad += 1
                if n_bad <= 10:
                    print("FAIL", t.name, b, s)
    print(f"checked {n_checked} flips over {a.blocks} real blocks of {path.name}: {n_bad} failures")
    import json
    res = Path(__file__).resolve().parent / "results"
    res.mkdir(exist_ok=True)
    (res / "test_flip_semantics.json").write_text(json.dumps(dict(PASS=n_bad == 0, flips_checked=n_checked, failures=n_bad, blocks=a.blocks, model=path.name), indent=2))
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
