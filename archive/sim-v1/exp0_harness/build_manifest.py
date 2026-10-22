#!/usr/bin/env python3
"""EXP-0.5: build the baseline hash manifest and self-test it.

Self-test: for every field class (d, dmin, sc, m, qs) flip one bit of a random block in a scratch copy, rebuild the manifest and check that
the diff names exactly the flipped tensor, the right region (d,dmin -> hdr; sc,m -> scales; qs -> qs) and the right chunk. Also times
hdr-only vs full hashing: the cost asymmetry that EXP-2's tiered policy exploits.

    python exp0_harness/build_manifest.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import gguf_map as g  # noqa: E402
from lib import manifest as MF  # noqa: E402
from lib.evalflip import SCRATCH  # noqa: E402
from lib.flip import FlipSpec, ScratchModel, file_offset  # noqa: E402
from lib.paths import model_path  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
EXPECT_REGION = {"d": "hdr", "dmin": "hdr", "sc": "scales", "m": "scales", "qs": "qs"}


def main():
    model = model_path("main")
    clean = MF.build(model)
    MF.save(clean, RES / "manifest_main.json")
    n_q4 = sum(1 for t in clean["tensors"].values() if t["qtype"] == "Q4_K")
    print(f"manifest: {len(clean['tensors'])} tensors ({n_q4} Q4_K), chunk={clean['chunk_blocks']} blocks, built in {clean['build_seconds']:.1f}s")

    # cost asymmetry: hash only the d+dmin region vs everything
    raw = np.memmap(model, dtype=np.uint8, mode="r")
    q4 = g.q4k_tensors(model)
    t0 = time.time()
    nb = 0
    for t in q4:
        blocks = np.asarray(raw[t.data_offset:t.data_offset + t.n_bytes]).reshape(t.n_blocks, 144)
        MF._sha(np.ascontiguousarray(blocks[:, 0:4]))
        nb += t.n_blocks * 4
    hdr_s = time.time() - t0
    t0 = time.time()
    tot = 0
    for t in q4:
        MF._sha(np.asarray(raw[t.data_offset:t.data_offset + t.n_bytes]))
        tot += t.n_bytes
    full_s = time.time() - t0
    del raw

    rng = np.random.default_rng(1)
    sm = ScratchModel(model, SCRATCH / "main_manifest.gguf")
    rows, ok = [], True
    assert MF.diff(clean, MF.build(sm.dst)) == [], "clean scratch copy must match the manifest"
    for field, bit in (("d", 14), ("d", 3), ("dmin", 9), ("sc", 5), ("m", 2), ("qs", 3), ("qs", 0)):
        t = q4[int(rng.integers(len(q4)))]
        blk = int(rng.integers(t.n_blocks))
        spec = FlipSpec(field, bit, j=int(rng.integers(8)), qs_byte=int(rng.integers(128)), qs_hi=int(rng.integers(2)))
        off, b = file_offset(t, blk, spec)
        sm.flip(off, b)
        d = MF.diff(clean, MF.build(sm.dst))
        sm.restore()
        hit = d[0] if len(d) == 1 else None
        good = bool(hit and hit["tensor"] == t.name and list(hit["regions"]) == [EXPECT_REGION[field]]
                    and hit["regions"][EXPECT_REGION[field]] == [blk // MF.CHUNK_BLOCKS])
        ok &= good
        rows.append(dict(field=field, bit=bit, tensor=t.name, block=blk, chunk=blk // MF.CHUNK_BLOCKS, detected_in=hit and hit["regions"], correct=good))
        print(("OK  " if good else "FAIL"), rows[-1])
    assert sm.verify_clean()
    res = dict(PASS=ok, tensors=len(clean["tensors"]), q4k_tensors=n_q4, manifest_build_seconds=clean["build_seconds"], chunk_blocks=clean["chunk_blocks"],
               q4k_bytes=tot, hdr_bytes=nb, hdr_fraction=nb / tot, hash_seconds_hdr_only=hdr_s, hash_seconds_full_q4k=full_s,
               hdr_speedup_vs_full=full_s / hdr_s, selftest=rows)
    (RES / "manifest_selftest.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(f"hdr-only hashing: {nb / 1e6:.1f} MB ({nb / tot:.1%} of Q4_K bytes) in {hdr_s:.2f}s vs full {tot / 1e6:.0f} MB in {full_s:.2f}s")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
