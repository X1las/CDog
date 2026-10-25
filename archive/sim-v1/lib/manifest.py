"""Baseline hash manifest of the model weights = the watchdog's reference (EXP-0.5; consumed by EXP-2/3).

For every tensor: sha256 of its bytes.
For every Q4_K tensor additionally, per chunk of CHUNK_BLOCKS consecutive blocks, sha256 of three byte regions *gathered* across the chunk:
    hdr     bytes [0:4]   of each 144-byte block  (fp16 d, dmin)       2.8 % of the tensor
    scales  bytes [4:16]  of each block           (6-bit sc/m, packed)  8.3 %
    qs      bytes [16:144] of each block          (4-bit quants)       88.9 %
Hashing hdr alone covers the bytes whose corruption is loud (EXP-1); a chunk hash localises a mismatch to CHUNK_BLOCKS blocks.

Layout caveat: valid for the in-RAM copy only with --no-repack (otherwise llama.cpp interleaves rows and the block stride is gone).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import gguf_map as g

CHUNK_BLOCKS = 1024
REGIONS = {"hdr": (0, 4), "scales": (4, 16), "qs": (16, 144)}


def _sha(b) -> str:
    return hashlib.sha256(b).hexdigest()


def build(path, chunk_blocks: int = CHUNK_BLOCKS, only_q4k_regions: bool = False) -> dict:
    path = Path(path)
    tensors = g.load_tensors(path)
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    m = {"file": path.name, "chunk_blocks": chunk_blocks, "tensors": {}}
    t0 = time.time()
    for t in tensors:
        buf = raw[t.data_offset:t.data_offset + t.n_bytes]
        e = {"qtype": t.qtype, "offset": t.data_offset, "n_bytes": t.n_bytes, "sha256": _sha(buf)}
        if t.qtype == "Q4_K":
            blocks = np.asarray(buf).reshape(t.n_blocks, g.BLOCK_BYTES)
            e["n_blocks"] = t.n_blocks
            for name, (a, b) in REGIONS.items():
                e[name] = [_sha(np.ascontiguousarray(blocks[c:c + chunk_blocks, a:b])) for c in range(0, t.n_blocks, chunk_blocks)]
        m["tensors"][t.name] = e
    m["build_seconds"] = time.time() - t0
    del raw
    return m


def diff(clean: dict, other: dict) -> list[dict]:
    """Mismatches of `other` against the `clean` manifest, localised to (tensor, region, chunk)."""
    out = []
    for name, c in clean["tensors"].items():
        o = other["tensors"][name]
        if c["sha256"] == o["sha256"]:
            continue
        hit = {"tensor": name, "regions": {}}
        if c["qtype"] == "Q4_K":
            for r in REGIONS:
                bad = [i for i, (x, y) in enumerate(zip(c[r], o[r])) if x != y]
                if bad:
                    hit["regions"][r] = bad
        out.append(hit)
    return out


def save(m: dict, path) -> None:
    Path(path).write_text(json.dumps(m, separators=(",", ":")), encoding="utf-8")


def load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
