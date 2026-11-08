#!/usr/bin/env python3
"""What one flipped bit of a stored model file becomes, per at-rest codec, on our real GGUF files.

Step 1 of docs/at-rest/PLAN.md (section 3); no model is run. For each model and codec the script stores the
pristine GGUF the way it would sit on disk (encrypted or compressed), flips one uniformly random bit of the
*stored* bytes (header, padding, tags and frames included), decodes, and compares the result with the clean file:

  refused         the decoder raised (bad tag, checksum, framing)
  no_change       decoded to the clean bytes
  silent_change   decoded without an error to other bytes: labelled by region (header, gap, scale, quant,
                  float), tensor and qtype, and at the weight level with gguf-py's dequantiser
  silent_length   decoded without an error to a different length

Output, under sim/results/at_rest_mechanism/<date>/: flips.csv (one row per flip) and summary.md (the outcome
per codec, and predictions P1-P4 marked pass or fail). The encode/decode helpers are the pilot's
(scripts/bitflip_at_rest_pilot.py), imported, not copied.

Speed (exact in every case):
  * length-preserving ciphers (CTR, CBC, ECB, XTS): the padded file is encrypted once, and each flip is
    decoded over the three 4 KiB sectors around it. These modes decode a unit from its own ciphertext (plus
    the previous block, for CBC), so nothing further away can change; --spot-checks flips per codec are also
    decoded in full with the pilot's decoder, and the two must agree byte for byte.
  * AEAD (AES-GCM, ChaCha20-Poly1305, and GCM with its plaintext used before the tag check): every flip
    decodes the whole file, so they get --aead-flips flips.
  * compressors: every flip decompresses the whole stream, so they store the first --slice-mib MiB of the
    file (the header plus the first tensors).

Usage (Linux, from sim/):
  python scripts/at_rest_mechanism.py [--models M ...] [--codecs C ...] [--flips 2000] [--aead-flips 200]
                                      [--slice-mib 32] [--spot-checks 3] [--seed 0] [--workers N] [--out DIR]
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import math
import multiprocessing as mp
import os
import platform
import resource
import sys
import time
import zlib
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import gguf
import numpy as np
import pandas as pd
import zstandard
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bitflip_at_rest_pilot as pilot  # noqa: E402  (the encode/decode helpers)

from cdogsim import config, environment  # noqa: E402
from cdogsim.gguf.map import GGUFMap  # noqa: E402

RESULT_MODELS = ["qwen2.5-1.5b-q4km", "qwen3.5-0.8b"]
SECTOR = pilot.SECTOR      # 4096: the disk-encryption data unit
MiB = 1 << 20


@dataclass(frozen=True)
class Codec:
    id: str
    family: str     # cipher (length-preserving) | aead | compressor | combo
    checked: bool   # authenticated or checksummed: P1 expects it to refuse every flip
    pilot: str      # its name in the pilot's CIPHERS / COMPRESSORS


CODECS = [
    Codec("aes_ctr", "cipher", False, "AES-CTR (no auth)"),
    Codec("aes_cbc", "cipher", False, "AES-CBC (no auth)"),
    Codec("aes_ecb", "cipher", False, "AES-ECB (no auth)"),
    Codec("aes_xts", "cipher", False, "AES-XTS (BitLocker/LUKS default)"),
    Codec("aes_gcm", "aead", True, "AES-GCM (AEAD)"),
    Codec("chacha20_poly1305", "aead", True, "ChaCha20-Poly1305 (AEAD)"),
    Codec("aes_gcm_unverified", "aead", False, "AES-GCM, plaintext used before tag check"),
    Codec("gzip", "compressor", True, "gzip (CRC-32)"),
    Codec("zlib", "compressor", True, "zlib (Adler-32)"),
    Codec("deflate_raw", "compressor", False, "raw DEFLATE (no check)"),
    Codec("bzip2", "compressor", True, "bzip2 (CRC-32/block)"),
    Codec("xz", "compressor", True, "xz (CRC-64 default)"),
    Codec("zstd", "compressor", False, "zstd, python default"),
    Codec("zstd_check", "compressor", True, "zstd + checksum (CLI default)"),
    Codec("lz4", "compressor", False, "lz4 frame, python default"),
    Codec("lz4_check", "compressor", True, "lz4 frame + checksums"),
    Codec("brotli", "compressor", False, "brotli (no check)"),
    Codec("zstd_check_on_xts", "combo", True, "zstd+checksum file on AES-XTS disk"),
]
BY_ID = {c.id: c for c in CODECS}
NEEDS_BYTES = {"aes_gcm_unverified"}   # cryptography wants the GCM tag the pilot slices off as bytes, not bytearray
# Errors that mean this script is wrong, never that a decoder refused the data: they stop the run.
HARNESS_ERRORS = (TypeError, AttributeError, NameError, AssertionError, ImportError)

COLUMNS = ["model", "codec", "family", "checked", "plain_bytes", "stored_bytes", "flip", "stored_offset",
           "stored_bit", "outcome", "error", "bytes_changed", "bits_changed", "first_changed", "last_changed",
           "same_as_plain_flip", "one_aligned_block", "field_class", "classes", "n_tensors", "tensor", "qtype",
           "weights_changed", "max_rel_w", "weight_bin"]

# ---- what each byte of a GGUF file is ------------------------------------------------------------------

HEADER, GAP, SCALE, QUANT, FLOAT = range(5)
CLASS_NAMES = ["header", "gap", "scale", "quant", "float"]
PRECEDENCE = [HEADER, SCALE, QUANT, FLOAT, GAP]     # a flip's field_class: the first of these it changed

# The block bytes that scale many weights (ggml-common.h); every other block byte is quant data.
SCALE_BYTES = {
    "Q4_0": range(0, 2), "Q5_0": range(0, 2), "Q8_0": range(0, 2),          # d
    "Q4_1": range(0, 4), "Q5_1": range(0, 4),                               # d, m
    "Q4_K": range(0, 16), "Q5_K": range(0, 16),                             # d, dmin, scales[12] (scales and mins)
    "Q6_K": range(192, 210),                                                # scales int8[16] @192, d @208
}
FLOATS = {"F32", "F16", "BF16"}
BINS = ["unchanged", "le2x", "2-100x", "gt100x", "nan_inf"]   # largest changed |w| / the tensor's clean max |w|


def type_size(qtype: str) -> int:
    return gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[qtype]][1]


def dequant(qtype: str, u8: np.ndarray) -> np.ndarray:
    """Whole blocks of `qtype` (flat uint8) -> float32 weights."""
    u8 = np.ascontiguousarray(u8)
    if qtype == "F32":
        return u8.view(np.float32)
    if qtype == "F16":
        return u8.view(np.float16).astype(np.float32)
    if qtype == "BF16":
        return pilot.deq_bf16(u8.view(np.uint16))
    with np.errstate(all="ignore"):
        w = gguf.quants.dequantize(u8.reshape(-1, type_size(qtype)), gguf.GGMLQuantizationType[qtype])
    return np.asarray(w, np.float32).reshape(-1)


class Layout:
    """Per byte of the clean file, its class code, and which tensor holds it."""

    def __init__(self, gmap: GGUFMap, size: int):
        ts = sorted(gmap.tensors, key=lambda t: t.data_offset)
        unknown = sorted({t.qtype for t in ts} - set(SCALE_BYTES) - FLOATS)
        if unknown:
            raise SystemExit(f"no scale-byte map for {unknown}: add it to SCALE_BYTES")
        self.size, self.tensors = size, ts
        self.data_start = ts[0].data_offset
        self.starts = np.array([t.data_offset for t in ts], np.int64)
        self.ends = self.starts + np.array([t.n_bytes for t in ts], np.int64)
        self.tsz = [type_size(t.qtype) for t in ts]
        cls = np.full(size, GAP, np.uint8)
        cls[: self.data_start] = HEADER
        for t, tsz in zip(ts, self.tsz):
            seg = cls[t.data_offset: t.data_offset + t.n_bytes]
            if t.qtype in FLOATS:
                seg[:] = FLOAT
            else:
                seg[:] = QUANT
                seg.reshape(-1, tsz)[:, list(SCALE_BYTES[t.qtype])] = SCALE
        self.cls = cls

    def scale_share(self) -> float:
        """Share of the file's bytes in a scale field: P(a single-bit flip lands in one)."""
        return float(np.count_nonzero(self.cls == SCALE)) / self.size

    def unit_scale_share(self, padded: int) -> float:
        """Share of the aligned 16-byte units of the padded file that overlap a scale field (P4's quantity)."""
        full = self.size // 16 * 16
        units = int(np.count_nonzero((self.cls[:full] == SCALE).reshape(-1, 16).any(axis=1)))
        units += bool((self.cls[full:] == SCALE).any())
        return units / (padded // 16)


def tensor_maxabs(model: str, sha: str, raw_np: np.ndarray, L: Layout) -> np.ndarray:
    """Each tensor's clean max |w|, cached in the work folder (it takes a while on a 1.5B model)."""
    cache = config.home() / "at_rest" / f"maxabs_{model}_{sha[:16]}.npy"
    if cache.exists():
        m = np.load(cache)
        if len(m) == len(L.tensors):
            return m
    out = np.zeros(len(L.tensors))
    for i, (t, tsz) in enumerate(zip(L.tensors, L.tsz)):
        step = max(tsz, 16 * MiB // tsz * tsz)
        for a in range(0, t.n_bytes, step):
            w = dequant(t.qtype, raw_np[t.data_offset + a: t.data_offset + min(t.n_bytes, a + step)])
            out[i] = max(out[i], float(np.nanmax(np.abs(w))))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, out)
    return out


class Patched:
    """The decoded file as an index-able array: the clean bytes with a decoded window laid over them. Exact for
    the length-preserving ciphers, which change nothing outside the window (checked by the spot checks)."""

    def __init__(self, ref: np.ndarray, ws: int, win: np.ndarray):
        self.ref, self.ws, self.win = ref, ws, win

    def __len__(self):
        return len(self.ref)

    def __getitem__(self, idx):
        v = self.ref[idx].copy()
        m = (idx >= self.ws) & (idx < self.ws + len(self.win))
        v[m] = self.win[idx[m] - self.ws]
        return v


def label(L: Layout, maxabs: np.ndarray, pos: np.ndarray, ref, out) -> dict:
    """What the changed bytes `pos` (file offsets, sorted) are, and what they did to the weights."""
    old_b, new_b = np.asarray(ref[pos]), np.asarray(out[pos])
    codes = set(np.unique(L.cls[pos]).tolist())
    classes = [CLASS_NAMES[c] for c in PRECEDENCE if c in codes]
    r = {"bytes_changed": len(pos), "bits_changed": int(np.unpackbits(old_b ^ new_b).sum()),
         "first_changed": int(pos[0]), "last_changed": int(pos[-1]),
         "field_class": classes[0], "classes": "+".join(classes)}
    ti = np.searchsorted(L.starts, pos, side="right") - 1
    inside = ti >= 0
    inside[inside] = pos[inside] < L.ends[ti[inside]]
    hit = np.unique(ti[inside])
    r["n_tensors"] = len(hit)
    if not len(hit):
        return r
    r["tensor"] = L.tensors[hit[0]].name
    r["qtype"] = "+".join(dict.fromkeys(L.tensors[i].qtype for i in hit))
    n_w, worst, ratio = 0, "unchanged", math.nan
    for i in hit:
        t, tsz = L.tensors[i], L.tsz[i]
        blocks = np.unique((pos[inside & (ti == i)] - t.data_offset) // tsz)
        idx = t.data_offset + blocks[:, None] * tsz + np.arange(tsz)
        idx = idx[idx[:, -1] < len(out)]          # a block cut off by a compressor's slice isn't dequantised
        if not len(idx):
            continue
        old, new = dequant(t.qtype, ref[idx].reshape(-1)), dequant(t.qtype, out[idx].reshape(-1))
        changed = ~((old == new) | (np.isnan(old) & np.isnan(new)))
        n_w += int(changed.sum())
        if not changed.any():
            continue
        nw = new[changed]
        if not np.isfinite(nw).all():
            b = "nan_inf"
        else:
            q = float(np.abs(nw).max()) / maxabs[i] if maxabs[i] else math.inf
            ratio = q if math.isnan(ratio) else max(ratio, q)
            b = "le2x" if q <= 2 else "2-100x" if q <= 100 else "gt100x"
        worst = max(worst, b, key=BINS.index)
    r.update(weights_changed=n_w, max_rel_w=None if math.isnan(ratio) else round(ratio, 4), weight_bin=worst)
    return r


def diff_positions(a: np.ndarray, b: np.ndarray, chunk: int = 16 * MiB) -> np.ndarray:
    """Offsets where two equal-length byte arrays differ, without a file-sized temporary."""
    parts = []
    for i in range(0, len(a), chunk):
        x, y = a[i: i + chunk], b[i: i + chunk]
        if not np.array_equal(x, y):
            parts.append(np.flatnonzero(x != y) + i)
    return np.concatenate(parts) if parts else np.zeros(0, np.int64)


def judge(rec: dict, L: Layout, maxabs, ref, out, pos, plain_aligned: bool) -> dict:
    """Fill in a decoded flip's outcome and labels. `plain_aligned`: stored offset = file offset."""
    if not len(pos):
        rec["outcome"] = "no_change"
        if plain_aligned:
            rec["same_as_plain_flip"] = False
        return rec
    rec["outcome"] = "silent_change"
    rec.update(label(L, maxabs, pos, ref, out))
    if plain_aligned:
        o, b = rec["stored_offset"], rec["stored_bit"]
        rec["same_as_plain_flip"] = bool(len(pos) == 1 and pos[0] == o and int(ref[pos][0] ^ out[pos][0]) == 1 << b)
        rec["one_aligned_block"] = bool((pos // 16 == o // 16).all())
    return rec


# ---- the trials ------------------------------------------------------------------------------------------

G: dict = {}   # what forked workers inherit; the parent sets it before each pool starts


def base(c: Codec, i: int, bit: int, plain: int, stored: int) -> dict:
    return {"model": G["model"], "codec": c.id, "family": c.family, "checked": c.checked, "plain_bytes": plain,
            "stored_bytes": stored, "flip": i, "stored_offset": bit // 8, "stored_bit": bit % 8}


def draw(cid: str, stored: int, n: int) -> np.ndarray:
    """n uniform bit positions over the stored bytes; the same for a (seed, model, codec) on every run."""
    rng = np.random.default_rng([G["seed"], zlib.crc32(G["model"].encode()), zlib.crc32(cid.encode())])
    return rng.integers(stored * 8, size=n)


def set_keys(seed: int) -> None:
    """Test keys from the seed, so a rerun repeats every result. The pilot's helpers read these globals."""
    k = np.random.default_rng([seed, 0xC0DEC]).bytes(32 + 64 + 12 + 16)
    pilot.KEY32, pilot.KEY64, pilot.NONCE12, pilot.IV16 = k[:32], k[32:96], k[96:108], k[108:]


def window_decode(cid: str, blob, ws: int, we: int) -> bytes:
    """Decrypt stored bytes [ws, we) (whole sectors) with the context that range needs."""
    c = bytes(blob[ws:we])
    if cid == "aes_xts":   # one tweak per sector, = the sector number (plain64), as the pilot's _xts
        out = []
        for s in range(ws, we, SECTOR):
            d = Cipher(algorithms.AES(pilot.KEY64), modes.XTS((s // SECTOR).to_bytes(16, "little"))).decryptor()
            out.append(d.update(c[s - ws: s - ws + SECTOR]) + d.finalize())
        return b"".join(out)
    if cid == "aes_ctr":   # the counter block of unit ws/16: a 128-bit big-endian count from IV16
        ctr = (int.from_bytes(pilot.IV16, "big") + ws // 16) % (1 << 128)
        mode = modes.CTR(ctr.to_bytes(16, "big"))
    elif cid == "aes_cbc":  # a CBC block decodes with the ciphertext block before it
        mode = modes.CBC(bytes(blob[ws - 16: ws]) if ws else pilot.IV16)
    else:
        mode = modes.ECB()
    d = Cipher(algorithms.AES(pilot.KEY32), mode).decryptor()
    return d.update(c) + d.finalize()


def run_cipher(c: Codec, n: int, spot: int, log) -> tuple[list[dict], dict]:
    raw, raw_np, L, maxabs = G["raw"], G["raw_np"], G["L"], G["maxabs"]
    store, load = pilot.CIPHERS[c.pilot]
    t0 = time.time()
    blob = bytearray(store(pilot.pad(raw)))
    enc_s = time.time() - t0
    size, stored = len(raw), len(blob)
    bits = draw(c.id, stored, n)
    recs, agree = [], 0
    for i, bit in enumerate(bits.tolist()):
        o, b = divmod(bit, 8)
        sec = o // SECTOR
        ws, we = max(0, (sec - 1) * SECTOR), min(stored, (sec + 2) * SECTOR)
        blob[o] ^= 1 << b
        win = np.frombuffer(window_decode(c.id, blob, ws, we), np.uint8)
        if i < spot:   # the whole file through the pilot's decoder must give the same change
            full = np.frombuffer(load(blob), np.uint8)[:size]
            full_pos = diff_positions(full, raw_np)
            del full
        blob[o] ^= 1 << b
        ref_w = np.zeros(we - ws, np.uint8)
        k = max(0, min(we, size) - ws)
        ref_w[:k] = raw_np[ws: ws + k]
        pos = np.flatnonzero(win != ref_w) + ws
        pos = pos[pos < size]      # the sector padding past the end of the file is cut off on load
        if i < spot:
            if not np.array_equal(full_pos, pos):
                raise SystemExit(f"{c.id} flip {i}: the window decode disagrees with the full decode")
            agree += 1
        recs.append(judge(base(c, i, bit, size, stored), L, maxabs, raw_np, Patched(raw_np, ws, win), pos, True))
    log(f"  {c.id:20s} {n} flips, {time.time() - t0:.0f} s (encode {enc_s:.0f} s), spot checks {agree}/{spot} agree")
    return recs, {"model": G["model"], "codec": c.id, "plain_bytes": size, "stored_bytes": stored,
                  "flips": n, "seconds": round(time.time() - t0, 1), "spot_checks": f"{agree}/{spot}"}


def _aead_task(args) -> list[dict]:
    cid, items = args
    c, blob, load = BY_ID[cid], G["blob"], G["load"]
    raw_np, L, maxabs, size = G["raw_np"], G["L"], G["maxabs"], len(G["raw_np"])
    recs = []
    for i, bit in items:
        o, b = divmod(bit, 8)
        rec = base(c, i, bit, size, len(blob))
        blob[o] ^= 1 << b
        try:
            out = load(bytes(blob) if cid in NEEDS_BYTES else blob)
        except InvalidTag as e:   # only a failed tag check is a refusal; anything else is a bug here
            rec.update(outcome="refused", error=type(e).__name__)
        else:
            out = np.frombuffer(out, np.uint8)
            if len(out) != size:
                rec.update(outcome="silent_length", error=f"decoded {len(out)} bytes, not {size}")
            else:
                judge(rec, L, maxabs, raw_np, out, diff_positions(out, raw_np), True)
            del out
        finally:
            blob[o] ^= 1 << b
        recs.append(rec)
    return recs


def run_aead(c: Codec, n: int, workers: int, log) -> tuple[list[dict], dict]:
    store, load = pilot.CIPHERS[c.pilot]
    if c.id in NEEDS_BYTES:   # a bytes copy of the file per flip, on top of the decoder's two: fewer workers
        workers = min(workers, 2)
    t0 = time.time()
    G["blob"], G["load"] = bytearray(store(G["raw"])), load    # stored: ciphertext then the 16-byte tag
    stored = len(G["blob"])
    items = list(enumerate(draw(c.id, stored, n).tolist()))
    chunks = [(c.id, items[k::workers]) for k in range(workers)]
    with mp.get_context("fork").Pool(workers) as pool:
        recs = [r for part in pool.map(_aead_task, chunks) for r in part]
    del G["blob"], G["load"]
    log(f"  {c.id:20s} {n} flips, {time.time() - t0:.0f} s")
    return sorted(recs, key=lambda r: r["flip"]), {"model": G["model"], "codec": c.id, "plain_bytes": len(G["raw"]),
                                                   "stored_bytes": stored, "flips": n, "seconds": round(time.time() - t0, 1)}


def _limit_memory():
    """A corrupted size field must raise MemoryError, not take the machine's RAM: cap each compressor worker
    at the address space it inherited plus 4 GiB."""
    vm = next(int(line.split()[1]) * 1024 for line in open("/proc/self/status") if line.startswith("VmSize:"))
    resource.setrlimit(resource.RLIMIT_AS, (vm + (4 << 30), resource.getrlimit(resource.RLIMIT_AS)[1]))


def _encode_task(cid: str):
    s = G["slice"]
    if cid == "zstd_check_on_xts":   # a checksummed .zst file on an XTS-encrypted disk, as the pilot builds it
        comp = zstandard.ZstdCompressor(write_checksum=True).compress(s)
        return cid, pilot._xts(pilot.pad(comp), True), len(comp)
    return cid, pilot.COMPRESSORS[BY_ID[cid].pilot][0](s), None


def _compress_task(args) -> tuple[str, float, list[dict]]:
    cid, items = args
    t0 = time.time()
    c, load = BY_ID[cid], G["loaders"][cid]
    blob = bytearray(G["blobs"][cid])
    ref, L, maxabs = G["slice_np"], G["L"], G["maxabs"]
    recs = []
    for i, bit in items:
        o, b = divmod(bit, 8)
        rec = base(c, i, bit, len(ref), len(blob))
        blob[o] ^= 1 << b
        try:
            out = load(bytes(blob))
        except HARNESS_ERRORS:
            raise
        except Exception as e:   # noqa: BLE001  (each decoder raises its own type; MemoryError included)
            rec.update(outcome="refused", error=type(e).__name__)
        else:
            out = np.frombuffer(out, np.uint8)
            if len(out) != len(ref):
                rec.update(outcome="silent_length", error=f"decoded {len(out)} bytes, not {len(ref)}")
            else:
                judge(rec, L, maxabs, ref, out, diff_positions(out, ref), False)
        finally:
            blob[o] ^= 1 << b
        recs.append(rec)
    return cid, time.time() - t0, recs


def run_compressors(cs: list[Codec], n: int, slice_bytes: int, workers: int, log) -> tuple[list[dict], list[dict]]:
    t0 = time.time()
    G["slice"] = G["raw"][:slice_bytes]
    G["slice_np"] = G["raw_np"][:slice_bytes]
    with mp.get_context("fork").Pool(min(workers, len(cs))) as pool:
        enc = pool.map(_encode_task, [c.id for c in cs])
    G["blobs"] = {cid: blob for cid, blob, _ in enc}
    G["loaders"] = {c.id: pilot.COMPRESSORS[c.pilot][1] for c in cs if c.family == "compressor"}
    for cid, _, comp_len in enc:
        if cid == "zstd_check_on_xts":
            G["loaders"][cid] = lambda b, k=comp_len: pilot._zstd_load(pilot._xts(b, False)[:k])
    log(f"  compressed a {slice_bytes / MiB:.0f} MiB slice {len(cs)} ways in {time.time() - t0:.0f} s")
    tasks, per = [], 250
    for c in sorted(cs, key=lambda c: c.id not in ("bzip2", "xz")):     # the slow decoders first
        items = list(enumerate(draw(c.id, len(G["blobs"][c.id]), n).tolist()))
        tasks += [(c.id, items[k: k + per]) for k in range(0, n, per)]
    t1 = time.time()
    recs, cpu = [], dict.fromkeys((c.id for c in cs), 0.0)
    with mp.get_context("fork").Pool(workers, initializer=_limit_memory) as pool:
        for cid, secs, part in pool.imap_unordered(_compress_task, tasks):
            recs += part
            cpu[cid] += secs
    log(f"  {len(cs)} compressed formats x {n} flips, {time.time() - t1:.0f} s")
    meta = []
    for c in cs:
        blob = G["blobs"][c.id]
        flags = pilot.checksum_flags(c.pilot, blob) if c.family == "compressor" else None
        meta.append({"model": G["model"], "codec": c.id, "plain_bytes": slice_bytes, "stored_bytes": len(blob),
                     "flips": n, "seconds": round(cpu[c.id], 1), "frame_flags": flags})
    for k in ("slice", "slice_np", "blobs", "loaders"):
        del G[k]
    return sorted(recs, key=lambda r: (r["codec"], r["flip"])), meta


# ---- the summary -------------------------------------------------------------------------------------------

P4_PLAN = {"qwen2.5-1.5b-q4km": 12.4, "qwen3.5-0.8b": 47.1}         # PLAN.md section 1: XTS block overlaps a scale
SCALE_PLAN = {"qwen2.5-1.5b-q4km": 10.2, "qwen3.5-0.8b": 5.9}       # single-bit flip lands in a scale field
P4_TOLERANCE = 3.0                                                   # "within a few points", in percentage points


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def outcome_table(d: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cid in [c.id for c in CODECS if c.id in set(d.codec)]:
        x, m = d[d.codec == cid], meta[meta.codec == cid].iloc[0]
        silent = x[x.outcome == "silent_change"]
        c = BY_ID[cid]
        rows.append({
            "codec": cid + (" ✓" if c.checked else ""),
            "stored": f"{m.stored_bytes / MiB:,.1f} MiB" + (f" ({m.stored_bytes / m.plain_bytes:.3f}x)" if c.family in ("compressor", "combo") else ""),
            "flips": len(x),
            "refused": pct((x.outcome == "refused").mean()),
            "no change": pct((x.outcome == "no_change").mean()),
            "silent change": pct((x.outcome == "silent_change").mean()),
            "silent, other length": pct((x.outcome == "silent_length").mean()),
            "median bytes changed": f"{silent.bytes_changed.median():,.0f}" if len(silent) else "",
            "median weights changed": f"{silent.weights_changed.median():,.0f}" if silent.weights_changed.notna().any() else "",
            "hit a scale": pct(x.classes.fillna("").str.contains("scale").mean()),
            "hit the header": pct(x.classes.fillna("").str.contains("header").mean()),
        })
    return pd.DataFrame(rows)


def predictions(d: pd.DataFrame, info: dict) -> pd.DataFrame:
    rows = []
    for model in info["models"]:
        x, size = d[d.model == model], info["models"][model]["size"]
        chk = x[x.checked]
        bad = chk[chk.outcome != "refused"]
        if len(chk):
            ev = f"{(chk.outcome == 'refused').sum():,}/{len(chk):,} refused"
            if len(bad):
                ev += "; not refused: " + ", ".join(f"{a} {b} x{v}" for (a, b), v in bad.groupby(["codec", "outcome"]).size().items())
                ev += f"; silent changes: {(bad.outcome.str.startswith('silent')).sum()}"
            rows.append({"#": "P1", "model": model, "measured": ev, "verdict": "PASS" if not len(bad) else "FAIL"})
        ctr = x[x.codec == "aes_ctr"]
        if len(ctr):
            inf, pad = ctr[ctr.stored_offset < size], ctr[ctr.stored_offset >= size]
            ok = inf.same_as_plain_flip.fillna(False).astype(bool).all() and (pad.outcome == "no_change").all()
            ev = (f"{inf.same_as_plain_flip.fillna(False).astype(bool).sum():,}/{len(inf):,} in-file flips changed exactly the "
                  f"flipped bit; {len(pad)} in the sector padding changed nothing")
            rows.append({"#": "P2", "model": model, "measured": ev, "verdict": "PASS" if ok else "FAIL"})
        xts = x[x.codec == "aes_xts"]
        if len(xts):
            inf = xts[xts.stored_offset < size]
            one = inf.one_aligned_block.fillna(False).astype(bool)
            ok = bool(one.all()) and (inf.outcome == "silent_change").all()
            bc = inf.bytes_changed.value_counts().sort_index(ascending=False)
            ev = (f"{one.sum():,}/{len(inf):,} in-file flips changed bytes only inside the flipped bit's aligned "
                  f"16-byte block; bytes changed per flip: " + ", ".join(f"{int(k)}: {v}" for k, v in bc.items()))
            rows.append({"#": "P3", "model": model, "measured": ev, "verdict": "PASS" if ok else "FAIL"})
            share = xts.classes.fillna("").str.contains("scale").mean()
            se = math.sqrt(max(share * (1 - share), 1e-12) / len(xts))
            pred = P4_PLAN.get(model)
            exact = info["models"][model]["xts_unit_scale_share"]
            ev = (f"{pct(share)} of {len(xts):,} XTS flips changed a scale byte (95% CI {pct(max(0, share - 1.96 * se))}"
                  f"-{pct(share + 1.96 * se)}); exact share of 16-byte units overlapping a scale in this file: {pct(exact)}; "
                  + (f"plan: {pred}%" if pred is not None else "no prediction for this model"))
            verdict = ("PASS" if abs(100 * share - pred) <= P4_TOLERANCE else "FAIL") if pred is not None else "n/a"
            rows.append({"#": "P4", "model": model, "measured": ev, "verdict": verdict})
    return pd.DataFrame(rows)


def weight_table(d: pd.DataFrame) -> pd.DataFrame:
    s = d[(d.outcome == "silent_change") & d.weight_bin.notna()]
    if s.empty:
        return pd.DataFrame()
    t = s.groupby(["codec", "qtype", "weight_bin"]).size().unstack("weight_bin", fill_value=0)
    t = t[[b for b in BINS if b in t.columns]].reset_index()
    t["codec"] = pd.Categorical(t.codec, [c.id for c in CODECS])
    return t.sort_values(["codec", "qtype"]).astype({"codec": str})


def write_summary(d: pd.DataFrame, meta: pd.DataFrame, info: dict, args, out_dir: Path) -> None:
    a = info
    L = []
    L += ["# At-rest mechanism: what one flipped stored bit becomes", "",
          "Step 1 of [docs/at-rest/PLAN.md](../../../../docs/at-rest/PLAN.md) (section 3). No model was run: each "
          "flip is decoded and compared with the clean file, byte by byte and, where it changed a tensor, weight by "
          "weight with gguf-py's dequantiser. One row per flip is in `flips.csv`.", "",
          f"- **Run:** {a['date']}, commit `{a['git'].get('commit') or '?'}` on `{a['git'].get('branch') or '?'}`"
          f"{' (sim/ had uncommitted changes)' if a['git'].get('sim_dirty') else ''}; {a['seconds'] / 60:.0f} min on "
          f"{a['cpu']}, Python {platform.python_version()}, {a['versions']}.",
          "- **Command:** `" + " ".join(["python scripts/at_rest_mechanism.py", *sys.argv[1:]]) + "`",
          f"- **Flips:** one bit each, uniform over every stored bit (header, padding, tags and frames included), "
          f"drawn with replacement, seed {args.seed}. {args.flips:,} per model and codec; AEAD {args.aead_flips:,} "
          f"(each decodes the whole file); the compressors store the first {args.slice_mib} MiB of the file "
          f"(see the slice column below), since each of their flips decompresses the whole stream.",
          "- **Ciphers:** AES-256 with test keys derived from the seed. CTR/CBC/ECB/XTS encrypt the file padded to "
          "whole 4 KiB sectors (XTS: one tweak per sector, plain64), and the loader cuts the padding off again. Each "
          f"of their flips is decoded over the 3 sectors around it; the first {args.spot_checks} per codec were also "
          "decoded in full with the pilot's decoder and agreed byte for byte (see the last table). AEAD stores "
          "ciphertext then tag, unpadded.",
          "- **Checked formats** (✓ below: authenticated or checksummed, so P1 expects a refusal): AES-GCM, "
          "ChaCha20-Poly1305, gzip, zlib, bzip2, xz, zstd + checksum, lz4 + checksums, and the checksummed zstd file "
          "on an XTS disk. `aes_gcm_unverified` is GCM misused (its plaintext is consumed before the tag is checked).",
          "", "## Models", ""]
    L.append(md_table(pd.DataFrame([{
        "model": m, "sha256": v["sha256"][:12], "size": f"{v['size'] / MiB:,.1f} MiB",
        "header": f"{v['data_start'] / MiB:.2f} MiB ({pct(v['data_start'] / v['size'])})",
        "quant mix (tensor bytes)": ", ".join(f"{q} {pct(x['share'])}" for q, x in v["quant_mix"].items()),
        "compressor slice": f"{args.slice_mib} MiB = header + {(args.slice_mib * MiB - v['data_start']) / MiB:.1f} MiB of tensors",
        "bytes in a scale field": pct(v["scale_share"]),
    } for m, v in a["models"].items()])))
    L += ["", "## Predictions", "",
          "P5 and P6 (model damage per stored bit) need model runs: they are step 3's question (the `stored` where "
          "block). P1 counts any outcome other than a refusal as a failure, as PLAN.md words it, including flips "
          "that decoded to the clean bytes; the evidence column says how many were silent changes.", ""]
    L.append(md_table(predictions(d, a)))
    for model in a["models"]:
        x = d[d.model == model]
        L += ["", f"## {model}", "", "### Outcome per codec", "",
              "Shares are of all flips of the codec. *Hit a scale* / *hit the header*: the decoded file changed "
              "at least one byte there.", ""]
        L.append(md_table(outcome_table(x, meta[meta.model == model])))
        ctr = x[x.codec == "aes_ctr"]
        if len(ctr):
            L += ["", f"An AES-CTR flip is a plain flip of the file (P2), so its scale share is the plain one: "
                      f"{pct(ctr.classes.fillna('').str.contains('scale').mean())} of {len(ctr):,} flips; "
                      f"{pct(a['models'][model]['scale_share'])} of this file's bytes are in a scale field "
                      + (f"(PLAN.md section 1: {SCALE_PLAN[model]}%)." if model in SCALE_PLAN else "(no PLAN.md figure).")]
        w = weight_table(x)
        if not w.empty:
            L += ["", "### Silent changes at the weight level", "",
                  "Flips that decoded without an error to other bytes, by the qtype they changed and the largest "
                  "changed weight relative to its tensor's clean max |w| (`unchanged`: the bytes changed, no "
                  "dequantised weight did). Header-only changes have no qtype and are not counted here.", ""]
            L.append(md_table(w))
    L += ["", "## Codec details", ""]
    mt = meta.copy()
    mt["stored_bytes"] = mt.stored_bytes.map("{:,}".format)
    mt["plain_bytes"] = mt.plain_bytes.map("{:,}".format)
    cols = [c for c in ["model", "codec", "plain_bytes", "stored_bytes", "flips", "seconds", "spot_checks", "frame_flags"] if c in mt]
    L.append(md_table(mt[cols]))
    L += ["", "`seconds`: wall time of the codec's encode and flips; for the compressors, the decode time of their "
              "flips summed over the parallel workers. `frame_flags`: the checksum bits the pilot reads from a zstd "
              "or lz4 frame header.",
          "", "Step 2 (a real LUKS2 container, with and without `--integrity`) is run by hand in the VM; its record "
          "goes next to this file as `luks.md`.", ""]
    (out_dir / "summary.md").write_text("\n".join(L), encoding="utf-8")


# ---- main ---------------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="+", default=RESULT_MODELS)
    ap.add_argument("--codecs", nargs="+", choices=list(BY_ID), help="default: all")
    ap.add_argument("--flips", type=int, default=2000)
    ap.add_argument("--aead-flips", type=int, default=200)
    ap.add_argument("--slice-mib", type=int, default=32)
    ap.add_argument("--spot-checks", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--aead-workers", type=int, default=3, help="each holds about two copies of the model")
    ap.add_argument("--out", type=Path, help="default: sim/results/at_rest_mechanism/<date>")
    args = ap.parse_args()
    cs = [c for c in CODECS if not args.codecs or c.id in args.codecs]
    t_start = time.time()
    date = time.strftime("%Y-%m-%d")
    out_dir = args.out or config.RESULTS / "at_rest_mechanism" / date
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} isn't empty; pass --out")
    out_dir.mkdir(parents=True, exist_ok=True)

    def log(s):
        print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)

    set_keys(args.seed)
    G["seed"] = args.seed
    models_cfg = config.load_models()
    info = {"date": date, "git": environment.git(), "models": {},
            "cpu": environment._cpu()["model"],
            "versions": ", ".join(f"{p} {metadata.version(p)}" for p in ("cryptography", "zstandard", "lz4", "brotli", "gguf", "numpy"))}
    records, meta = [], []
    for model in args.models:
        path = config.model_path(model)
        cfg = models_cfg[model]
        log(f"{model}: reading and hashing {path}")
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != cfg.sha256:
            raise SystemExit(f"{path}: sha256 {sha} isn't the pinned {cfg.sha256}; run `cdogsim fetch {model}`")
        raw_np = np.frombuffer(raw, np.uint8)
        gmap = GGUFMap.load(path)
        L = Layout(gmap, len(raw))
        log(f"{model}: per-tensor max |w|")
        maxabs = tensor_maxabs(model, sha, raw_np, L)
        G.update(model=model, raw=raw, raw_np=raw_np, L=L, maxabs=maxabs)
        info["models"][model] = {"sha256": sha, "size": len(raw), "data_start": L.data_start,
                                 "quant_mix": gmap.quant_mix(), "scale_share": L.scale_share(),
                                 "xts_unit_scale_share": L.unit_scale_share(len(raw) + (-len(raw) % SECTOR))}
        for c in [c for c in cs if c.family == "cipher"]:
            r, m = run_cipher(c, args.flips, args.spot_checks, log)
            records += r
            meta.append(m)
            gc.collect()
        for c in [c for c in cs if c.family == "aead"]:
            r, m = run_aead(c, args.aead_flips, args.aead_workers, log)
            records += r
            meta.append(m)
            gc.collect()
        comp = [c for c in cs if c.family in ("compressor", "combo")]
        if comp:
            r, m = run_compressors(comp, args.flips, args.slice_mib * MiB, args.workers, log)
            records += r
            meta += m
        G.clear()
        G["seed"] = args.seed
        del raw, raw_np, L, gmap
        gc.collect()

    info["seconds"] = time.time() - t_start
    with open(out_dir / "flips.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS, extrasaction="raise")
        w.writeheader()
        w.writerows(records)
    d = pd.read_csv(out_dir / "flips.csv")
    write_summary(d, pd.DataFrame(meta), info, args, out_dir)
    log(f"wrote {out_dir / 'flips.csv'} ({len(d):,} rows) and summary.md in {info['seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()
