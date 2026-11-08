#!/usr/bin/env python3
"""
bitflip_at_rest_pilot.py - what does ONE bit flip in an *encrypted* or *compressed*
model file turn into, once the file is decrypted / decompressed and loaded?

Pilot harness (synthetic tensors). The cdogsim `where: stored` block reuses the
encode/decode helpers here; this script is the standalone format-behaviour probe
behind docs/at-rest/PLAN.md step 1.

For every storage transform below, the script encrypts/compresses a weight
tensor once, then repeatedly flips one uniformly random bit of the stored bytes,
decrypts/decompresses, and classifies the outcome:

  * load refused   - decryption or decompression raised an error
  * no change      - output identical to the original
  * silent change  - output differs, no error raised. Then the corrupted
                     weights are dequantised (official gguf-py reference
                     dequantiser for Q4_K) and binned by the largest corrupted
                     |w| relative to the tensor's original max |w|.

Payloads
  * Q4_K tensor  (llama.cpp k-quant, 144-byte super-blocks of 256 weights)
  * BF16 tensor  (Hugging Face safetensors-style storage)
  Default: synthetic N(0, 0.02) weights, Q4_K-quantised by a simplified
  quantiser that writes the exact ggml block_q4_K byte layout.
  --gguf model.gguf : use the first Q4_K tensor of a real GGUF file instead.

Usage
  python3 bitflip_at_rest_pilot.py [--trials 1000] [--seed 0] [--gguf model.gguf]
                                   [--max-bytes 1048576] [--out results.json]

Requires: numpy cryptography zstandard lz4 brotli gguf
"""
import argparse
import bz2
import gzip
import json
import lzma
import os
import resource
import time
import zlib

import numpy as np
import brotli
import lz4.frame
import zstandard
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from gguf import GGMLQuantizationType, quants

Q4K_BYTES = 144          # sizeof(block_q4_K)
Q4K_WEIGHTS = 256        # QK_K
SECTOR = 4096            # disk-encryption data unit (dm-crypt / BitLocker sector)

# --------------------------------------------------------------------------
# Payloads
# --------------------------------------------------------------------------

def quantize_q4_k(w: np.ndarray) -> np.ndarray:
    """Simplified Q4_K quantiser (min/max per 32-weight sub-block, no search),
    writing the exact ggml block_q4_K layout: d(f16) dmin(f16) scales[12] qs[128]."""
    w = w.reshape(-1, 8, 32).astype(np.float32)
    nb = w.shape[0]
    lo = np.minimum(w.min(axis=2), 0.0)                 # ggml clamps min to <= 0
    scale = (w.max(axis=2) - lo) / 15.0
    d16 = (scale.max(axis=1) / 63.0).astype(np.float16)
    dm16 = ((-lo).max(axis=1) / 63.0).astype(np.float16)
    d, dm = d16.astype(np.float32), dm16.astype(np.float32)
    sc = np.clip(np.round(scale / np.where(d == 0, 1, d)[:, None]), 0, 63).astype(np.uint8)
    m = np.clip(np.round(-lo / np.where(dm == 0, 1, dm)[:, None]), 0, 63).astype(np.uint8)
    eff_s = d[:, None] * sc
    eff_m = dm[:, None] * m
    q = np.round((w + eff_m[..., None]) / np.where(eff_s == 0, 1, eff_s)[..., None])
    q = np.clip(np.where(eff_s[..., None] == 0, 0, q), 0, 15).astype(np.uint8)
    s = np.zeros((nb, 12), np.uint8)                    # see get_scale_min_k4()
    s[:, 0:4] = (sc[:, 0:4] & 63) | ((sc[:, 4:8] >> 4) << 6)
    s[:, 4:8] = (m[:, 0:4] & 63) | ((m[:, 4:8] >> 4) << 6)
    s[:, 8:12] = (sc[:, 4:8] & 0xF) | ((m[:, 4:8] & 0xF) << 4)
    qs = (q[:, 0::2, :] | (q[:, 1::2, :] << 4)).reshape(nb, 128)
    return np.concatenate([d16.view(np.uint8).reshape(nb, 2),
                           dm16.view(np.uint8).reshape(nb, 2), s, qs], axis=1)


def deq_q4k(blocks_u8: np.ndarray) -> np.ndarray:
    """(n,144) uint8 -> (n,256) float32 via gguf-py's reference dequantiser."""
    with np.errstate(all="ignore"):
        return quants.dequantize(blocks_u8, GGMLQuantizationType.Q4_K).astype(np.float32)


def deq_bf16(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


class Payload:
    def __init__(self, name, raw: bytes, unit: int, deq):
        self.name, self.raw, self.unit, self.deq = name, raw, unit, deq
        self.arr = np.frombuffer(raw, np.uint8)
        full = self._deq_units(self.arr, np.arange(len(raw) // unit))
        self.maxabs = float(np.nanmax(np.abs(full)))

    def _deq_units(self, arr, idx):
        if self.unit == Q4K_BYTES:
            return self.deq(arr.reshape(-1, Q4K_BYTES)[idx])
        return self.deq(arr.view(np.uint16)[idx])

    def classify(self, new: bytes) -> dict:
        """Compare corrupted plaintext with the original, at the weight level."""
        b = np.frombuffer(new, np.uint8)
        if len(b) != len(self.arr):
            return {"cat": "silent: length changed"}
        diff = np.nonzero(b != self.arr)[0]
        if diff.size == 0:
            return {"cat": "no change"}
        units = np.unique(diff // self.unit)
        old_w = self._deq_units(self.arr, units)
        new_w = self._deq_units(b, units)
        changed = old_w != new_w
        n_changed = int(np.count_nonzero(changed | np.isnan(new_w)))
        if not np.all(np.isfinite(new_w)):
            cat = "NaN/Inf weights"
        else:
            r = float(np.max(np.abs(new_w))) / self.maxabs
            cat = ("|w| <= 2x max" if r <= 2 else
                   "|w| 2-100x max" if r <= 100 else "|w| > 100x max")
        return {"cat": cat, "bytes": int(diff.size), "weights": n_changed}


def make_payloads(args):
    rng = np.random.default_rng(args.seed)
    w = rng.normal(0, 0.02, size=(128, 4096)).astype(np.float32)
    if args.gguf:
        from gguf import GGUFReader
        rd = GGUFReader(args.gguf)
        t = next(t for t in rd.tensors if t.tensor_type == GGMLQuantizationType.Q4_K)
        raw = bytes(np.asarray(t.data).reshape(-1)[: args.max_bytes // Q4K_BYTES * Q4K_BYTES])
        q4 = Payload(f"Q4_K tensor '{t.name}' from {os.path.basename(args.gguf)}",
                     raw, Q4K_BYTES, deq_q4k)
    else:
        q4 = Payload("Q4_K tensor (synthetic 128x4096)", quantize_q4_k(w).tobytes(),
                     Q4K_BYTES, deq_q4k)
        rel = np.sqrt(np.mean((deq_q4k(q4.arr.reshape(-1, 144)).reshape(w.shape) - w) ** 2)) / 0.02
        print(f"[check] Q4_K round-trip relative RMSE = {rel:.3f} (sanity: should be ~0.1)")
    bf = Payload("BF16 tensor (synthetic 128x4096)",
                 (w.view(np.uint32) >> 16).astype(np.uint16).tobytes(), 2, deq_bf16)
    return [q4, bf]

# --------------------------------------------------------------------------
# Storage transforms: name -> (store(raw) -> blob, load(blob) -> raw)
# --------------------------------------------------------------------------

KEY32, KEY64 = os.urandom(32), os.urandom(64)
NONCE12, IV16 = os.urandom(12), os.urandom(16)


def pad(raw):          # pad to whole sectors so every mode sees the same layout
    return raw + b"\0" * (-len(raw) % SECTOR)


def _ecb(raw, enc):
    c = Cipher(algorithms.AES(KEY32), modes.ECB())
    o = c.encryptor() if enc else c.decryptor()
    return o.update(raw) + o.finalize()


def _cbc(raw, enc):
    c = Cipher(algorithms.AES(KEY32), modes.CBC(IV16))
    o = c.encryptor() if enc else c.decryptor()
    return o.update(raw) + o.finalize()


def _ctr(raw, enc):
    o = Cipher(algorithms.AES(KEY32), modes.CTR(IV16)).encryptor()
    return o.update(raw) + o.finalize()


def _xts(raw, enc):    # AES-XTS per 4096-byte sector, tweak = sector number (plain64)
    out = []
    for i in range(0, len(raw), SECTOR):
        c = Cipher(algorithms.AES(KEY64), modes.XTS((i // SECTOR).to_bytes(16, "little")))
        o = c.encryptor() if enc else c.decryptor()
        out.append(o.update(raw[i:i + SECTOR]) + o.finalize())
    return b"".join(out)


def _gcm_stream_unverified(blob):
    """GCM decrypted with the streaming API, *using* update() output before
    finalize() checks the tag (release of unverified plaintext)."""
    ct, tag = blob[:-16], blob[-16:]
    d = Cipher(algorithms.AES(KEY32), modes.GCM(IV16, tag)).decryptor()
    pt = d.update(ct)
    try:
        d.finalize()
    except InvalidTag:
        pass                                  # the bug: plaintext already consumed
    return pt


def _gcm_store(raw):
    e = Cipher(algorithms.AES(KEY32), modes.GCM(IV16)).encryptor()
    ct = e.update(raw) + e.finalize()
    return ct + e.tag


CIPHERS = {
    "AES-CTR (no auth)": (lambda r: _ctr(r, True), lambda b: _ctr(b, False)),
    "AES-CBC (no auth)": (lambda r: _cbc(r, True), lambda b: _cbc(b, False)),
    "AES-ECB (no auth)": (lambda r: _ecb(r, True), lambda b: _ecb(b, False)),
    "AES-XTS (BitLocker/LUKS default)": (lambda r: _xts(r, True), lambda b: _xts(b, False)),
    "AES-GCM (AEAD)": (lambda r: AESGCM(KEY32).encrypt(NONCE12, r, None),
                       lambda b: AESGCM(KEY32).decrypt(NONCE12, b, None)),
    "ChaCha20-Poly1305 (AEAD)": (lambda r: ChaCha20Poly1305(KEY32).encrypt(NONCE12, r, None),
                                 lambda b: ChaCha20Poly1305(KEY32).decrypt(NONCE12, b, None)),
    "AES-GCM, plaintext used before tag check": (_gcm_store, _gcm_stream_unverified),
}


def _zstd_load(b):
    o = zstandard.ZstdDecompressor().decompressobj()   # streaming: no prealloc
    out = o.decompress(b)
    if not o.eof:
        raise ValueError("zstd: frame incomplete")
    return out


COMPRESSORS = {
    "gzip (CRC-32)": (lambda r: gzip.compress(r, mtime=0), gzip.decompress),
    "zlib (Adler-32)": (zlib.compress, zlib.decompress),
    "raw DEFLATE (no check)": (lambda r: (lambda c: c.compress(r) + c.flush())(zlib.compressobj(wbits=-15)),
                               lambda b: zlib.decompress(b, wbits=-15)),
    "bzip2 (CRC-32/block)": (bz2.compress, bz2.decompress),
    "xz (CRC-64 default)": (lzma.compress, lzma.decompress),
    "zstd, python default": (lambda r: zstandard.ZstdCompressor().compress(r), _zstd_load),
    "zstd + checksum (CLI default)": (lambda r: zstandard.ZstdCompressor(write_checksum=True).compress(r), _zstd_load),
    "lz4 frame, python default": (lz4.frame.compress, lz4.frame.decompress),
    "lz4 frame + checksums": (lambda r: lz4.frame.compress(r, content_checksum=True, block_checksum=True),
                              lz4.frame.decompress),
    "brotli (no check)": (brotli.compress, brotli.decompress),
}

# --------------------------------------------------------------------------
# Trials
# --------------------------------------------------------------------------

def run(payload, store, load, trials, rng, plain=None, exact_length=False):
    """plain: bytes the loader should give back (defaults to payload.raw).
    exact_length: output must have exactly len(payload.raw) bytes (decompressors);
    otherwise trailing sector padding added before encryption is ignored."""
    plain = payload.raw if plain is None else plain
    blob = store(plain)
    counts, sizes = {}, []
    t0 = time.time()
    for _ in range(trials):
        bit = int(rng.integers(len(blob) * 8))
        b = bytearray(blob)
        b[bit // 8] ^= 1 << (bit % 8)
        try:
            out = load(bytes(b))
        except (Exception, MemoryError):
            res = {"cat": "load refused (error)"}
        else:
            if exact_length and len(out) != len(payload.raw):
                res = {"cat": "silent: length changed"}
            else:
                res = payload.classify(out[: len(payload.raw)])
        counts[res["cat"]] = counts.get(res["cat"], 0) + 1
        if "bytes" in res:
            sizes.append(res["weights"])
    return {"stored_bytes": len(blob), "counts": counts,
            "median_weights_changed": float(np.median(sizes)) if sizes else None,
            "seconds": round(time.time() - t0, 1)}


def checksum_flags(name, blob):
    if name.startswith("zstd"):
        return bool(blob[4] & 0x04)          # Frame_Header_Descriptor bit 2
    if name.startswith("lz4"):
        return {"content": bool(blob[4] & 0x04), "block": bool(blob[4] & 0x10)}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gguf")
    ap.add_argument("--max-bytes", type=int, default=1 << 20)
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()
    resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))   # corrupted size fields -> MemoryError, not OOM
    rng = np.random.default_rng(args.seed + 1)
    results = {"trials_per_cell": args.trials, "payloads": {}}

    for p in make_payloads(args):
        print(f"\n=== {p.name}: {len(p.raw):,} bytes, max|w| = {p.maxabs:.4g} ===")
        pr = results["payloads"][p.name] = {"bytes": len(p.raw), "max_abs_w": p.maxabs,
                                            "ciphers": {}, "compressors": {}, "combos": {}}
        padded = pad(p.raw)
        for name, (st, ld) in CIPHERS.items():
            r = run(p, st, ld, args.trials, rng, plain=padded)
            pr["ciphers"][name] = r
            print(f"  {name:42s} {r['counts']}  median weights hit={r['median_weights_changed']}")
        for name, (st, ld) in COMPRESSORS.items():
            r = run(p, st, ld, args.trials, rng, exact_length=True)
            r["ratio"] = round(r["stored_bytes"] / len(p.raw), 3)
            r["checksum_flags"] = checksum_flags(name, st(p.raw[:65536]))
            pr["compressors"][name] = r
            print(f"  {name:42s} ratio={r['ratio']:.3f} flags={r['checksum_flags']} {r['counts']}")
        # compressed file stored on an XTS-encrypted disk (e.g. a .zst on BitLocker)
        comp = zstandard.ZstdCompressor(write_checksum=True).compress(p.raw)
        r = run(p, lambda raw: _xts(pad(comp), True),
                lambda b: _zstd_load(_xts(b, False)[: len(comp)]),
                args.trials, rng, exact_length=True)
        pr["combos"]["zstd+checksum file on AES-XTS disk"] = r
        print(f"  {'zstd+checksum file on AES-XTS disk':42s} {r['counts']}")

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
