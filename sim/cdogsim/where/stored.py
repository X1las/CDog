"""`where: stored`: flip the model as it is stored at rest, encrypted or compressed, then decode it for the backend.

Step 3 of docs/at-rest/PLAN.md. Each worker encodes the pristine GGUF once per session into a blob beside its
scratch copies (`<model>_w<N>_<codec>.stored`) and keeps a decoded copy for the backend
(`<model>_w<N>_<codec>.gguf`). Per condition:

  apply(bits)   flips the bits in the blob (journalled first, as `file` does), decodes it, and writes the bytes
                that came out different from the pristine file into the decoded copy. When the decoder refuses
                (bad tag, checksum, framing), the copy is left alone and `path` points at a file no backend can
                load: the measures record `load_failed`, and the `decode_status` measure says it was a refusal.
  restore(p)    puts the old bytes of the decoded copy and of the blob back.

Decision D1: the attack draws over the stored bytes, not over the tensors. `attack_map` offers it one pseudo-
tensor, `(stored)`, covering the whole blob (header, padding, tag and frame bytes included), so `random_bits`
draws uniformly over it. What a flip became is known only after decoding: `last_decode` holds the offsets of the
decoded file that changed, with their old and new bytes, and `decode_status` labels them against the pristine
tensor map. This bends design.md's "an attack only chooses bits": here the where block also reports what the
chosen bits turned into.

Codecs (AES-256 under fixed test keys, since this measures integrity, not secrecy):
  plain       the file as it is: a flip of it is a `where: file` flip of the same byte (the regression guard)
  aes_ctr     AES-CTR over the file, no authentication
  aes_xts     AES-XTS in 4 KiB sectors, tweak = the sector number (dm-crypt's plain64, LUKS2's default cipher)
  aes_gcm     AES-GCM over the file with its 16-byte tag after it: authenticated, so every flip is refused
  zstd        zstd level 3 with the content size in the frame, no checksum
  zstd_check  the same with the frame checksum (the zstd CLI's default)

plain, aes_ctr and aes_xts decode each unit (a byte, a 16-byte block, a sector) from its own stored bytes alone,
so only the units holding a flip are decoded: exact, and the tests compare it with a whole decode. aes_gcm and
the zstd codecs decode the whole blob every condition; nothing GCM decrypts is used before its tag checks out.
Each session decodes the clean blob once and refuses to start unless it gives back the pristine file.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import zstandard
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from pydantic import BaseModel, ConfigDict, Field

from ..blocks import BitSpec, Finding, Where
from ..gguf.map import GGUFMap, TensorInfo
from ..registry import register

GiB = 2**30
SECTOR = 4096                   # the disk-encryption data unit
CHUNK = 16 << 20                # streaming size: a multiple of SECTOR
_KEY = hashlib.sha512(b"cdogsim at-rest test key: not a secret").digest()
KEY32, KEY64 = _KEY[:32], _KEY  # AES-256; XTS takes two AES-256 keys (the halves differ, as XTS requires)
IV16 = hashlib.sha256(b"cdogsim at-rest initial counter").digest()[:16]
NONCE12 = IV16[:12]
UNIT = {"plain": 1, "aes_ctr": 16, "aes_xts": SECTOR}   # codecs that decode each unit from its own bytes
REFUSING = ("aes_gcm", "zstd_check")                    # every flip of the stored bytes should be refused
REFUSALS = (InvalidTag, zstandard.ZstdError, MemoryError)
STORED_TENSOR = "(stored)"
MAX_DIFF = 64 << 20             # changed bytes kept in memory; past it the decoded copy is rewritten whole
SENTINEL = b"NOT A GGUF FILE: where: stored refused to decode the flipped model\n"
Codec = Literal["plain", "aes_ctr", "aes_xts", "aes_gcm", "zstd", "zstd_check"]


def _xts(key_offset_sector: int, data: bytes, encrypt: bool) -> bytes:
    """AES-XTS over whole sectors, the first one being sector number `key_offset_sector`."""
    out = []
    for k in range(0, len(data), SECTOR):
        c = Cipher(algorithms.AES(KEY64), modes.XTS((key_offset_sector + k // SECTOR).to_bytes(16, "little")))
        o = c.encryptor() if encrypt else c.decryptor()
        out.append(o.update(data[k: k + SECTOR]) + o.finalize())
    return b"".join(out)


def _ctr(start: int):
    """The AES-CTR cipher whose counter starts at the 16-byte block holding `start` (a multiple of 16)."""
    counter = (int.from_bytes(IV16, "big") + start // 16) % (1 << 128)
    return Cipher(algorithms.AES(KEY32), modes.CTR(counter.to_bytes(16, "big")))


def encode(src: Path, dst: Path, codec: str) -> None:
    """Store `src` as `codec` in `dst`, streaming (the models are up to a few GB)."""
    tmp = dst.with_name(dst.name + ".tmp")
    size = src.stat().st_size
    with open(src, "rb") as f, open(tmp, "wb") as g:
        if codec == "plain":
            shutil.copyfileobj(f, g, CHUNK)
        elif codec in ("zstd", "zstd_check"):
            zstandard.ZstdCompressor(level=3, write_checksum=codec == "zstd_check").copy_stream(f, g, size=size)
        elif codec == "aes_ctr":
            e = _ctr(0).encryptor()
            while data := f.read(CHUNK):
                g.write(e.update(data))
            g.write(e.finalize())
        elif codec == "aes_gcm":
            e = Cipher(algorithms.AES(KEY32), modes.GCM(NONCE12)).encryptor()
            while data := f.read(CHUNK):
                g.write(e.update(data))
            g.write(e.finalize())
            g.write(e.tag)
        elif codec == "aes_xts":   # the last sector padded with zeros, as on a disk
            pos = 0
            while data := f.read(CHUNK):
                data += b"\0" * (-len(data) % SECTOR)
                g.write(_xts(pos // SECTOR, data, True))
                pos += len(data)
        else:
            raise ValueError(f"no codec {codec!r}")
    tmp.replace(dst)


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@dataclass
class Decode:
    """What decoding the blob gave, against the pristine file."""
    status: str                                    # ok | refused | length_changed
    error: str = ""
    positions: np.ndarray | None = None            # changed offsets of the decoded file (None: too many to keep)
    new: np.ndarray | None = None                  # their decoded bytes
    old: np.ndarray | None = None                  # their pristine bytes
    n_changed: int = 0                             # changed bytes within the pristine length
    length: int | None = None                      # decoded length
    seconds: float = 0.0
    rewrite: bool = False                          # the decoded copy is written whole (length change, many changes)

    def record(self, codec: str, stored_bytes: int) -> dict:
        return {"codec": codec, "status": self.status, "error": self.error, "positions": self.positions,
                "new": self.new, "old": self.old, "n_changed": self.n_changed, "length": self.length,
                "stored_bytes": stored_bytes, "decode_s": round(self.seconds, 3)}


@register("where", "stored")
class StoredWhere(Where):
    """The model as stored at rest, encrypted or compressed: flips of the stored bytes, decoded for the backend."""

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")
        codec: Codec = Field(description="How the file is stored: plain (as is), aes_ctr, aes_xts (LUKS2's default "
                                         "cipher), aes_gcm (authenticated), zstd (no checksum), zstd_check (frame checksum)")

    def __init__(self, pristine: Path, scratch: Path, backend=None, p: "StoredWhere.Params | None" = None):
        self.p = p or self.Params(codec="plain")
        self.codec, self.pristine, self.backend = self.p.codec, Path(pristine), backend
        base = Path(scratch)
        stem = f"{base.stem}_{self.codec}"
        self.scratch = base.with_name(stem + base.suffix)          # the decoded copy the backend loads
        self.blob_path = base.with_name(stem + ".stored")
        self.sentinel = base.with_name(stem + "_refused.gguf")
        self.journal = self.scratch.with_suffix(self.scratch.suffix + ".undo")
        self.lock_path = self.scratch.with_suffix(self.scratch.suffix + ".lock")
        self.size = self.pristine.stat().st_size
        self.last_decode, self._refused, self._scratch_patch = None, False, None
        self._fh = self._blob = self._pf = None
        self._locked = False
        self.scratch.parent.mkdir(parents=True, exist_ok=True)
        self._lock_fh = open(self.lock_path, "a+b")
        try:
            try:
                fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as e:
                raise RuntimeError(f"stored copy is already in use: {self.scratch}") from e
            self._locked = True
            if not self.scratch.exists() or self.scratch.stat().st_size != self.size or self.journal.exists():
                shutil.copyfile(self.pristine, self.scratch)   # a run died mid-condition: start from the pristine file
                self.journal.unlink(missing_ok=True)
            self.sentinel.write_bytes(SENTINEL)
            t0 = time.time()
            encode(self.pristine, self.blob_path, self.codec)  # every session: the blob never outlives its keys or code
            self.blob_size = self.blob_path.stat().st_size
            self._blob_sha = _sha256(self.blob_path)
            self._fh, self._blob, self._pf = open(self.scratch, "r+b"), open(self.blob_path, "r+b"), open(self.pristine, "rb")
            clean = self.decode_all()
            if clean.status != "ok" or clean.n_changed or clean.length != self.size:
                raise RuntimeError(f"stored {self.codec}: the clean blob doesn't decode to {self.pristine} "
                                   f"({clean.status} {clean.error}, {clean.n_changed} bytes differ)")
            if not self._decoded_is_pristine():
                raise RuntimeError(f"stored copy {self.scratch} differs from {self.pristine}; delete it and retry")
            self.setup_s = time.time() - t0
        except BaseException:
            self.close()
            raise

    # ---- the session ------------------------------------------------------------------------------------

    @property
    def path(self) -> Path:
        return self.sentinel if self._refused else self.scratch

    def attack_map(self, gmap) -> GGUFMap:
        stored = TensorInfo(STORED_TENSOR, "I8", (self.blob_size,), self.blob_size, 0, None, "stored", True)
        return GGUFMap(gmap.path, gmap.arch, gmap.n_layers, gmap.n_vocab, (stored,))

    def apply(self, bits: list[BitSpec]):
        if self.journal.exists():
            raise RuntimeError(f"stored copy {self.scratch} still holds flips that couldn't be restored; "
                               f"start the run again to roll them back")
        self._refused, self._scratch_patch = False, None
        if not bits:
            self.last_decode = Decode("ok", positions=np.zeros(0, np.int64), new=np.zeros(0, np.uint8),
                                      old=np.zeros(0, np.uint8), length=self.size).record(self.codec, self.blob_size)
            return []
        mask: dict[int, int] = {}
        for b in bits:
            if not 0 <= b.byte_offset < self.blob_size:
                raise ValueError(f"byte offset {b.byte_offset} is outside the stored file ({self.blob_size} bytes)")
            mask[b.byte_offset] = mask.get(b.byte_offset, 0) ^ (1 << b.bit_in_byte)
        patch = []
        for off in sorted(mask):
            self._blob.seek(off)
            patch.append((off, self._blob.read(1)[0]))
        self._write_journal(patch)                    # journal first, so any write can be undone
        try:
            for off, old in patch:
                self._blob.seek(off)
                self._blob.write(bytes([old ^ mask[off]]))
            self._blob.flush()
            t0 = time.time()
            d = self._decode_units(sorted(o for o, m in mask.items() if m)) if self.codec in UNIT else self.decode_all()
            if d.status == "refused":
                self._refused = True
            elif d.rewrite:
                self._scratch_patch = "whole"
                self._write_journal(patch)
                self._rewrite_decoded()
            elif d.n_changed:
                self._write_decoded(d, patch)
            d.seconds = time.time() - t0
        except BaseException:
            self.restore(patch)   # the caller gets no patch; if this fails too, the journal stays
            raise
        self.last_decode = d.record(self.codec, self.blob_size)
        return patch

    def restore(self, patch) -> None:
        sp = self._scratch_patch
        if sp == "whole":
            self._fh.seek(0)
            self._pf.seek(0)
            shutil.copyfileobj(self._pf, self._fh, CHUNK)
            self._fh.truncate(self.size)
        elif sp:
            for start, old in sp:
                self._fh.seek(start)
                self._fh.write(old)
        self._fh.flush()
        for off, old in reversed(patch or []):
            self._blob.seek(off)
            self._blob.write(bytes([old]))
        self._blob.flush()
        self._scratch_patch, self._refused, self.last_decode = None, False, None
        self.journal.unlink(missing_ok=True)

    def verify_clean(self) -> bool:
        """The decoded copy equals the pristine file and the blob equals the clean encoding (a full read of both)."""
        self._fh.flush()
        self._blob.flush()
        return not self._refused and self._decoded_is_pristine() and _sha256(self.blob_path) == self._blob_sha

    def close(self) -> None:
        for name in ("_fh", "_blob", "_pf"):
            fh = getattr(self, name, None)
            if fh is not None:
                fh.close()
                setattr(self, name, None)
        if getattr(self, "_locked", False):
            self.blob_path.unlink(missing_ok=True)    # remade by the next session: no need to keep a model-sized file
            self._locked = False
        if getattr(self, "_lock_fh", None) is not None:
            self._lock_fh.close()
            self._lock_fh = None

    # ---- decoding ---------------------------------------------------------------------------------------

    def _units(self, start: int, data: bytes) -> bytes:
        """Decode stored bytes starting at `start`, a multiple of the codec's unit."""
        if self.codec == "plain":
            return bytes(data)
        if self.codec == "aes_ctr":
            d = _ctr(start).decryptor()
            return d.update(data) + d.finalize()
        return _xts(start // SECTOR, data, False)

    def _decode_units(self, offsets: list[int]) -> Decode:
        """Decode only the units holding a flip; every other unit decodes to its pristine bytes."""
        u = UNIT[self.codec]
        pos, new, old = [], [], []
        for unit in sorted({o // u for o in offsets}):
            s = unit * u
            if s >= self.size:      # XTS padding past the end of the file: cut off on load
                continue
            self._blob.seek(s)
            out = np.frombuffer(self._units(s, self._blob.read(u)), np.uint8)[: self.size - s]
            self._pf.seek(s)
            ref = np.frombuffer(self._pf.read(len(out)), np.uint8)
            d = np.flatnonzero(out != ref)
            pos.append(d + s)
            new.append(out[d])
            old.append(ref[d])
        cat = (lambda xs, t: np.concatenate(xs) if xs else np.zeros(0, t))
        p = cat(pos, np.int64)
        return Decode("ok", positions=p, new=cat(new, np.uint8), old=cat(old, np.uint8), n_changed=len(p), length=self.size)

    def _stream(self):
        """The decoded file, in chunks. Raises one of REFUSALS when the decoder refuses."""
        self._blob.seek(0)
        if self.codec in UNIT:
            pos = 0
            while pos < self.size and (data := self._blob.read(CHUNK)):
                yield self._units(pos, data)[: self.size - pos]
                pos += len(data)
        elif self.codec == "aes_gcm":
            n = self.blob_size - 16
            if n < 0:
                raise InvalidTag()
            self._blob.seek(n)
            tag = self._blob.read(16)
            self._blob.seek(0)
            d = Cipher(algorithms.AES(KEY32), modes.GCM(NONCE12, tag)).decryptor()
            while n > 0 and (data := self._blob.read(min(CHUNK, n))):
                n -= len(data)
                yield d.update(data)     # compared only; written to the copy after finalize() passes
            d.finalize()                 # InvalidTag: refused
        else:
            dobj = zstandard.ZstdDecompressor().decompressobj()
            while not dobj.eof:          # bytes after the frame stay unread, as step 1's loader left them
                data = self._blob.read(CHUNK)
                if not data:
                    raise zstandard.ZstdError("frame incomplete: the stored file ended first")
                if out := dobj.decompress(data):
                    yield out

    def decode_all(self) -> Decode:
        """Decode the whole blob, comparing it with the pristine file as it goes."""
        t0 = time.time()
        pos_, new_, old_, n, at, keep = [], [], [], 0, 0, True
        self._pf.seek(0)
        try:
            for out in self._stream():
                a = np.frombuffer(out, np.uint8)
                ref = np.frombuffer(self._pf.read(len(a)) if at < self.size else b"", np.uint8)
                d = np.flatnonzero(a[: len(ref)] != ref)
                n += len(d)
                keep = keep and n <= MAX_DIFF
                if keep and len(d):
                    pos_.append(d + at)
                    new_.append(a[d])
                    old_.append(ref[d])
                at += len(a)
                if at > 2 * self.size:
                    return Decode("refused", error="decoded past twice the file's size", seconds=time.time() - t0)
        except REFUSALS as e:
            return Decode("refused", error=f"{type(e).__name__}: {e}"[:200], seconds=time.time() - t0)
        status = "ok" if at == self.size else "length_changed"
        cat = (lambda xs, t: np.concatenate(xs) if xs else np.zeros(0, t))
        return Decode(status, positions=cat(pos_, np.int64) if keep else None, new=cat(new_, np.uint8) if keep else None,
                      old=cat(old_, np.uint8) if keep else None, n_changed=n, length=at,
                      rewrite=status != "ok" or not keep, seconds=time.time() - t0)

    def _write_decoded(self, d: Decode, patch) -> None:
        """Write the changed bytes into the decoded copy, run by run, journalling the pristine ones first."""
        cuts = np.flatnonzero(np.diff(d.positions) != 1) + 1
        runs = [(int(p[0]), n.tobytes(), o.tobytes())
                for p, n, o in zip(np.split(d.positions, cuts), np.split(d.new, cuts), np.split(d.old, cuts))]
        self._scratch_patch = [(start, old) for start, _, old in runs]
        self._write_journal(patch)
        for start, new, _ in runs:
            self._fh.seek(start)
            self._fh.write(new)
        self._fh.flush()

    def _rewrite_decoded(self) -> None:
        """A decode of another length (or too many changes to keep): the copy becomes the decoded file whole."""
        self._fh.seek(0)
        n = 0
        for out in self._stream():
            self._fh.write(out)
            n += len(out)
        self._fh.truncate(n)
        self._fh.flush()

    def _write_journal(self, patch) -> None:
        sp = self._scratch_patch
        self.journal.write_text(json.dumps({"stored": patch, "decoded": sp if sp in (None, "whole") else
                                            [(s, o.hex()) for s, o in sp]}))

    def _decoded_is_pristine(self) -> bool:
        if self.scratch.stat().st_size != self.size:
            return False
        with open(self.pristine, "rb") as a, open(self.scratch, "rb") as b:
            while True:
                ca, cb = a.read(1 << 20), b.read(1 << 20)
                if ca != cb:
                    return False
                if not ca:
                    return True

    # ---- check ------------------------------------------------------------------------------------------

    @classmethod
    def check(cls, cc, p):
        sim = cc.resolved.sim
        if cc.resolved.attack.name != "random_bits":
            yield Finding("refuse", f"attack {cc.resolved.attack.name} addresses fields of the decoded tensors, but "
                                    "where: stored draws over the stored bytes (PLAN D1): use random_bits")
        if sim.attack.tensors:
            yield Finding("refuse", "the stored file has no tensors to select: leave attack.tensors out")
        if "decode_status" not in [m.name for m in cc.resolved.measures]:
            yield Finding("warn", "without the decode_status measure a refused decode shows only as load_failed")
        if p is not None and p.codec in REFUSING:
            yield Finding("info", f"codec {p.codec} should refuse every flip: rows say decode_status=refused "
                                  "and the measures load_failed")

    # Measured on qwen2.5-1.5b-q4km (1.04 GiB) in WSL2 on an i7-9750H, rounded up: a session opens in 4.6-10.6 s
    # (XTS and zstd_check the slowest); a condition decodes in milliseconds (plain, CTR, XTS), 1.0-1.7 s (GCM) or
    # 1.5-1.9 s (zstd).

    @classmethod
    def estimate_s(cls, p, model) -> float:
        """Per condition: the units around the flips (milliseconds), or a whole decode and compare (GCM, zstd)."""
        codec = p.codec if p else "plain"
        return 0.05 if codec in UNIT else (1.7 if codec == "aes_gcm" else 1.9) * model.size / GiB

    @classmethod
    def setup_s(cls, p, model) -> float:
        """Per worker, once: encode, decode the clean blob, compare (XTS takes a Python call per sector)."""
        return 10.0 * model.size / GiB + 1.0

    @classmethod
    def scratch_copies(cls, p) -> float:
        return 2.0   # the decoded copy and the blob (a compressed blob is smaller: a safe upper bound)
