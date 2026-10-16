"""Bit-flip addressing for Q4_K blocks (Route A: file flip; also gives tensor-relative offsets for Route B).

A FlipSpec names a *logical* bit (field, bit-within-field, coordinates); `block_byte_bit` maps it to the
physical (byte-in-block, bit-in-byte). All maps follow ggml-quants.c at the pinned commit and are verified
against gguf-py's independent dequantiser by exp0_harness/test_flip_semantics.py.

    field  bits   meaning
    d      0..15  fp16 super-block scale of the 6-bit scales   (15 sign, 14..10 exponent, 9..0 mantissa)
    dmin   0..15  fp16 super-block scale of the 6-bit mins
    sc     0..5   6-bit scale of sub-block j (j = 0..7)
    m      0..5   6-bit min   of sub-block j
    qs     0..3   bit of one 4-bit quant; qs_byte 0..127, qs_hi 0 (low nibble) / 1 (high nibble)
"""
from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from .gguf_map import BLOCK_BYTES, OFF_D, OFF_DMIN, OFF_QS, OFF_SCALES, TensorInfo

FIELD_BITS = {"d": 16, "dmin": 16, "sc": 6, "m": 6, "qs": 4}
FIELDS = tuple(FIELD_BITS)
# bytes of a block that an attacker/watchdog cares about, for reporting
FIELD_BYTES = {"d": (0, 2), "dmin": (2, 4), "sc": (4, 16), "m": (4, 16), "qs": (16, 144)}


@dataclass(frozen=True)
class FlipSpec:
    field: str
    bit: int
    j: int = 0         # sub-block (sc / m only)
    qs_byte: int = 0   # 0..127 (qs only)
    qs_hi: int = 0     # nibble select (qs only)

    def __post_init__(self):
        assert self.field in FIELD_BITS, self.field
        assert 0 <= self.bit < FIELD_BITS[self.field], (self.field, self.bit)
        assert 0 <= self.j < 8 and 0 <= self.qs_byte < 128 and self.qs_hi in (0, 1)


def block_byte_bit(s: FlipSpec) -> tuple[int, int]:
    """(byte offset inside the 144-byte block, bit index inside that byte, 0 = LSB)."""
    if s.field in ("d", "dmin"):  # little-endian fp16
        base = OFF_D if s.field == "d" else OFF_DMIN
        return base + s.bit // 8, s.bit % 8
    if s.field == "qs":
        return OFF_QS + s.qs_byte, 4 * s.qs_hi + s.bit
    j, p = s.j, s.bit
    if s.field == "sc":
        if j < 4:
            return OFF_SCALES + j, p                      # scales[j] & 63
        return (OFF_SCALES + j + 4, p) if p < 4 else (OFF_SCALES + j - 4, 6 + (p - 4))
    if s.field == "m":
        if j < 4:
            return OFF_SCALES + j + 4, p                  # scales[j+4] & 63
        return (OFF_SCALES + j + 4, 4 + p) if p < 4 else (OFF_SCALES + j, 6 + (p - 4))
    raise AssertionError(s)


def weights_affected(s: FlipSpec) -> list[int]:
    """Indices (0..255) of the weights whose dequantised value can change."""
    if s.field in ("d", "dmin"):
        return list(range(256))
    if s.field in ("sc", "m"):
        return list(range(32 * s.j, 32 * s.j + 32))
    g, l = divmod(s.qs_byte, 32)                          # qs[32*g + l]: low nibble -> w[64g+l], high -> w[64g+32+l]
    return [64 * g + 32 * s.qs_hi + l]


def tensor_relative_offset(block: int, s: FlipSpec) -> tuple[int, int]:
    """(byte offset from the start of the tensor's data, bit in byte). Same in the file and - with --no-repack - in RAM."""
    b, bit = block_byte_bit(s)
    return block * BLOCK_BYTES + b, bit


def file_offset(t: TensorInfo, block: int, s: FlipSpec) -> tuple[int, int]:
    assert t.qtype == "Q4_K" and 0 <= block < t.n_blocks
    off, bit = tensor_relative_offset(block, s)
    return t.data_offset + off, bit


class ScratchModel:
    """A private copy of the GGUF that we flip in place and restore. The original is never opened for writing."""

    def __init__(self, src: Path, dst: Path):
        self.src, self.dst = Path(src), Path(dst)
        self.journal = self.dst.with_suffix(".undo")
        self._undo: tuple[int, int] | None = None
        if not self.dst.exists() or self.dst.stat().st_size != self.src.stat().st_size:
            self.dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.src, self.dst)
            self.journal.unlink(missing_ok=True)
        elif self.journal.exists():  # a previous run died between flip() and restore(): roll it back
            off, old = (int(x) for x in self.journal.read_text().split())
            self._write(off, old)
            self.journal.unlink()

    def _write(self, off: int, val: int) -> None:
        with open(self.dst, "r+b") as f:
            f.seek(off)
            f.write(bytes([val]))

    def flip(self, abs_off: int, bit: int) -> tuple[int, int]:
        assert self._undo is None, "restore() before the next flip"
        with open(self.dst, "rb") as f:
            f.seek(abs_off)
            old = f.read(1)[0]
        self.journal.write_text(f"{abs_off} {old}")  # journal first, so a crash can always be undone
        new = old ^ (1 << bit)
        self._write(abs_off, new)
        self._undo = (abs_off, old)
        return old, new

    def restore(self) -> None:
        if self._undo is None:
            return
        self._write(*self._undo)
        self._undo = None
        self.journal.unlink(missing_ok=True)

    def verify_clean(self) -> bool:
        """Full byte comparison against the source (used once per run, not per sample)."""
        import filecmp
        return filecmp.cmp(self.src, self.dst, shallow=False)


def spec_dict(s: FlipSpec) -> dict:
    return asdict(s)
