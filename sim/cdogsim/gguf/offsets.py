"""Bit addressing inside a quantized block: (field, bit, coords) -> (byte in block, bit in byte).

Ported exactly from sim v1's lib/flip.py for Q4_K, with Q8_0 added. The fields keep
the names the simulation files use: v1's `sc`/`m`/`qs` are spelled `scales`/`mins`/`quants`.

    Q4_K  144 bytes, 256 weights:  d fp16 @0 · dmin fp16 @2 · scales u8[12] @4 · quants u8[128] @16
    Q8_0   34 bytes,  32 weights:  d fp16 @0 · quants i8[32] @2
    Q6_K  210 bytes, 256 weights:  ql u8[128] @0 · qh u8[64] @128 · scales i8[16] @192 · d fp16 @208

Q6_K maps only its fp16 super-block scale `d` (at the block's end, not the start): that is the single field
`target_row` amplifies, and the only reason the attack reaches a Q6_K tensor (the `output.weight` head of a
Q4_K_M model). Its 6-bit quants, split between `ql` and `qh`, are not addressed here.

    field     bits  coords          meaning
    d         0..15  -              fp16 super-block scale (15 sign, 14..10 exponent, 9..0 mantissa)
    dmin      0..15  -              fp16 super-block min scale (Q4_K only)
    scales    0..5   j 0..7         6-bit scale of sub-block j (Q4_K only)
    mins      0..5   j 0..7         6-bit min   of sub-block j (Q4_K only)
    quants    0..3   qs_byte, qs_hi one 4-bit weight (Q4_K); 0..127, nibble 0/1
    quants    0..7   qs_byte 0..31  one int8 weight (Q8_0)

The maps follow ggml-common.h at the pinned commit; `test_gguf_offsets.py` checks every bit against
gguf-py's independent dequantiser. The maths is the same in the file and, with --no-repack, in RAM.
"""
from __future__ import annotations

from dataclasses import dataclass

# per quantization type: block size in bytes, weights per block, and {field: number of bits}
SPECS: dict[str, dict] = {
    "Q4_K": {"block_bytes": 144, "weights": 256,
             "fields": {"d": 16, "dmin": 16, "scales": 6, "mins": 6, "quants": 4}},
    "Q8_0": {"block_bytes": 34, "weights": 32,
             "fields": {"d": 16, "quants": 8}},
    "Q6_K": {"block_bytes": 210, "weights": 256,   # only `d` (fp16 super-block scale @208) is mapped; see the module docstring
             "fields": {"d": 16}},
}


def fields(qtype: str) -> list[str]:
    return list(SPECS[qtype]["fields"]) if qtype in SPECS else []


def field_bits(qtype: str, field: str) -> int:
    return SPECS[qtype]["fields"][field]


@dataclass(frozen=True)
class FlipSpec:
    """A logical bit inside a block of `qtype`. `j`/`qs_byte`/`qs_hi` apply only to the fields that use them."""
    qtype: str
    field: str
    bit: int
    j: int = 0           # sub-block 0..7 (scales/mins)
    qs_byte: int = 0     # Q4_K 0..127, Q8_0 0..31 (quants)
    qs_hi: int = 0       # nibble select 0/1 (Q4_K quants)

    def __post_init__(self):
        spec = SPECS.get(self.qtype)
        assert spec is not None, f"no block map for {self.qtype}"
        assert self.field in spec["fields"], f"{self.qtype} has no field {self.field!r}; fields: {fields(self.qtype)}"
        assert 0 <= self.bit < spec["fields"][self.field], f"{self.field} bit {self.bit} out of 0..{spec['fields'][self.field] - 1}"
        assert 0 <= self.j < 8
        assert (0 <= self.qs_byte < 128 and self.qs_hi in (0, 1)) if self.qtype == "Q4_K" else (0 <= self.qs_byte < 32)


def byte_bit(s: FlipSpec) -> tuple[int, int]:
    """(byte offset inside the block, bit index inside that byte, 0 = LSB)."""
    if s.qtype == "Q8_0":
        if s.field == "d":                       # little-endian fp16 @0
            return s.bit // 8, s.bit % 8
        return 2 + s.qs_byte, s.bit               # int8 quant @ 2 + i
    if s.qtype == "Q6_K":                         # only `d`: little-endian fp16 super-block scale @208
        return 208 + s.bit // 8, s.bit % 8
    # Q4_K
    if s.field in ("d", "dmin"):                  # little-endian fp16
        base = 0 if s.field == "d" else 2
        return base + s.bit // 8, s.bit % 8
    if s.field == "quants":
        return 16 + s.qs_byte, 4 * s.qs_hi + s.bit
    j, p = s.j, s.bit
    if s.field == "scales":                       # 6-bit scale (v1 `sc`)
        if j < 4:
            return 4 + j, p
        return (4 + j + 4, p) if p < 4 else (4 + j - 4, 6 + (p - 4))
    if s.field == "mins":                         # 6-bit min (v1 `m`)
        if j < 4:
            return 4 + j + 4, p
        return (4 + j + 4, 4 + p) if p < 4 else (4 + j, 6 + (p - 4))
    raise AssertionError(s)


def weights_affected(s: FlipSpec) -> list[int]:
    """Indices of the block's weights whose dequantised value can change."""
    if s.qtype == "Q8_0":
        return list(range(32)) if s.field == "d" else [s.qs_byte]
    if s.field in ("d", "dmin"):
        return list(range(256))
    if s.field in ("scales", "mins"):
        return list(range(32 * s.j, 32 * s.j + 32))
    g, l = divmod(s.qs_byte, 32)                   # qs[32g+l]: low nibble -> w[64g+l], high -> w[64g+32+l]
    return [64 * g + 32 * s.qs_hi + l]


def tensor_relative_offset(block: int, s: FlipSpec) -> tuple[int, int]:
    """(byte offset from the start of the tensor's data, bit in byte)."""
    b, bit = byte_bit(s)
    return block * SPECS[s.qtype]["block_bytes"] + b, bit


def random_coords(qtype: str, field: str, rng) -> dict:
    """The extra coordinates a field needs, drawn uniformly (for a file/grid draw)."""
    if field in ("scales", "mins"):
        return {"j": rng.randrange(8)}
    if field == "quants":
        if qtype == "Q8_0":
            return {"qs_byte": rng.randrange(32)}
        return {"qs_byte": rng.randrange(128), "qs_hi": rng.randrange(2)}
    return {}
