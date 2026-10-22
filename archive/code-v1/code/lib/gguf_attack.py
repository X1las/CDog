"""Shared bit-selection logic for the disk and runtime bit-flip attacks
(bitflip_disk_attack.py, bitflip_runtime_attack.py). Pure functions only -
no file or process I/O, so both attack surfaces can apply the exact same
candidate-bit math to wherever their bytes actually live.
"""
from __future__ import annotations

import re

from gguf import GGUFReader
from gguf.constants import GGMLQuantizationType

# (start, end) bit ranges are LSB-based, end-exclusive, per IEEE-754 layout.
FLOAT_BIT_LAYOUT = {
    GGMLQuantizationType.F32: {"total_bits": 32, "sign": (31, 32), "exponent": (23, 31), "mantissa": (0, 23)},
    GGMLQuantizationType.F16: {"total_bits": 16, "sign": (15, 16), "exponent": (10, 15), "mantissa": (0, 10)},
}


def select_tensors(reader: GGUFReader, name_pattern: str | None):
    if name_pattern is None:
        return list(reader.tensors)
    rx = re.compile(name_pattern)
    return [t for t in reader.tensors if rx.search(t.name)]


def distribute(total: int, n_buckets: int) -> list[int]:
    """Split `total` as evenly as possible across `n_buckets` buckets."""
    base, extra = divmod(total, n_buckets)
    return [base + (1 if i < extra else 0) for i in range(n_buckets)]


def candidate_bits(tensor, bit_class: str) -> int:
    """Number of bits of this tensor that `bit_class` allows flipping."""
    if bit_class == "any":
        return tensor.n_bytes * 8
    layout = FLOAT_BIT_LAYOUT[tensor.tensor_type]
    lo, hi = layout[bit_class]
    return (tensor.n_bytes // (layout["total_bits"] // 8)) * (hi - lo)


def decode_any_bit(bit: int) -> tuple[int, int]:
    """Global bit index -> (byte_offset, bit_index) for `--bit-class any`."""
    return divmod(bit, 8)


def decode_float_bit(tensor_type, bit_class: str, idx: int) -> tuple[int, int]:
    """Candidate index i (bit `i % n` of the sign/exponent/mantissa field of
    element `i // n`) -> (byte_offset, bit_index), assuming little-endian."""
    layout = FLOAT_BIT_LAYOUT[tensor_type]
    lo, hi = layout[bit_class]
    elem_bytes = layout["total_bits"] // 8
    n_bits_per_elem = hi - lo
    elem, bit_in_class = divmod(idx, n_bits_per_elem)
    byte_in_elem, bit_index = divmod(lo + bit_in_class, 8)
    return elem * elem_bytes + byte_in_elem, bit_index
