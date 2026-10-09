#!/usr/bin/env python3
"""Simulate hardware bit-flip attacks (e.g. Rowhammer/fault injection) against
GGUF model weights, for testing the Watchdog's detection/restoration logic.

Run this inside the sandbox VM (see vm/README.md) - it never touches the
input file, only a copy of it.

Examples:
    # list tensors to pick a --tensor-pattern
    python3 bitflip_sim.py --list-tensors model.gguf

    # flip 50 random raw bits anywhere in the model (works on quantized tensors)
    python3 bitflip_sim.py model.gguf model.corrupt.gguf --num-flips 50 --seed 1

    # flip 10 sign bits in F32/F16 tensors matching a name pattern
    python3 bitflip_sim.py model.gguf model.corrupt.gguf \\
        --tensor-pattern "blk\\.0\\." --bit-class sign --num-flips 10

Spread (--spread):
    size        (default) every candidate bit of the selected tensors is equally
                likely, so big tensors receive proportionally more flips, like a
                real random memory fault.
    per-tensor  one flip per tensor in file order (the first N tensors get one
                each). Kept only to reproduce the 2026-09-27 results.
"""
from __future__ import annotations

import argparse
import bisect
import json
import random
import re
import shutil
import sys
from dataclasses import asdict, dataclass
from itertools import accumulate
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from gguf.constants import GGMLQuantizationType

# (start, end) bit ranges are LSB-based, end-exclusive, per IEEE-754 layout.
FLOAT_BIT_LAYOUT = {
    GGMLQuantizationType.F32: {"total_bits": 32, "sign": (31, 32), "exponent": (23, 31), "mantissa": (0, 23)},
    GGMLQuantizationType.F16: {"total_bits": 16, "sign": (15, 16), "exponent": (10, 15), "mantissa": (0, 10)},
}


@dataclass
class BitFlip:
    tensor_name: str
    byte_offset: int  # offset within the tensor's raw byte data
    bit_index: int  # 0-7 within that byte
    old_byte: int
    new_byte: int


def select_tensors(reader: GGUFReader, name_pattern: str | None):
    if name_pattern is None:
        return list(reader.tensors)
    rx = re.compile(name_pattern)
    return [t for t in reader.tensors if rx.search(t.name)]


def flip_bit_in_bytes(byte_view: np.ndarray, byte_offset: int, bit_index: int) -> tuple[int, int]:
    old = int(byte_view[byte_offset])
    new = old ^ (1 << bit_index)
    byte_view[byte_offset] = new
    return old, new


def flip_tensor_any_bit(tensor, num_flips: int, rng: random.Random) -> list[BitFlip]:
    """Flip raw bits anywhere in the tensor's on-disk bytes, regardless of
    quantization format - this matches how a real memory bit-flip behaves."""
    raw = tensor.data.reshape(-1).view(np.uint8)
    total_bits = raw.nbytes * 8
    chosen = rng.sample(range(total_bits), min(num_flips, total_bits))
    return flip_any_bits_at(tensor, chosen)


def flip_any_bits_at(tensor, chosen: list[int]) -> list[BitFlip]:
    """Flip the given raw bit indices of the tensor's on-disk bytes."""
    raw = tensor.data.reshape(-1).view(np.uint8)
    flips = []
    for bit in chosen:
        byte_offset, bit_index = divmod(bit, 8)
        old, new = flip_bit_in_bytes(raw, byte_offset, bit_index)
        flips.append(BitFlip(tensor.name, byte_offset, bit_index, old, new))
    return flips


def flip_tensor_float_class(tensor, bit_class: str, num_flips: int, rng: random.Random) -> list[BitFlip]:
    """Flip bits restricted to the sign/exponent/mantissa field of every
    element, assuming a little-endian F32/F16 tensor."""
    total_candidates = candidate_bits(tensor, bit_class)
    chosen = rng.sample(range(total_candidates), min(num_flips, total_candidates))
    return flip_float_bits_at(tensor, bit_class, chosen)


def flip_float_bits_at(tensor, bit_class: str, chosen: list[int]) -> list[BitFlip]:
    """Flip the given candidate indices, where index i is bit (i % n) of the
    sign/exponent/mantissa field of element (i // n)."""
    layout = FLOAT_BIT_LAYOUT[tensor.tensor_type]
    lo, hi = layout[bit_class]
    elem_bytes = layout["total_bits"] // 8
    n_bits_per_elem = hi - lo
    raw = tensor.data.reshape(-1).view(np.uint8)
    flips = []
    for idx in chosen:
        elem, bit_in_class = divmod(idx, n_bits_per_elem)
        byte_in_elem, bit_index = divmod(lo + bit_in_class, 8)
        byte_offset = elem * elem_bytes + byte_in_elem
        old, new = flip_bit_in_bytes(raw, byte_offset, bit_index)
        flips.append(BitFlip(tensor.name, byte_offset, bit_index, old, new))
    return flips


def candidate_bits(tensor, bit_class: str) -> int:
    """Number of bits of this tensor that `bit_class` allows flipping."""
    if bit_class == "any":
        return tensor.n_bytes * 8
    layout = FLOAT_BIT_LAYOUT[tensor.tensor_type]
    lo, hi = layout[bit_class]
    return (tensor.n_bytes // (layout["total_bits"] // 8)) * (hi - lo)


def distribute(total: int, n_buckets: int) -> list[int]:
    """Split `total` as evenly as possible across `n_buckets` buckets."""
    base, extra = divmod(total, n_buckets)
    return [base + (1 if i < extra else 0) for i in range(n_buckets)]


def spread_by_size(candidates, bit_class: str, num_flips: int, rng: random.Random) -> dict[int, list[int]]:
    """Draw `num_flips` distinct bits uniformly from the candidate bits of ALL
    selected tensors (so a tensor's share is proportional to its size).
    Returns {candidate index: [local candidate indices]}."""
    starts = list(accumulate((candidate_bits(t, bit_class) for t in candidates), initial=0))
    total = starts[-1]
    chosen = sorted(rng.sample(range(total), min(num_flips, total)))
    per_tensor: dict[int, list[int]] = {}
    for g in chosen:
        i = bisect.bisect_right(starts, g) - 1
        per_tensor.setdefault(i, []).append(g - starts[i])
    return per_tensor


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, help="source GGUF model (never modified)")
    p.add_argument("output", type=Path, nargs="?", help="path to write the corrupted copy")
    p.add_argument("--tensor-pattern", default=None, help="regex to select tensor names (default: all tensors)")
    p.add_argument(
        "--bit-class",
        choices=["any", "sign", "exponent", "mantissa"],
        default="any",
        help="'any' flips raw bytes (works on quantized tensors too); "
        "sign/exponent/mantissa only apply to F32/F16 tensors",
    )
    p.add_argument("--num-flips", type=int, default=1, help="total bits to flip, spread across selected tensors")
    p.add_argument(
        "--spread",
        choices=["size", "per-tensor"],
        default="size",
        help="'size' draws flips uniformly over all candidate bits (proportional to tensor size); "
        "'per-tensor' gives one flip to each of the first tensors in file order (old behaviour)",
    )
    p.add_argument("--seed", type=int, default=None, help="RNG seed for reproducible experiments")
    p.add_argument("--manifest", type=Path, default=None, help="where to write the JSON flip manifest")
    p.add_argument("--dry-run", action="store_true", help="select tensors and report counts without writing")
    p.add_argument("--list-tensors", action="store_true", help="list tensor names/types/sizes and exit")
    return p.parse_args()


def main():
    args = parse_args()

    if args.list_tensors:
        reader = GGUFReader(args.input, mode="r")
        for t in reader.tensors:
            print(f"{t.name}\t{t.tensor_type.name}\t{t.n_elements} elems\t{t.n_bytes} bytes")
        return

    if args.output is None:
        sys.exit("output path is required unless --list-tensors is given")

    rng = random.Random(args.seed)
    probe_reader = GGUFReader(args.input, mode="r")
    candidates = select_tensors(probe_reader, args.tensor_pattern)
    if args.bit_class != "any":
        candidates = [t for t in candidates if t.tensor_type in FLOAT_BIT_LAYOUT]
    if not candidates:
        sys.exit(f"No tensors matched pattern={args.tensor_pattern!r} bit_class={args.bit_class!r}")

    if args.dry_run:
        print(f"Would distribute {args.num_flips} flip(s) across {len(candidates)} tensor(s) (spread={args.spread}):")
        for t in candidates:
            print(f"  {t.name} ({t.tensor_type.name}, {t.n_bytes} bytes)")
        return

    if args.output.resolve() == args.input.resolve():
        sys.exit("Refusing to overwrite the input file; choose a different output path")
    shutil.copyfile(args.input, args.output)

    writable_reader = GGUFReader(args.output, mode="r+")
    writable_by_name = {t.name: t for t in writable_reader.tensors}

    all_flips: list[BitFlip] = []
    if args.spread == "size":
        for i, local in spread_by_size(candidates, args.bit_class, args.num_flips, rng).items():
            target = writable_by_name[candidates[i].name]
            if args.bit_class == "any":
                all_flips.extend(flip_any_bits_at(target, local))
            else:
                all_flips.extend(flip_float_bits_at(target, args.bit_class, local))
    else:
        for tensor, share in zip(candidates, distribute(args.num_flips, len(candidates))):
            if share <= 0:
                continue
            target = writable_by_name[tensor.name]
            if args.bit_class == "any":
                all_flips.extend(flip_tensor_any_bit(target, share, rng))
            else:
                all_flips.extend(flip_tensor_float_class(target, args.bit_class, share, rng))

    writable_reader.data.flush()

    manifest_path = args.manifest or args.output.with_suffix(args.output.suffix + ".flips.json")
    manifest_path.write_text(
        json.dumps(
            {
                "input": str(args.input),
                "output": str(args.output),
                "seed": args.seed,
                "bit_class": args.bit_class,
                "tensor_pattern": args.tensor_pattern,
                "spread": args.spread,
                "flips": [asdict(f) for f in all_flips],
            },
            indent=2,
        )
    )

    print(f"Flipped {len(all_flips)} bit(s) across {len({f.tensor_name for f in all_flips})} tensor(s).")
    print(f"Corrupted model written to {args.output}")
    print(f"Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
