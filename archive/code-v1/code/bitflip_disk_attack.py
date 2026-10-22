#!/usr/bin/env python3
"""Simulate hardware bit-flip attacks (e.g. Rowhammer/fault injection) against
GGUF model weights, for testing the Watchdog's detection/restoration logic.

Run this inside the sandbox VM (see vm/README.md) - it never touches the
input file, only a copy of it.

Examples:
    # list tensors to pick a --tensor-pattern
    python3 bitflip_disk_attack.py --list-tensors model.gguf

    # flip 50 random raw bits anywhere in the model (works on quantized tensors)
    python3 bitflip_disk_attack.py model.gguf model.corrupt.gguf --num-flips 50 --seed 1

    # flip 10 sign bits in F32/F16 tensors matching a name pattern
    python3 bitflip_disk_attack.py model.gguf model.corrupt.gguf \\
        --tensor-pattern "blk\\.0\\." --bit-class sign --num-flips 10

Spread (--spread):
    size        (default) every candidate bit of the selected tensors is equally
                likely, so big tensors receive proportionally more flips, like a
                real random memory fault.
    per-tensor  one flip per tensor in file order (the first N tensors get one
                each). Kept only to reproduce the 2026-09-27 results.

All the actual attack logic lives in lib/disk_flip.py - this script is just
the CLI entry point.
"""
from __future__ import annotations

from lib.disk_flip import build_arg_parser, run

if __name__ == "__main__":
    run(build_arg_parser(__doc__).parse_args())
