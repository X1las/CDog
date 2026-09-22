#!/usr/bin/env python3
"""Simulate a live-memory (RAM) bit-flip attack against a running Ollama /
llama.cpp process, instead of corrupting a GGUF file on disk.

Ollama typically loads model weights into a subprocess (argv containing
"runner"). This script:
  1. Reads a clean GGUF file (read-only, never modified) to get each
     selected tensor's real byte content as a "signature".
  2. Scans the target process's memory (/proc/<pid>/maps + /proc/<pid>/mem)
     for that signature to find where the tensor's live bytes are.
  3. Flips bits directly in the running process's memory via /proc/<pid>/mem.

MUST be run as root (sudo) - the target process usually runs as a different
Linux user (e.g. Ollama's dedicated "ollama" system user), and writing
another process's memory requires CAP_SYS_PTRACE.

The flip is only in RAM: it disappears if the process restarts, and the
GGUF file on disk is never touched.

Examples:
    # auto-detect the Ollama runner process, just locate a tensor (no write)
    sudo python3 bitflip_runtime_atk.py model.gguf --tensor-pattern "blk\\.0\\.attn_q" --dry-run

    # flip 5 random raw bits live in the running process
    sudo python3 bitflip_runtime_atk.py model.gguf --num-flips 5 --seed 1 --yes
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from gguf import GGUFReader
from gguf.constants import GGMLQuantizationType

# (start, end) bit ranges are LSB-based, end-exclusive, per IEEE-754 layout.
FLOAT_BIT_LAYOUT = {
    GGMLQuantizationType.F32: {"total_bits": 32, "sign": (31, 32), "exponent": (23, 31), "mantissa": (0, 23)},
    GGMLQuantizationType.F16: {"total_bits": 16, "sign": (15, 16), "exponent": (10, 15), "mantissa": (0, 10)},
}

SKIP_PATHNAMES = {"[vvar]", "[vsyscall]", "[vdso]"}


@dataclass
class BitFlip:
    tensor_name: str
    address: str  # hex address in the target process
    byte_offset: int  # offset from the tensor's live base address
    bit_index: int  # 0-7 within that byte
    old_byte: int
    new_byte: int


@dataclass
class MapRegion:
    start: int
    end: int
    perms: str
    pathname: str


def find_runner_pid() -> int | None:
    """Best-effort auto-detect of the Ollama model-runner subprocess."""
    candidates = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if b"ollama" in cmdline and b"runner" in cmdline:
            candidates.append(int(entry.name))
    return candidates[0] if len(candidates) == 1 else None


def read_maps(pid: int) -> list[MapRegion]:
    regions = []
    for line in Path(f"/proc/{pid}/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        start_s, end_s = parts[0].split("-")
        pathname = parts[5].strip() if len(parts) > 5 else ""
        regions.append(MapRegion(int(start_s, 16), int(end_s, 16), parts[1], pathname))
    return regions


def select_tensors(reader: GGUFReader, name_pattern: str | None):
    if name_pattern is None:
        return list(reader.tensors)
    rx = re.compile(name_pattern)
    return [t for t in reader.tensors if rx.search(t.name)]


def find_tensor_addresses(pid: int, regions: list[MapRegion], signature: bytes) -> list[int]:
    matches = []
    with open(f"/proc/{pid}/mem", "rb") as memf:
        for region in regions:
            if "r" not in region.perms or region.pathname in SKIP_PATHNAMES:
                continue
            try:
                memf.seek(region.start)
                data = memf.read(region.end - region.start)
            except OSError:
                continue  # unreadable region (e.g. guard pages), skip
            idx = 0
            while True:
                pos = data.find(signature, idx)
                if pos == -1:
                    break
                matches.append(region.start + pos)
                idx = pos + 1
    return matches


def flip_live_bytes(pid: int, tensor_name: str, base_addr: int, offsets_bits: list[tuple[int, int]]) -> list[BitFlip]:
    flips = []
    with open(f"/proc/{pid}/mem", "r+b") as memf:
        for byte_offset, bit_index in offsets_bits:
            addr = base_addr + byte_offset
            memf.seek(addr)
            old = memf.read(1)[0]
            new = old ^ (1 << bit_index)
            memf.seek(addr)
            memf.write(bytes([new]))
            memf.seek(addr)
            confirmed = memf.read(1)[0]
            if confirmed != new:
                print(f"  WARNING: flip at {addr:#x} did not stick (read back {confirmed:#x})", file=sys.stderr)
            flips.append(BitFlip(tensor_name, f"{addr:#x}", byte_offset, bit_index, old, new))
    return flips


def pick_any_bit_offsets(n_bytes: int, count: int, rng: random.Random) -> list[tuple[int, int]]:
    total_bits = n_bytes * 8
    chosen = rng.sample(range(total_bits), min(count, total_bits))
    return [divmod(bit, 8) for bit in chosen]


def pick_float_class_offsets(tensor_type, bit_class: str, n_bytes: int, count: int, rng: random.Random):
    layout = FLOAT_BIT_LAYOUT[tensor_type]
    lo, hi = layout[bit_class]
    elem_bytes = layout["total_bits"] // 8
    n_bits_per_elem = hi - lo
    n_elements = n_bytes // elem_bytes
    total_candidates = n_elements * n_bits_per_elem
    chosen = rng.sample(range(total_candidates), min(count, total_candidates))
    offsets = []
    for idx in chosen:
        elem, bit_in_class = divmod(idx, n_bits_per_elem)
        byte_in_elem, bit_index = divmod(lo + bit_in_class, 8)
        offsets.append((elem * elem_bytes + byte_in_elem, bit_index))
    return offsets


def distribute(total: int, n_buckets: int) -> list[int]:
    base, extra = divmod(total, n_buckets)
    return [base + (1 if i < extra else 0) for i in range(n_buckets)]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("gguf_path", type=Path, help="clean reference GGUF file (read-only, never modified)")
    p.add_argument("--pid", type=int, default=None, help="target process PID (default: auto-detect Ollama runner)")
    p.add_argument("--tensor-pattern", default=None, help="regex to select tensor names (default: all tensors)")
    p.add_argument(
        "--bit-class", choices=["any", "sign", "exponent", "mantissa"], default="any",
        help="'any' flips raw bytes; sign/exponent/mantissa only apply to F32/F16 tensors",
    )
    p.add_argument("--num-flips", type=int, default=1, help="total bits to flip, spread across selected tensors")
    p.add_argument("--seed", type=int, default=None, help="RNG seed for reproducible experiments")
    p.add_argument("--signature-len", type=int, default=64, help="bytes used to locate a tensor in live memory")
    p.add_argument("--match-index", type=int, default=0, help="which match to use if a signature isn't unique")
    p.add_argument("--manifest", type=Path, default=None, help="where to write the JSON flip manifest")
    p.add_argument("--dry-run", action="store_true", help="locate tensors in memory without flipping anything")
    p.add_argument("--yes", "-y", action="store_true", help="skip the confirmation prompt")
    return p.parse_args()


def main():
    args = parse_args()

    if os.geteuid() != 0:
        sys.exit("This script writes another process's memory and must be run as root (sudo).")

    pid = args.pid or find_runner_pid()
    if pid is None:
        sys.exit("Could not auto-detect the Ollama runner PID; pass --pid explicitly (see `ps aux | grep runner`).")
    print(f"Target PID: {pid}")

    reader = GGUFReader(args.gguf_path, mode="r")
    candidates = select_tensors(reader, args.tensor_pattern)
    if args.bit_class != "any":
        candidates = [t for t in candidates if t.tensor_type in FLOAT_BIT_LAYOUT]
    if not candidates:
        sys.exit(f"No tensors matched pattern={args.tensor_pattern!r} bit_class={args.bit_class!r}")

    regions = read_maps(pid)
    located: list[tuple] = []  # (tensor, base_addr)
    for tensor in candidates:
        raw = tensor.data.reshape(-1).view("uint8")
        signature = raw[: args.signature_len].tobytes()
        matches = find_tensor_addresses(pid, regions, signature)
        if not matches:
            print(f"  {tensor.name}: NOT FOUND in process memory (skipping)")
            continue
        if len(matches) > 1 and args.match_index >= len(matches):
            print(f"  {tensor.name}: {len(matches)} matches, --match-index out of range (skipping)")
            continue
        if len(matches) > 1:
            print(f"  {tensor.name}: {len(matches)} matches found, using index {args.match_index} "
                  f"(pass --match-index to pick another)")
        addr = matches[args.match_index]
        print(f"  {tensor.name}: located at {addr:#x} ({tensor.n_bytes} bytes)")
        located.append((tensor, addr))

    if not located:
        sys.exit("No selected tensors could be located in the target process's memory.")

    if args.dry_run:
        print(f"Dry run: would flip {args.num_flips} bit(s) across {len(located)} located tensor(s).")
        return

    if not args.yes:
        answer = input(f"About to flip {args.num_flips} bit(s) live in PID {pid}'s memory. Continue? [y/N] ")
        if answer.strip().lower() != "y":
            sys.exit("Aborted.")

    rng = random.Random(args.seed)
    all_flips: list[BitFlip] = []
    for (tensor, addr), share in zip(located, distribute(args.num_flips, len(located))):
        if share <= 0:
            continue
        if args.bit_class == "any":
            offsets = pick_any_bit_offsets(tensor.n_bytes, share, rng)
        else:
            offsets = pick_float_class_offsets(tensor.tensor_type, args.bit_class, tensor.n_bytes, share, rng)
        all_flips.extend(flip_live_bytes(pid, tensor.name, addr, offsets))

    manifest_path = args.manifest or Path(f"runtime_flips_pid{pid}.json")
    manifest_path.write_text(json.dumps(
        {
            "pid": pid,
            "gguf_path": str(args.gguf_path),
            "seed": args.seed,
            "bit_class": args.bit_class,
            "tensor_pattern": args.tensor_pattern,
            "flips": [asdict(f) for f in all_flips],
        },
        indent=2,
    ))

    print(f"Flipped {len(all_flips)} bit(s) live in PID {pid} across {len({f.tensor_name for f in all_flips})} tensor(s).")
    print(f"Manifest written to {manifest_path}")
    print("Nothing on disk was modified; the flip disappears if the process restarts.")


if __name__ == "__main__":
    main()
