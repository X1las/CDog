"""Live-memory (RAM) bit-flip attack implementation, used by
bitflip_runtime_attack.py. See lib/gguf_attack.py for the shared
bit-selection math.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from gguf import GGUFReader

from .gguf_attack import FLOAT_BIT_LAYOUT, decode_any_bit, decode_float_bit, distribute, select_tensors

SKIP_PATHNAMES = {"[vvar]", "[vsyscall]", "[vdso]"}
CHUNK_SIZE = 64 * 1024 * 1024  # bounds peak memory regardless of a region's size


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


def find_all_tensor_addresses(pid: int, regions: list[MapRegion], signatures: list[bytes]) -> list[list[int]]:
    """Locate every signature in one pass over process memory (each byte of
    each region is read from /proc/<pid>/mem exactly once, however many
    signatures there are). Regions are read in bounded chunks (with overlap,
    so a signature split across a chunk boundary is still found) rather than
    all at once - a model's weight region alone can be a gigabyte or more,
    and holding that in a single Python bytes object risks an OOM kill on a
    memory-constrained sandbox VM."""
    overlap = max((len(s) for s in signatures), default=1) - 1
    matches: list[set[int]] = [set() for _ in signatures]
    with open(f"/proc/{pid}/mem", "rb") as memf:
        for region in regions:
            if "r" not in region.perms or region.pathname in SKIP_PATHNAMES:
                continue
            region_size = region.end - region.start
            offset = 0
            while offset < region_size:
                read_len = min(CHUNK_SIZE, region_size - offset)
                try:
                    memf.seek(region.start + offset)
                    data = memf.read(read_len)
                except OSError:
                    break  # unreadable region (e.g. guard pages), skip the rest
                if not data:
                    break
                for sig_matches, signature in zip(matches, signatures):
                    idx = 0
                    while True:
                        pos = data.find(signature, idx)
                        if pos == -1:
                            break
                        sig_matches.add(region.start + offset + pos)
                        idx = pos + 1
                step = read_len - overlap
                offset += step if step > 0 else read_len
    return [sorted(s) for s in matches]


class ProcessGone(RuntimeError):
    """The target process's memory could no longer be read/written - it has
    likely exited (crashed, or unmapped that region) since being located."""


def flip_live_bytes(pid: int, tensor_name: str, base_addr: int, offsets_bits: list[tuple[int, int]]) -> list[BitFlip]:
    flips = []
    try:
        with open(f"/proc/{pid}/mem", "r+b") as memf:
            for byte_offset, bit_index in offsets_bits:
                addr = base_addr + byte_offset
                memf.seek(addr)
                chunk = memf.read(1)
                if not chunk:
                    raise ProcessGone(f"PID {pid}: empty read at {addr:#x} - process likely exited")
                old = chunk[0]
                new = old ^ (1 << bit_index)
                memf.seek(addr)
                memf.write(bytes([new]))
                memf.seek(addr)
                confirmed = memf.read(1)
                if not confirmed:
                    raise ProcessGone(f"PID {pid}: empty read-back at {addr:#x} - process likely exited")
                if confirmed[0] != new:
                    print(f"  WARNING: flip at {addr:#x} did not stick (read back {confirmed[0]:#x})", file=sys.stderr)
                flips.append(BitFlip(tensor_name, f"{addr:#x}", byte_offset, bit_index, old, new))
    except OSError as e:
        raise ProcessGone(f"PID {pid}: {e}") from e
    return flips



def pick_any_bit_offsets(n_bytes: int, count: int, rng: random.Random) -> list[tuple[int, int]]:
    total_bits = n_bytes * 8
    chosen = rng.sample(range(total_bits), min(count, total_bits))
    return [decode_any_bit(bit) for bit in chosen]


def pick_float_class_offsets(tensor_type, bit_class: str, n_bytes: int, count: int, rng: random.Random):
    layout = FLOAT_BIT_LAYOUT[tensor_type]
    lo, hi = layout[bit_class]
    elem_bytes = layout["total_bits"] // 8
    n_bits_per_elem = hi - lo
    n_elements = n_bytes // elem_bytes
    total_candidates = n_elements * n_bits_per_elem
    chosen = rng.sample(range(total_candidates), min(count, total_candidates))
    return [decode_float_bit(tensor_type, bit_class, idx) for idx in chosen]


def build_arg_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    return p


def run(args: argparse.Namespace) -> None:
    """Execute the full runtime-attack CLI flow for a parsed argparse
    Namespace built from build_arg_parser()."""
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

    # Only scan for tensors that will actually receive a flip - a model can
    # easily have hundreds of tensors, but num_flips is usually far fewer, so
    # locating every candidate (reading gigabytes of process memory) for
    # tensors that end up getting a zero share is wasted work.
    wanted = [(t, s) for t, s in zip(candidates, distribute(args.num_flips, len(candidates))) if s > 0]
    if not wanted:
        sys.exit("--num-flips is 0; nothing to do")

    regions = read_maps(pid)
    signatures = [tensor.data.reshape(-1).view("uint8")[: args.signature_len].tobytes() for tensor, _ in wanted]
    all_matches = find_all_tensor_addresses(pid, regions, signatures)

    located: list[tuple] = []  # (tensor, base_addr, share)
    for (tensor, share), matches in zip(wanted, all_matches):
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
        located.append((tensor, addr, share))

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
    for tensor, addr, share in located:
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
