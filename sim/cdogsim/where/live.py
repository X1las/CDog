"""`where: live`: flip the memory of an already-running backend process, then flip it back - no file
copy, no reload. Needs the backend's `pid` capability and `--no-repack` (checked by `cdogsim check`),
so the bytes in RAM are laid out exactly as they are in the file (design.md).

Each tensor's RAM address is independent (llama.cpp allocates each tensor's buffer separately, so there
is no one base address the whole file maps onto) and is found by scanning the process's memory once for
the tensor's first bytes - the same signature search as CDog's `archive/code-v1/code/lib/runtime_flip.py`. Addresses are
cached per PID: if the backend crashes and respawns, every address is stale (a new process, placed by
ASLR), so the cache is dropped and the next flip re-locates its tensor. The first match wins: a tensor
whose first 64 bytes also occur earlier in memory (e.g. an all-zero bias) would be located wrongly, which
real weight tensors, being quantized noise, essentially never are.

A flip the process no longer has can't be undone: `apply`/`restore` raise `ProcessGone` (not caught here)
when a read or write fails, so a crash mid-flip is a method's problem to notice and recover from (e.g.
`methods/live_before_after.py`, `methods/target_search.py`), not silently lost. If the process is alive but
a tensor signature cannot be found, `TensorNotLocated` distinguishes that skipped candidate from a crash.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..blocks import BitSpec, Where
from ..registry import register

SIGNATURE_LEN = 64            # bytes of a tensor's start used to find it in memory
CHUNK_SIZE = 64 * 1024 * 1024  # bounds peak memory of the scan regardless of a region's size
SKIP_PATHNAMES = {"[vvar]", "[vsyscall]", "[vdso]"}


class ProcessGone(RuntimeError):
    """The target process's memory could no longer be read or written - it has likely crashed, or
    exited and its PID was reused, since being located."""


class TensorNotLocated(RuntimeError):
    """The process is alive, but a requested tensor signature was not found in its memory."""


@dataclass
class _Region:
    start: int
    end: int
    perms: str
    pathname: str


def read_maps(pid: int) -> list[_Region]:
    try:
        text = Path(f"/proc/{pid}/maps").read_text()
    except OSError as e:
        raise ProcessGone(f"PID {pid}: {e}") from e
    regions = []
    for line in text.splitlines():
        parts = line.split(maxsplit=5)
        start_s, end_s = parts[0].split("-")
        pathname = parts[5].strip() if len(parts) > 5 else ""
        regions.append(_Region(int(start_s, 16), int(end_s, 16), parts[1], pathname))
    return regions


def locate_signatures(pid: int, signatures: dict[str, bytes]) -> dict[str, int]:
    """{name: address of the first match}, for every signature found; scans the process's memory once
    regardless of how many signatures are given, in bounded chunks (with overlap, so a signature split
    across a chunk boundary is still found) - a model's weights can be a gigabyte or more, and reading
    that in one piece risks an OOM kill on a memory-constrained machine."""
    regions = read_maps(pid)
    names = list(signatures)
    sigs = [signatures[n] for n in names]
    overlap = max((len(s) for s in sigs), default=1) - 1
    found: dict[str, int] = {}
    try:
        with open(f"/proc/{pid}/mem", "rb") as memf:
            for region in regions:
                if len(found) == len(names):
                    break
                if "r" not in region.perms or region.pathname in SKIP_PATHNAMES:
                    continue
                size = region.end - region.start
                offset = 0
                while offset < size:
                    read_len = min(CHUNK_SIZE, size - offset)
                    try:
                        memf.seek(region.start + offset)
                        data = memf.read(read_len)
                    except OSError:
                        break  # unreadable region (e.g. a guard page): skip the rest of it
                    if not data:
                        break
                    for name, sig in zip(names, sigs):
                        if name not in found:
                            pos = data.find(sig)
                            if pos != -1:
                                found[name] = region.start + offset + pos
                    step = read_len - overlap
                    offset += step if step > 0 else read_len
    except OSError as e:
        raise ProcessGone(f"PID {pid}: {e}") from e
    return found


def flip_byte(pid: int, addr: int, bit_in_byte: int) -> tuple[int, int]:
    """Flip one bit at a live address; (old byte, new byte). Reads back after every write, since a
    flip that silently didn't stick would be worse than one that raises."""
    try:
        with open(f"/proc/{pid}/mem", "r+b") as memf:
            memf.seek(addr)
            old = memf.read(1)
            if not old:
                raise ProcessGone(f"PID {pid}: empty read at {addr:#x} - process likely exited")
            new = old[0] ^ (1 << bit_in_byte)
            memf.seek(addr)
            memf.write(bytes([new]))
            memf.seek(addr)
            confirmed = memf.read(1)
            if not confirmed or confirmed[0] != new:
                raise ProcessGone(f"PID {pid}: flip at {addr:#x} did not stick")
            return old[0], new
    except OSError as e:
        raise ProcessGone(f"PID {pid}: {e}") from e


@register("where", "live")
class LiveWhere(Where):
    """Flip bits directly in the backend's live memory, and flip them back - no scratch file, no reload."""
    live = True

    def __init__(self, pristine: Path, scratch: Path, backend, gmap):
        self.pristine, self.scratch, self.backend = Path(pristine), Path(scratch), backend
        self.gmap = gmap
        self._pid: int | None = None
        self._addr: dict[str, int] = {}   # tensor name -> live base address, for self._pid
        self._signatures: dict[str, bytes] = {}

    @property
    def path(self) -> Path:
        """The file the backend should be loaded from: the pristine model (live flips never touch a
        copy) - a method using `where: live` starts the backend on this once and never reloads it."""
        return self.pristine

    def _located(self, names: set[str]) -> dict[str, int]:
        """Live base address of every name in `names`, locating any not already cached for this PID."""
        pid = self.backend.pid()
        if pid is None:
            raise ProcessGone("the backend has no running process to flip")
        if pid != self._pid:
            self._pid, self._addr = pid, {}
        missing = names - self._addr.keys()
        if missing:
            sigs = {n: self._signature(n) for n in missing}
            found = locate_signatures(pid, sigs)
            if unlocated := missing - found.keys():
                raise TensorNotLocated(f"PID {pid}: tensor(s) not found in memory: {', '.join(sorted(unlocated))}")
            self._addr.update(found)
        return {n: self._addr[n] for n in names}

    def _signature(self, name: str) -> bytes:
        """The tensor's first bytes, straight from the pristine file (never opened for writing)."""
        if name in self._signatures:
            return self._signatures[name]
        t = self.gmap[name]
        with open(self.pristine, "rb") as f:
            f.seek(t.data_offset)
            signature = f.read(min(SIGNATURE_LEN, t.n_bytes))
        self._signatures[name] = signature
        return signature

    def apply(self, bits: list[BitSpec]):
        if not bits:
            return []
        addr = self._located({b.tensor for b in bits})
        patch = []
        try:
            for b in bits:
                in_tensor = b.byte_offset - self.gmap[b.tensor].data_offset
                old, new = flip_byte(self._pid, addr[b.tensor] + in_tensor, b.bit_in_byte)
                patch.append({"tensor": b.tensor, "in_tensor": in_tensor, "bit_in_byte": b.bit_in_byte,
                             "old_byte": old, "new_byte": new})
        except ProcessGone:
            try:
                self.restore(patch)   # a partly applied call must not leave its first flips behind
            except ProcessGone:
                pass   # the process really is gone: nothing left to undo
            raise
        return patch

    def restore(self, patch) -> None:
        if not patch:
            return
        for p in reversed(patch):
            flip_byte(self._pid, self._addr[p["tensor"]] + p["in_tensor"], p["bit_in_byte"])

    def verify_clean(self) -> bool:
        """Every tensor located so far still starts (its first SIGNATURE_LEN bytes) with the pristine
        file's bytes - cheap, and enough to catch a flip that wasn't restored. Unlike `file`'s full-byte
        comparison, it can't see a stray flip past that prefix, or in a tensor never located this run."""
        if not self._addr or self._pid is None:
            return True
        try:
            with open(f"/proc/{self._pid}/mem", "rb") as memf:
                for name, addr in self._addr.items():
                    memf.seek(addr)
                    live = memf.read(SIGNATURE_LEN)
                    if live != self._signature(name):
                        return False
        except OSError:
            return False
        return True
