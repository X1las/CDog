"""`where: file`: flip a private copy of the model on disk, then restore it.

One scratch copy per worker, made once from the pristine file (never opened for writing). A method calls
`apply(bits)` to write the flips and `restore(patch)` to put the old bytes back, so the next condition
starts clean. Every flip is journalled before the bytes are written (the journal holds every flip not yet restored,
so a method that keeps flips across several `apply` calls is covered too), so a crash between `apply`
and `restore` is rolled back the next time the worker opens the copy. An `apply` that fails partway restores
what it wrote before raising, and a failed restore prevents further applies until the next start.
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import tempfile
from pathlib import Path

from ..blocks import BitSpec, Where
from ..registry import register


@register("where", "file")
class FileWhere(Where):
    """A scratch copy of the GGUF, flipped in place and restored, with a crash-safe undo journal."""

    def __init__(self, pristine: Path, scratch: Path, backend=None, gmap=None):
        self.pristine, self.scratch, self.backend = Path(pristine), Path(scratch), backend
        self.journal = self.scratch.with_suffix(self.scratch.suffix + ".undo")
        self._stack: list = []   # every (offset, old byte) applied and not yet restored, oldest first
        self._restore_failed = False
        self.lock_path = self.scratch.with_suffix(self.scratch.suffix + ".lock")
        self.scratch.parent.mkdir(parents=True, exist_ok=True)
        self._lock_fh = open(self.lock_path, "a+b")
        try:
            try:
                fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as e:
                raise RuntimeError(f"scratch copy is already in use: {self.scratch}") from e
            if not self.scratch.exists() or self.scratch.stat().st_size != self.pristine.stat().st_size:
                shutil.copyfile(self.pristine, self.scratch)
                self.journal.unlink(missing_ok=True)
            elif self.journal.exists():                 # a previous run died mid-flip: roll it back
                self._write_back(json.loads(self.journal.read_text()))
                self.journal.unlink()
            self._fh = open(self.scratch, "r+b")
            if not self.verify_clean():
                raise RuntimeError(f"scratch copy {self.scratch} differs from {self.pristine}; delete it and retry")
        except BaseException:
            if getattr(self, "_fh", None) is not None:
                self._fh.close()
                self._fh = None
            self._lock_fh.close()
            self._lock_fh = None
            raise

    def _write_back(self, patch) -> None:
        """Restore each (offset, old byte), applied in reverse so a byte flipped twice ends up original."""
        with open(self.scratch, "r+b") as f:
            for off, old in reversed(patch):
                f.seek(off)
                f.write(bytes([old]))

    def _write_journal(self, stack) -> None:
        """Publish a complete recovery record without truncating the current one in place."""
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.journal.parent,
                                             prefix=f".{self.journal.name}.", suffix=".tmp",
                                             delete=False) as f:
                temp_path = Path(f.name)
                json.dump(stack, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_path, self.journal)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def apply(self, bits: list[BitSpec]):
        if self._restore_failed:
            raise RuntimeError(f"scratch copy {self.scratch} still holds flips that couldn't be restored; "
                               f"start the run again to roll them back from {self.journal.name}")
        if not bits:
            return []
        originals: dict[int, int] = {}
        cur: dict[int, int] = {}
        for b in bits:
            if b.byte_offset not in originals:
                self._fh.seek(b.byte_offset)
                originals[b.byte_offset] = cur[b.byte_offset] = self._fh.read(1)[0]
            cur[b.byte_offset] ^= (1 << b.bit_in_byte)
        patch = list(originals.items())
        next_stack = [*self._stack, *patch]
        self._write_journal(next_stack)
        self._stack = next_stack
        try:
            for off, val in cur.items():
                self._fh.seek(off)
                self._fh.write(bytes([val]))
            self._fh.flush()
        except BaseException as error:
            try:
                self.restore(patch)
            except BaseException as restore_error:
                raise restore_error from error
            raise
        return patch

    def restore(self, patch) -> None:
        if not patch:
            return
        if len(patch) > len(self._stack) or self._stack[-len(patch):] != patch:
            raise RuntimeError("file patches must be restored in reverse application order")
        try:
            for off, old in reversed(patch):
                self._fh.seek(off)
                self._fh.write(bytes([old]))
            self._fh.flush()
            next_stack = self._stack[:-len(patch)]
            self._write_journal(next_stack)
            self._stack = next_stack
            if not self._stack:
                self.journal.unlink(missing_ok=True)
            self._restore_failed = False
        except BaseException:
            self._restore_failed = True
            raise

    def verify_clean(self) -> bool:
        """Full byte comparison against the pristine file (once per run, not per condition). A direct read,
        not filecmp: a bit flip keeps the size and mtime, which filecmp's cache keys on, so it would return
        a stale answer for a file flipped and restored in place."""
        self._fh.flush()
        if self.scratch.stat().st_size != self.pristine.stat().st_size:
            return False
        with open(self.pristine, "rb") as a, open(self.scratch, "rb") as b:
            while True:
                ca, cb = a.read(1 << 20), b.read(1 << 20)
                if ca != cb:
                    return False
                if not ca:
                    return True

    def close(self) -> None:
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None
        if getattr(self, "_lock_fh", None) is not None:
            self._lock_fh.close()
            self._lock_fh = None
