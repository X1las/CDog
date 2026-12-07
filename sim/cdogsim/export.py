"""`cdogsim export`: write the flipped model of a finished run to a GGUF file you can serve and chat with.

A run never leaves a flipped file behind: `where: file` restores its scratch copy and `where: live` only ever
flipped the memory of a backend process. What a run does keep is the manifest of each condition (the flips it
accepted: byte offset in the file and bit in the byte). `export` copies the clean model and applies a manifest
to the copy. The clean model is only read.
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
from pathlib import Path

import yaml

from . import config, sweep
from .fetch import sha256
from .runner import RunError, resolve_run_dir


def _umask() -> int:
    """The process umask. Reading it means setting it, so it is set back at once (`export` is single-threaded)."""
    mask = os.umask(0)
    os.umask(mask)
    return mask


def _manifests(run_dir: Path) -> dict[str, Path]:
    return {p.name.removesuffix(".jsonl.gz"): p for p in sorted((run_dir / "manifests").glob("*.jsonl.gz"))}


def _pick(run_dir: Path, condition: str | None) -> Path:
    found = _manifests(run_dir)
    if not found:
        raise RunError(f"{run_dir} has no manifests/: this run kept no flip list (no condition accepted a flip)")
    if condition is None:
        if len(found) > 1:
            raise RunError(f"{run_dir.name} has {len(found)} manifests, pass --condition with one of:\n  "
                           + "\n  ".join(found))
        return next(iter(found.values()))
    for name in (condition, sweep.safe_name(condition)):
        if name in found:
            return found[name]
    raise RunError(f"no manifest for condition {condition!r} in {run_dir.name}; they are:\n  " + "\n  ".join(found))


def export(run: str | Path, out: Path | None = None, condition: str | None = None,
           force: bool = False) -> tuple[Path, int]:
    """Write the run's flipped model to `out` (default: <home>/flipped/<simulation>_<run>[_<condition>].gguf).
    Returns the file and the number of bits flipped in it."""
    run_dir = resolve_run_dir(run)
    manifest = _pick(run_dir, condition)
    model = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))["model"]
    pristine = config.model_path(model)
    if not pristine.exists():
        raise RunError(f"model {model} is not fetched: `cdogsim fetch {model}`")
    want = config.load_models()[model].sha256
    if sha256(pristine) != want:
        raise RunError(f"{pristine} doesn't match the sha256 in models.yaml: delete it and fetch again")
    if out is None:
        suffix = "" if condition is None else "_" + manifest.name.removesuffix(".jsonl.gz")
        out = config.home() / "flipped" / f"{run_dir.parent.name}_{run_dir.name}{suffix}.gguf"
    out = Path(out)
    if out.exists() and out.resolve() == pristine.resolve():
        raise RunError(f"{out} is the clean model: choose another --out")
    if out.exists() and not force:
        raise RunError(f"{out} already exists: choose another --out, or pass --force to overwrite it")

    with gzip.open(manifest, "rt", encoding="utf-8") as f:
        flips = [json.loads(line) for line in f if line.strip()]
    if modes := sorted({fl["mode"] for fl in flips if "mode" in fl}):
        # encrypted_flip_compare records every flip once per cipher mode (gcm, ctr): applying them all would
        # flip each bit twice and write the clean model back; a GCM flip has no plaintext model at all.
        raise RunError(f"{manifest.name} is an encryption run's manifest (modes {', '.join(modes)}): its flips hit "
                       "the ciphertext, not the model, so there is no flipped model to export")
    size = pristine.stat().st_size
    for fl in flips:
        if not 0 <= fl["byte_offset"] < size or not 0 <= fl["bit_in_byte"] < 8:
            raise RunError(f"flip at byte {fl['byte_offset']} bit {fl['bit_in_byte']} doesn't fit {pristine} "
                           f"({size} bytes): the run used another file?")

    out.parent.mkdir(parents=True, exist_ok=True)
    # A half-written copy never carries the final name, and each export owns its own staging file: two exports
    # to the same --out can't patch, replace or unlink each other's copy (mkstemp creates the name atomically).
    fd, name = tempfile.mkstemp(dir=out.parent, prefix=out.name + ".", suffix=".part")
    os.close(fd)
    tmp = Path(name)
    try:
        shutil.copyfile(pristine, tmp)
        with open(tmp, "r+b") as f:
            for fl in flips:   # in manifest order; a byte flipped twice goes back, as in `where: file`
                f.seek(fl["byte_offset"])
                b = f.read(1)[0]
                f.seek(fl["byte_offset"])
                f.write(bytes([b ^ (1 << fl["bit_in_byte"])]))
        os.chmod(tmp, 0o666 & ~_umask())   # mkstemp makes it 0600: give it a plain new file's permissions
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    return out, len(flips)
