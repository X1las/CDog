"""`cdogsim fetch`: download anything pinned in sim/configs/ by name, and verify its sha256.

A file that is already there with the right hash is not downloaded again. A file with the wrong
hash is never kept.
"""
from __future__ import annotations

import hashlib
import shutil
import tarfile
import tempfile
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download
from rich.progress import DownloadColumn, Progress, TransferSpeedColumn

from . import config


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or None
        with open(part, "wb") as f, Progress(*Progress.get_default_columns(), DownloadColumn(),
                                            TransferSpeedColumn(), transient=True) as bar:
            task = bar.add_task(dest.name, total=total)
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.advance(task, len(chunk))
    part.replace(dest)


def _verified(path: Path, want: str) -> bool:
    return path.exists() and sha256(path) == want


def _fetch_file(dest: Path, want_sha: str, get) -> Path:
    """Run `get(dest)` unless dest already has the right hash; then verify, or delete and fail."""
    if _verified(dest, want_sha):
        return dest
    get(dest)
    got = sha256(dest)
    if got != want_sha:
        dest.unlink()
        raise RuntimeError(f"{dest.name}: sha256 is {got}, the config pins {want_sha}. Deleted it.")
    return dest


def _get_hf(src: config.HFSource):
    def get(dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            got = hf_hub_download(src.hf, src.file, revision=src.revision, local_dir=tmp)
            Path(got).replace(dest)
    return get


def fetch_model(name: str, m: config.Model) -> Path:
    get = _get_hf(m.source) if isinstance(m.source, config.HFSource) else (lambda d: _download(m.source.url, d))
    return _fetch_file(config.model_path(name), m.sha256, get)


def fetch_dataset(d: config.Dataset) -> Path:
    path = config.dataset_path(d)
    if d.path:  # committed: nothing to download, only check it
        if not _verified(path, d.sha256):
            raise RuntimeError(f"{path} is missing or has the wrong sha256")
        return path
    return _fetch_file(path, d.sha256, lambda dest: _download(d.url, dest))


def fetch_llamacpp(cfg: config.Llamacpp) -> Path:
    archive = _fetch_file(config.llamacpp_archive(cfg), cfg.sha256, lambda dest: _download(cfg.archive_url, dest))
    target = config.llamacpp_dir(cfg)
    if not (target / "llama-server").exists():
        shutil.rmtree(target, ignore_errors=True)
        with tarfile.open(archive) as tar:
            tar.extractall(target.parent, filter="tar")
    return target


def quant_mix_line(path: Path) -> str:
    """`Q8_0 99.8 % (7,456 blocks), F32 0.2 %`: what the file really holds, whatever its name says (03 §2.1)."""
    from .gguf import GGUFMap
    mix = GGUFMap.load(path).quant_mix()
    return ", ".join(f"{t} {m['share']:.1%}" + (f" ({m['blocks']:,} blocks)" if m["blocks"] else "") for t, m in mix.items())


def fetch(name: str) -> Path:
    """Fetch a model, a dataset or a backend by its name in models.yaml, datasets.yaml or backends.yaml."""
    models, datasets, backends = config.load_models(), config.load_datasets(), config.load_backends()
    if name in models:
        return fetch_model(name, models[name])
    if name in datasets:
        return fetch_dataset(datasets[name])
    if name in backends:
        return fetch_llamacpp(backends[name])
    known = ", ".join([*models, *datasets, *backends])
    raise ValueError(f"{name!r} is not in models.yaml, datasets.yaml or backends.yaml. Known: {known}")
