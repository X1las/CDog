"""What a run's environment.json records (03 §7.1): enough to tell results from different machines,
builds or models apart (D6), and never mix them without a label."""
from __future__ import annotations

import os
import platform
import re
import socket
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import psutil

from . import config
from .backends import llamacpp
from .fetch import sha256
from .gguf import GGUFMap

PACKAGES = ["cdogsim", "gguf", "numpy", "pandas", "psutil", "pydantic", "PyYAML", "requests", "scipy", "typer"]


def _cpu() -> dict:
    info = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
    name = re.search(r"^model name\s*:\s*(.+)$", info, re.M)
    flags = re.search(r"^flags\s*:\s*(.+)$", info, re.M)
    flags = set(flags.group(1).split()) if flags else set()
    return {"model": name.group(1) if name else platform.processor(), "cores": os.cpu_count(),
            **{f: f in flags for f in ("avx2", "fma", "f16c", "hypervisor")}}


def _virtualisation() -> str:
    try:
        out = subprocess.run(["systemd-detect-virt"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "none"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def git() -> dict:
    def run(*args):
        p = subprocess.run(["git", "-C", str(config.REPO_DIR), *args], capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None
    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--", "sim")
    return {"commit": commit, "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "sim_dirty": bool(status) if status is not None else None}


def collect(resolved, profile_name: str, profile: config.Profile) -> dict:
    """Takes a few seconds: it hashes the model file, so the record says which file actually ran."""
    model_file = config.model_path(resolved.sim.model)
    cfg = resolved.backend.params
    try:
        os_name = platform.freedesktop_os_release().get("PRETTY_NAME", platform.system())
    except OSError:
        os_name = platform.platform()
    datasets = config.load_datasets()
    return {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": socket.gethostname(),
        "os": os_name,
        "kernel": platform.release(),
        "virtualisation": _virtualisation(),
        "cpu": _cpu(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 2),
        "swap_gb": round(psutil.swap_memory().total / 2**30, 2),
        "profile": {"name": profile_name, **profile.model_dump()},
        "python": platform.python_version(),
        "packages": {p: _version(p) for p in PACKAGES},
        "llamacpp": {"release": cfg.release, "archive_sha256": cfg.sha256, "version": llamacpp.version(cfg),
                     "flags": cfg.flags},
        "model": {"name": resolved.sim.model, "file": model_file.name, "sha256_pinned": resolved.model.sha256,
                  "sha256_ok": model_file.exists() and sha256(model_file) == resolved.model.sha256,
                  **(GGUFMap.load(model_file).summary() if model_file.exists() else {})},
        "datasets": {n: d.sha256 for n, d in datasets.items()},
        "git": git(),
        "argv": sys.argv,
    }


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None
