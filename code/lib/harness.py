"""Shared scaffolding for every bitflip_*_experiment.py test harness: logging,
hashing, machine-environment capture, prompt scoring, and generic CSV/JSON
writers. Each experiment script stays a thin "outline" - it supplies *what*
to run (conditions/rounds/phases) and *which* extra fields its own results
need, while everything repetitive lives here.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path
from typing import Callable, Iterable

from .ollama_client import generate
from .perf import PerfMonitor

LIB_DIR = Path(__file__).resolve().parent


def lib_files() -> list[Path]:
    """Every lib/*.py module, for provenance hashing in environment()."""
    return sorted(LIB_DIR.glob("*.py"))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_text(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f"<unavailable: {e}>"


def distinct_word_ratio(text: str) -> float:
    """Crude degeneration hint: low ratio = repetitive/looping output."""
    words = re.findall(r"\w+", text.lower())
    return round(len(set(words)) / len(words), 3) if words else 0.0


def environment(gguf: Path, scripts: list[Path]) -> dict:
    """Everything needed to describe the test machine + script provenance in
    the report. `scripts` is every file whose content matters for
    reproducing the run (the harness itself, the attack script it drives,
    shared lib modules, prompt data files, ...)."""
    cpuinfo = Path("/proc/cpuinfo").read_text()
    model = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.M)
    meminfo = Path("/proc/meminfo").read_text()
    mem_kb = int(re.search(r"^MemTotal:\s*(\d+)", meminfo, re.M).group(1))
    os_release = dict(
        line.split("=", 1) for line in Path("/etc/os-release").read_text().splitlines() if "=" in line
    )
    try:
        gguf_version = importlib.metadata.version("gguf")  # the gguf module has no __version__
    except importlib.metadata.PackageNotFoundError:
        gguf_version = "not installed"
    import numpy
    return {
        "hostname": platform.node(),
        "os": os_release.get("PRETTY_NAME", "").strip('"'),
        "kernel": platform.release(),
        "cpu_model": model.group(1) if model else "unknown",
        "cpu_count": os.cpu_count(),
        "cpu_flags_avx2": " avx2" in cpuinfo,
        "mem_total_mb": round(mem_kb / 1024),
        "virtualization": run_text(["systemd-detect-virt"]),
        "disk_free_gb": round(os.statvfs(gguf.parent).f_bavail * os.statvfs(gguf.parent).f_frsize / 1e9, 1),
        "ollama_version": run_text(["ollama", "--version"]),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "gguf": gguf_version,
        "clean_model": str(gguf),
        "clean_model_bytes": gguf.stat().st_size,
        "clean_model_sha256": sha256(gguf),
        "scripts_sha256": {p.name: sha256(p) for p in scripts},
    }


def ask_prompts(model: str, prompts: list[tuple], *, mon: PerfMonitor | None = None,
                 label: str | None = None, after_first: Callable[[], None] | None = None) -> list[dict]:
    """Ask every prompt in `prompts` (id, text, check) against `model`, score
    and log each answer. If `mon`/`label` are given, perf samples for each
    prompt are labelled "{label}:{prompt_id}". If `after_first` is given, it
    runs once the first answer comes back (e.g. to capture a freshly-loaded
    model's runner PID)."""
    answers = []
    for i, (prompt_id, prompt_text, check) in enumerate(prompts):
        if mon is not None and label is not None:
            mon.label = f"{label}:{prompt_id}"
        ans = generate(model, prompt_text)
        ans.update(id=prompt_id, prompt=prompt_text,
                   correct=ans["error"] is None and check(ans["response"]),
                   distinct_word_ratio=distinct_word_ratio(ans["response"]))
        answers.append(ans)
        shown = ans["error"] or ans["response"].strip()[:60].replace("\n", " ")
        tag = f"{label}:{prompt_id}" if label else prompt_id
        log(f"  [{tag}] {'OK ' if ans['correct'] else 'BAD'} {ans.get('tokens_per_s', '-')} tok/s {shown!r}")
        if i == 0 and after_first is not None:
            after_first()
    return answers


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2))


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
