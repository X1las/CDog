"""`cdogsim doctor`: can this machine run simulations, and do its results repeat? (03 §8.3)

Each check gives PASS, WARN, FAIL or SKIP and one line of detail; any FAIL makes the exit code 1.
The last two checks run the model: a short llama-server answer, and two clean llama-perplexity runs
that must give identical logits (B2: clean vs clean is exactly 0).
"""
from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import psutil

from . import config
from .backends.llamacpp import LlamacppBackend
from .fetch import sha256

TOOLS = ["llama-server", "llama-perplexity", "llama-completion", "llama-tokenize"]
SHARED_FS = {"vboxsf", "9p", "virtiofs", "nfs", "nfs4", "cifs", "smb3", "fuse.sshfs"}
PROMPT = "What is the capital of France? Answer in one sentence."


@dataclass
class Check:
    name: str
    status: str  # PASS | WARN | FAIL | SKIP
    detail: str


def run(profile_name: str, model_name: str | None = None) -> Iterator[Check]:
    yield (c := check_platform())
    if c.status == "FAIL":
        return
    yield check_cpu()
    try:
        profile = config.load_profile(profile_name)
    except ValueError as e:
        yield Check("profile", "FAIL", str(e))
        return
    yield check_profile(profile_name, profile)
    yield check_work_folder()
    yield check_repo()

    cfg = config.load_backends()["llamacpp"]
    yield (llama := check_llamacpp(cfg))
    datasets = config.load_datasets()
    yield from check_datasets(datasets)
    model_checks, fetched = check_models(config.load_models())
    yield from model_checks

    model = _pick_model(fetched, model_name)
    if llama.status == "FAIL" or model is None:
        why = "llama.cpp is not installed" if llama.status == "FAIL" else (
            f"model {model_name!r} is not fetched" if model_name else
            "no model fetched (e.g. `cdogsim fetch qwen2.5-0.5b-q4km`)")
        yield Check("generation", "SKIP", why)
        yield Check("determinism", "SKIP", why)
        return
    yield check_generation(cfg, model, profile.threads)
    yield check_determinism(cfg, model, config.dataset_path(datasets["wikitext_512"]), profile.threads)


# The machine.

def check_platform() -> Check:
    if sys.platform != "linux":
        return Check("platform", "FAIL", f"runs are Linux-only (E7), this is {sys.platform}: use the VM (vm/)")
    distro = platform.freedesktop_os_release().get("PRETTY_NAME", "Linux")
    return Check("platform", "PASS", f"{distro}, Python {platform.python_version()}")


def check_cpu() -> Check:
    info = Path("/proc/cpuinfo").read_text()
    name = re.search(r"^model name\s*:\s*(.+)$", info, re.M)
    flags = set(re.search(r"^flags\s*:\s*(.+)$", info, re.M).group(1).split())
    missing = [f for f in ("avx2", "fma", "f16c") if f not in flags]
    detail = f"{name.group(1) if name else '?'}, {os.cpu_count()} cores"
    if missing:
        return Check("cpu", "WARN", f"{detail}; no {', '.join(missing)}: llama.cpp takes a slower code path, "
                                    "so timings aren't comparable with other machines")
    return Check("cpu", "PASS", f"{detail}, AVX2 + FMA + F16C")


def check_profile(name: str, p: config.Profile) -> Check:
    cores, ram = os.cpu_count(), psutil.virtual_memory().total / 2**30
    detail = (f"{name}: {p.workers} worker(s) x {p.threads} thread(s); wants {p.vm_cores} cores, {p.vm_ram_gb:g} GB; "
              f"has {cores} cores, {ram:.1f} GB")
    if p.smoke_only:
        detail += "; smoke runs only"
    if ram < 0.85 * p.vm_ram_gb:  # a VM sees a little less than it was given
        return Check("profile", "FAIL", detail + ": not enough RAM, models would swap. Use a smaller --profile")
    if cores < p.vm_cores:
        return Check("profile", "WARN", detail + ": fewer cores than the profile, runs will be slower")
    return Check("profile", "PASS", detail)


def _fs_type(path: Path) -> str:
    path = str(path.resolve())
    mounts = [m for m in psutil.disk_partitions(all=True) if path == m.mountpoint or
              path.startswith(m.mountpoint.rstrip("/") + "/")]
    return max(mounts, key=lambda m: len(m.mountpoint)).fstype if mounts else "?"


def check_work_folder() -> Check:
    h = config.home()
    h.mkdir(parents=True, exist_ok=True)
    fs, free = _fs_type(h), shutil.disk_usage(h).free / 2**30
    detail = f"{h} ({fs}, {free:.0f} GB free)"
    if fs in SHARED_FS:
        return Check("work folder", "FAIL", detail + ": on a shared folder. Set CDOGSIM_HOME to a local disk")
    if free < 5:
        return Check("work folder", "WARN", detail + ": under 5 GB free; each worker needs a scratch copy")
    return Check("work folder", "PASS", detail)


def check_repo() -> Check:
    repo = config.REPO_DIR
    try:
        with tempfile.NamedTemporaryFile(dir=config.SIM_DIR):
            pass
    except OSError as e:
        return Check("repo", "FAIL", f"{repo} is not writable, so results can't be saved: {e}")
    detail = f"{repo} ({_fs_type(repo)})"
    git = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    if git.returncode != 0:
        why = (git.stderr.strip().splitlines() or ["?"])[0]
        return Check("repo", "WARN", f"{detail}; git can't read it, so results won't record the commit: {why}")
    return Check("repo", "PASS", f"{detail}, commit {git.stdout.strip()}")


# What gets downloaded.

def check_llamacpp(cfg: config.Llamacpp) -> Check:
    archive, d = config.llamacpp_archive(cfg), config.llamacpp_dir(cfg)
    if not archive.exists():
        return Check("llama.cpp", "FAIL", "not installed: run `cdogsim fetch llamacpp`")
    if sha256(archive) != cfg.sha256:
        return Check("llama.cpp", "FAIL", f"{archive.name} doesn't match the sha256 in backends.yaml")
    missing = [t for t in TOOLS if not (d / t).exists()]
    if missing:
        return Check("llama.cpp", "FAIL", f"{d} lacks {', '.join(missing)}: delete it and run `cdogsim fetch llamacpp`")
    out = subprocess.run([d / "llama-server", "--version"], capture_output=True, text=True)
    m = re.search(r"build (\d+), commit (\w+)", out.stdout + out.stderr)
    if not m or f"b{m.group(1)}" != cfg.release:
        why = (out.stdout + out.stderr).strip().splitlines()[-1:] or ["no output"]
        return Check("llama.cpp", "FAIL", f"llama-server doesn't run as {cfg.release}: {why[0]}")
    return Check("llama.cpp", "PASS", f"{cfg.release} (commit {m.group(2)}), archive sha256 OK, {d}")


def derive_eval_wiki(zip_path: Path) -> bytes:
    """wikitext_512 (E2): the first 60,000 bytes of WikiText-2's test split, cut back to the previous line end."""
    with zipfile.ZipFile(zip_path) as z:
        head = z.read("wikitext-2-raw/wiki.test.raw")[:60000]
    return head[: head.rfind(b"\n") + 1]


def check_datasets(datasets: dict[str, config.Dataset]) -> Iterator[Check]:
    for name, d in datasets.items():
        path = config.dataset_path(d)
        if not path.exists():
            yield (Check(name, "SKIP", f"not fetched: `cdogsim fetch {name}`") if d.url else
                   Check(name, "FAIL", f"{path} is missing from the repo"))
        elif sha256(path) != d.sha256:
            yield Check(name, "FAIL", f"{path} doesn't match the sha256 in datasets.yaml")
        elif name == "wikitext_512":
            source = config.dataset_path(datasets["wikitext2"])
            if not source.exists():
                yield Check(name, "PASS", "sha256 OK; rebuild not checked: `cdogsim fetch wikitext2`")
            elif hashlib.sha256(derive_eval_wiki(source)).hexdigest() == d.sha256:
                yield Check(name, "PASS", "sha256 OK, and rebuilt from wikitext2 identically (E2)")
            else:
                yield Check(name, "FAIL", "rebuilding it from wikitext2 gives a different file (E2)")
        else:
            yield Check(name, "PASS", "sha256 OK")


def check_models(models: dict[str, config.Model]) -> tuple[list[Check], dict[str, Path]]:
    checks, fetched = [], {}
    for name, m in models.items():
        path = config.model_path(name)
        if not path.exists():
            checks.append(Check(name, "SKIP", f"not fetched: `cdogsim fetch {name}`"))
        elif sha256(path) != m.sha256:
            checks.append(Check(name, "FAIL", f"{path} doesn't match the sha256 in models.yaml: delete it and fetch again"))
        elif not m.loads:
            checks.append(Check(name, "PASS", f"sha256 OK, {m.size / 1e9:.2f} GB; for `cdogsim tensors` only (loads: false)"))
        else:
            checks.append(Check(name, "PASS", f"sha256 OK, {m.size / 1e9:.2f} GB"))
            fetched[name] = path
    return checks, fetched


def _pick_model(fetched: dict[str, Path], name: str | None) -> Path | None:
    if name:
        return fetched.get(name)
    return min(fetched.values(), key=lambda p: p.stat().st_size, default=None)


# Running the model, through the backend every simulation uses.

def _backend(cfg: config.Llamacpp, model: Path, threads: int) -> LlamacppBackend:
    b = LlamacppBackend(cfg, threads, config.home() / "logs" / "doctor")
    b.start(model)
    return b


def check_generation(cfg: config.Llamacpp, model: Path, threads: int) -> Check:
    """A short answer on the chat endpoint, asked twice: it must come back identical."""
    with _backend(cfg, model, threads) as b:
        answers = [b.generate(PROMPT, max_tokens=24) for _ in range(2)]
        load_s = b.load_s
    bad = next((a for a in answers if a.status != "ok"), None)
    if bad:
        return Check("generation", "FAIL", f"llama-server {bad.status}: {bad.error}")
    text = answers[0].text.strip()
    detail = (f"{model.stem}: {text.splitlines()[0] if text else ''!r} (loaded in {load_s:.1f} s, "
              f"{answers[0].tokens_per_s:.1f} tok/s, {threads} thread(s))")
    if answers[0].text != answers[1].text:
        return Check("generation", "FAIL", f"{detail}; asked twice, it answered differently: not repeatable")
    if "paris" not in text.lower():
        return Check("generation", "WARN", f"{detail}; same answer twice, but not Paris: is the model file right?")
    return Check("generation", "PASS", f"{detail}; same answer twice")


def check_determinism(cfg: config.Llamacpp, model: Path, text: Path, threads: int) -> Check:
    """Two clean llama-perplexity runs on wikitext_512 must write byte-identical logits (B2)."""
    results = []
    with tempfile.TemporaryDirectory(dir=config.home()) as tmp, _backend(cfg, model, threads) as b:
        for i in (1, 2):
            r = b.perplexity(text, save_logits=Path(tmp) / f"{i}.kld")
            if r["status"] != "ok":
                return Check("determinism", "FAIL", f"llama-perplexity {r['status']}: {r.get('error', '')}")
            results.append(r)
        same = sha256(Path(tmp) / "1.kld") == sha256(Path(tmp) / "2.kld")
    detail = (f"{model.stem} on wikitext_512: PPL {results[0]['ppl']:.4f}, "
              f"{sum(r['wall_s'] for r in results) / 2:.1f} s per run ({threads} thread(s))")
    if not same:
        return Check("determinism", "FAIL", f"{detail}; two clean runs gave different logits: results won't repeat")
    return Check("determinism", "PASS", f"{detail}; two clean runs gave identical logits (KLD exactly 0)")
