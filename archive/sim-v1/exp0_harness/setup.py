#!/usr/bin/env python3
"""EXP-0 steps 1-2: fetch the pinned llama.cpp, build it, download + verify the pinned models.

    python exp0_harness/setup.py llama|build|models|all      (idempotent, safe to re-run)

Everything it fetches is pinned in sim/pins.json (commit hash, model URL, model sha256).
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.paths import BUILD, LLAMA_SRC, MODELS, PINS, SIM, model_path  # noqa: E402

TARGETS = ["llama-perplexity", "llama-completion", "llama-tokenize", "llama-bench"]


def run(cmd, **kw):
    print("+", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, **kw)


# --------------------------------------------------------------------------- llama.cpp source
GIT = ["git", "-c", "core.longpaths=true"]  # llama.cpp has deep paths; Windows' 260-char limit bites in nested project dirs


def fetch_llama() -> None:
    pin = PINS["llama_cpp"]["commit"]
    if (LLAMA_SRC / ".git").exists():
        head = subprocess.run(GIT + ["-C", str(LLAMA_SRC), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if head == pin:
            print(f"llama.cpp already at pinned commit {pin[:10]}")
            return
    LLAMA_SRC.mkdir(parents=True, exist_ok=True)
    if not (LLAMA_SRC / ".git").exists():
        run(GIT + ["-C", str(LLAMA_SRC), "init", "-q"])
        run(GIT + ["-C", str(LLAMA_SRC), "remote", "add", "origin", PINS["llama_cpp"]["repo"]])
    run(GIT + ["-C", str(LLAMA_SRC), "fetch", "--depth", "1", "origin", pin])  # GitHub allows fetch-by-SHA
    run(GIT + ["-C", str(LLAMA_SRC), "checkout", "-q", "FETCH_HEAD"])
    head = subprocess.run(GIT + ["-C", str(LLAMA_SRC), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert head == pin, f"checked out {head}, pinned {pin}"


# --------------------------------------------------------------------------- build
def _find_vcvars() -> Path:
    if os.environ.get("VCVARS"):
        return Path(os.environ["VCVARS"])
    cands = [
        r"C:\Program Files\Microsoft Visual Studio\2022\Community",
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional",
        r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise",
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools",
        r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools",
    ]
    for c in cands:
        p = Path(c) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if p.exists():
            return p
    sys.exit("No MSVC found. Install 'Desktop development with C++' or set VCVARS to vcvars64.bat")


def build() -> None:
    cmake_flags = [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=OFF", "-DGGML_METAL=OFF", "-DGGML_VULKAN=OFF",   # CPU-only: the protocol is about CPU inference
        "-DBUILD_SHARED_LIBS=OFF",
        "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=OFF",
        "-DLLAMA_OPENSSL=OFF",
    ]
    if os.name == "nt":
        # MSVC cannot do -march=native, so name the ISA explicitly (Haswell+: AVX2/FMA/F16C/BMI2, no AVX-512).
        cmake_flags += ["-DGGML_NATIVE=OFF", "-DGGML_AVX=ON", "-DGGML_AVX2=ON", "-DGGML_FMA=ON",
                        "-DGGML_F16C=ON", "-DGGML_BMI2=ON", "-DGGML_AVX512=OFF"]
    else:
        cmake_flags += ["-DGGML_NATIVE=ON"]
    cmake_flags += os.environ.get("QW_CMAKE_ARGS", "").split()

    BUILD.mkdir(parents=True, exist_ok=True)
    cfg = ["cmake", "-S", str(LLAMA_SRC), "-B", str(BUILD)] + cmake_flags
    bld = ["cmake", "--build", str(BUILD), "--config", "Release", "-j", str(os.cpu_count() or 4), "--target"] + TARGETS
    if os.name == "nt":
        vc = _find_vcvars()
        ninja = next(iter(vc.parents[3].rglob("ninja.exe")), None) if shutil.which("ninja") is None else None
        gen = ["-G", "Ninja"]
        path_add = f'set "PATH={ninja.parent};%PATH%"\n' if ninja else ""
        bat = BUILD / "_build.bat"
        q = lambda c: " ".join(f'"{x}"' if " " in x else x for x in c)  # noqa: E731
        bat.write_text(
            "@echo off\n"
            f'call "{vc}" >nul\nif errorlevel 1 exit /b 1\n{path_add}'
            f"{q(cfg + gen)}\nif errorlevel 1 exit /b 1\n"
            f"{q(bld)}\nif errorlevel 1 exit /b 1\n"
            "cl 2>&1 | findstr /i \"Version\" > \"%~dp0compiler.txt\"\n",
            encoding="ascii",
        )
        run(["cmd", "/c", str(bat)])
    else:
        run(cfg)
        run(bld)


# --------------------------------------------------------------------------- models
def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def models(which=("main", "smoke")) -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    for key in which:
        m = PINS["models"][key]
        dst = model_path(key)
        if dst.exists() and dst.stat().st_size == m["size"] and _sha256(dst) == m["sha256"]:
            print(f"{key}: {dst.name} present, sha256 OK")
            continue
        part = dst.with_suffix(".part")
        print(f"{key}: downloading {m['url']} ({m['size'] / 1e6:.0f} MB)", flush=True)
        with urllib.request.urlopen(m["url"]) as r, part.open("wb") as f:
            done, last = 0, 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if done - last > 100e6:
                    print(f"   {done / 1e6:.0f} / {m['size'] / 1e6:.0f} MB", flush=True)
                    last = done
        got = _sha256(part)
        if got != m["sha256"]:
            part.unlink()
            sys.exit(f"{key}: sha256 MISMATCH got {got} want {m['sha256']}")
        part.replace(dst)
        print(f"{key}: OK ({dst.name})")


# --------------------------------------------------------------------------- datasets
def datasets() -> None:
    """Fetch eval corpora. sha256 is trust-on-first-use: recorded in pins.json when null, verified afterwards."""
    import json
    import zipfile
    from lib.paths import DATA

    DATA.mkdir(parents=True, exist_ok=True)
    pins_path = SIM / "pins.json"
    pins = json.loads(pins_path.read_text(encoding="utf-8"))
    for key, d in pins["datasets"].items():
        dst = DATA / d["file"]
        if not dst.exists():
            print(f"{key}: downloading {d['url']}", flush=True)
            urllib.request.urlretrieve(d["url"], dst)
        got = _sha256(dst)
        if d["sha256"] is None:
            d["sha256"] = got
            pins_path.write_text(json.dumps(pins, indent=2) + "\n", encoding="utf-8")
            print(f"{key}: first download, pinned sha256 {got}")
        elif d["sha256"] != got:
            sys.exit(f"{key}: sha256 MISMATCH got {got} want {d['sha256']}")
        else:
            print(f"{key}: sha256 OK")
        if d.get("extract") and not (DATA / d["extract"]).exists():
            with zipfile.ZipFile(dst) as z:
                z.extract(d["extract"], DATA)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("llama", "all"):
        fetch_llama()
    if step in ("build", "all"):
        build()
    if step in ("models", "all"):
        models()
    if step in ("datasets", "all"):
        datasets()
