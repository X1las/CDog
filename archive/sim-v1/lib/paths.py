"""Single place that knows where things live. Everything else imports from here."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
PINS = json.loads((SIM / "pins.json").read_text(encoding="utf-8"))

LLAMA_SRC = SIM / "third_party" / "llama.cpp"
BUILD = SIM / "third_party" / "build"
MODELS = SIM / "models"
DATA = SIM / "data"
EXE = ".exe" if os.name == "nt" else ""


def bin_path(name: str) -> Path:
    """Locate a built llama.cpp binary (Ninja puts it in bin/, VS generator in bin/Release/)."""
    for p in sorted((BUILD / "bin").rglob(name + EXE)):
        if p.is_file():
            return p
    raise FileNotFoundError(f"{name}{EXE} not found under {BUILD / 'bin'} - run exp0_harness/setup.py build")


def model_path(key: str) -> Path:
    """key is 'small' or 'large' (see pins.json)."""
    return MODELS / PINS["models"][key]["file"]


def use_pinned_gguf_py() -> None:
    """Import the gguf package that ships with the *pinned* llama.cpp, not whatever pip has."""
    p = str(LLAMA_SRC / "gguf-py")
    if p not in sys.path:
        sys.path.insert(0, p)
