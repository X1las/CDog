"""Ensures a clean reference GGUF file is available for an experiment,
extracting it from an installed Ollama model's blob storage if it doesn't
already exist on disk. Lets every experiment script be self-sufficient
(no separate host-side setup step needed before running one).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

MANIFEST_ROOT = Path("/usr/share/ollama/.ollama/models/manifests/registry.ollama.ai/library")
BLOB_ROOT = Path("/usr/share/ollama/.ollama/models/blobs")


def ensure_clean_gguf(path: Path, ollama_model: str) -> Path:
    """Return `path` (expanded), extracting it from `ollama_model`'s GGUF
    blob first if it doesn't already exist there."""
    path = Path(path).expanduser()
    if path.exists():
        return path

    name, _, tag = ollama_model.partition(":")
    manifest = json.loads((MANIFEST_ROOT / name / tag).read_text())
    digest = next(layer["digest"].replace(":", "-") for layer in manifest["layers"]
                  if layer["mediaType"].endswith(".model"))

    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(BLOB_ROOT / digest, path)
    print(f"[gguf_source] extracted {ollama_model} -> {path}")
    return path
