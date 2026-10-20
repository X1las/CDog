#!/usr/bin/env python3
"""Extract the GGUF model-weight blob for an installed Ollama model into a
plain .gguf file, for use as --clean/--gguf with the bitflip_*.py scripts.
Idempotent: does nothing if the output file already exists.

Usage: python3 extract_clean_gguf.py <name> <tag> <output_path>
Example: python3 extract_clean_gguf.py qwen3.5 0.8b ~/exp/qwen3.5-0.8b.clean.gguf

Every bitflip_*.py experiment script already does this extraction
automatically, so this standalone script is only needed for manual/ad-hoc
setup. All the actual logic lives in lib/gguf_source.py.
"""
from __future__ import annotations

import sys

from lib.gguf_source import ensure_clean_gguf

if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: extract_clean_gguf.py <name> <tag> <output_path>")
    ensure_clean_gguf(sys.argv[3], f"{sys.argv[1]}:{sys.argv[2]}")
