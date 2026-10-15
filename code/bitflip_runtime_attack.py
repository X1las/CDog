#!/usr/bin/env python3
"""Simulate a live-memory (RAM) bit-flip attack against a running Ollama /
llama.cpp process, instead of corrupting a GGUF file on disk.

Ollama typically loads model weights into a subprocess (argv containing
"runner"). This script:
  1. Reads a clean GGUF file (read-only, never modified) to get each
     selected tensor's real byte content as a "signature".
  2. Scans the target process's memory (/proc/<pid>/maps + /proc/<pid>/mem)
     for that signature to find where the tensor's live bytes are.
  3. Flips bits directly in the running process's memory via /proc/<pid>/mem.

MUST be run as root (sudo) - the target process usually runs as a different
Linux user (e.g. Ollama's dedicated "ollama" system user), and writing
another process's memory requires CAP_SYS_PTRACE.

The flip is only in RAM: it disappears if the process restarts, and the
GGUF file on disk is never touched.

Examples:
    # auto-detect the Ollama runner process, just locate a tensor (no write)
    sudo python3 bitflip_runtime_attack.py model.gguf --tensor-pattern "blk\\.0\\.attn_q" --dry-run

    # flip 5 random raw bits live in the running process
    sudo python3 bitflip_runtime_attack.py model.gguf --num-flips 5 --seed 1 --yes

All the actual attack logic lives in lib/runtime_flip.py - this script is
just the CLI entry point.
"""
from __future__ import annotations

from lib.runtime_flip import build_arg_parser, run

if __name__ == "__main__":
    run(build_arg_parser(__doc__).parse_args())
