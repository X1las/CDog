#!/usr/bin/env python3
"""Inverse test, LIVE MEMORY version: search for bit-flips in an ALREADY-
RUNNING Ollama model's RAM (via /proc/<pid>/mem) that make it give a
specific, attacker-chosen answer (e.g. "bagel") to a question (e.g. "What is
the capital of France?"). Same idea as bitflip_target_search.py, but it
attacks the live process in place instead of a corrupted GGUF file copy -
flips disappear the moment the process restarts, the model file on disk is
never touched.

Two strategies: `guided` (hill-climb on the target's log-probability) and
`random` (blind cumulative flips). Exit code 0 = target produced, 1 = budget
exhausted without producing it. Starts from the clean GGUF (used only to
locate tensors in memory), auto-extracted from --model's Ollama blob if
--gguf doesn't exist.

MUST be run entirely as root (sudo) - every candidate writes another
process's memory.

Run this INSIDE the sandbox VM (see vm/README.md).

Example:
    sudo python3 bitflip_runtime_target_search.py --model qwen3.5:0.8b \\
        --gguf ~/exp/qwen3.5-0.8b.clean.gguf --outdir ~/exp/runtime-target-1 \\
        --target bagel --strategy guided --max-steps 20 --candidates 8

All the actual logic lives in lib/runtime_target_experiment.py - this script
is just the CLI entry point.
"""
from __future__ import annotations

from lib.runtime_target_experiment import main

if __name__ == "__main__":
    main(__doc__)
