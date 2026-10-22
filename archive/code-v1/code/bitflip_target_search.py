#!/usr/bin/env python3
"""Inverse test: search for bit-flips that make the model give a specific,
attacker-chosen answer (e.g. "bagel") to a question (e.g. "What is the
capital of France?"), instead of measuring how much random flips break it.

Two strategies: `guided` (hill-climb on the target's log-probability) and
`random` (blind cumulative flips). Exit code 0 = target produced, 1 = budget
exhausted without producing it. Starts from the clean GGUF, which is auto-
extracted from --ollama-model's Ollama blob if --clean doesn't exist.

Run this INSIDE the sandbox VM (see vm/README.md).

Example:
    python3 bitflip_target_search.py --clean ~/exp/qwen3.5-0.8b.clean.gguf \\
        --outdir ~/exp/target-1 --target bagel --strategy guided \\
        --max-steps 20 --candidates 8

All the actual logic lives in lib/target_experiment.py - this script is just
the CLI entry point.
"""
from __future__ import annotations

from lib.target_experiment import main

if __name__ == "__main__":
    main(__doc__)
