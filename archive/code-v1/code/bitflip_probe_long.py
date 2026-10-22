#!/usr/bin/env python3
"""Deep probe: a single (or a few) bit-flip(s) against the 27-prompt long
prompt bank, to catch corruption the 5-question canary set would miss - e.g.
a flip that only breaks math or code, but not language.

For each --seeds value, flips the same --num-flips/--bit-class config at a
different random location and scores it against every prompt in the bank. A
clean baseline (no flip) is always included first for comparison.

Everything goes to --outdir: results.json, answers.csv, conditions.csv,
manifests/. The clean reference GGUF is auto-extracted from --ollama-model's
Ollama blob if --clean doesn't already exist.

Run this INSIDE the sandbox VM (see vm/README.md).

Example:
    python3 bitflip_probe_long.py --clean ~/exp/qwen3.5-0.8b.clean.gguf \\
        --outdir ~/exp/deep-probe-1 --num-flips 1 --seeds 1,2,3,4,5

All the actual logic lives in lib/probe_experiment.py - this script is just
the CLI entry point.
"""
from __future__ import annotations

from lib.probe_experiment import build_arg_parser, run
from lib.prompts import load_long_prompts

if __name__ == "__main__":
    run(build_arg_parser(__doc__).parse_args(), load_long_prompts())
