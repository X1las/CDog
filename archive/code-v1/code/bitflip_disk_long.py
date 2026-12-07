#!/usr/bin/env python3
"""Severity sweep: RANDOM vs TARGETED disk bit-flips scored against the
27-prompt long prompt bank (knowledge, math, logic, language, translation,
code, instruction-following, summarization), while monitoring system
performance.

Everything goes to --outdir: results.json, answers.csv, conditions.csv,
perf_samples.csv, manifests/. The clean reference GGUF is auto-extracted
from --ollama-model's Ollama blob if --clean doesn't already exist.

Run this INSIDE the sandbox VM (see vm/README.md).

Example:
    python3 bitflip_disk_long.py --clean ~/exp/qwen3.5-0.8b.clean.gguf \\
        --outdir ~/exp/run-long-2026-10-15 --rounds 10

All the actual logic lives in lib/disk_experiment.py - this script is just
the CLI entry point, wired to the long (27-question) prompt bank.
"""
from __future__ import annotations

from lib.disk_experiment import build_arg_parser, run
from lib.prompts import load_long_prompts

if __name__ == "__main__":
    run(build_arg_parser(__doc__).parse_args(), load_long_prompts())
