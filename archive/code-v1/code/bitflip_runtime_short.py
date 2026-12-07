#!/usr/bin/env python3
"""Control/before/during/after live RAM bit-flip attack against an
already-running Ollama model, scored against the 5-prompt canary set.

Unlike bitflip_disk_short.py (which corrupts a GGUF file COPY), this attacks
the WEIGHTS OF AN ALREADY-RUNNING Ollama model in place. Each round asks the
canary set 4 times: control (no attack), before (pre-attack), during (while
the attack subprocess is running), after (post-attack). Needs passwordless
sudo for the attack subprocess (the Vagrant "vagrant" user has this by
default); otherwise run this whole script with sudo instead.

Everything goes to --outdir: results.json, answers.csv, rounds.csv,
perf_samples.csv, manifests/. The clean reference GGUF (needed to locate
tensors in the live process's memory) is auto-extracted from --model's
Ollama blob if --gguf doesn't already exist.

Run this INSIDE the sandbox VM (see vm/README.md).

Example:
    python3 bitflip_runtime_short.py --model qwen3.5:0.8b \\
        --gguf ~/exp/qwen3.5-0.8b.clean.gguf --outdir ~/exp/runtime-1 --rounds 10

All the actual logic lives in lib/runtime_experiment.py - this script is
just the CLI entry point, wired to the short (5-question) prompt set.
"""
from __future__ import annotations

from lib.prompts import load_short_prompts
from lib.runtime_experiment import build_arg_parser, run

if __name__ == "__main__":
    run(build_arg_parser(__doc__).parse_args(), load_short_prompts())
