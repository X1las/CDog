#!/usr/bin/env bash
# EXP-0: build llama.cpp at the pinned commit, fetch pinned models/data, validate the harness.
# First run ~30 min (build ~8 min, 1.6 GB of downloads); repeat runs ~15 min. Safe to re-run (idempotent).
# Windows: run from Git Bash (needs Visual Studio "Desktop development with C++"). Linux/macOS: needs cmake + a C++ compiler.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

$PY exp0_harness/setup.py all                 # git fetch pinned commit, cmake build, download + sha256-verify models and datasets
$PY exp0_harness/env_report.py                # -> ENVIRONMENT.md / .json
$PY exp0_harness/test_flip_semantics.py       # offset math vs gguf-py, every field/bit/coordinate of 4 real blocks
$PY exp0_harness/noise_floor.py               # repeatability, thread invariance, sub-threshold controls, null floor vs depth
$PY exp0_harness/smoke_flip.py                # protocol 0.6: d bit 14 in a mid-network block
$PY exp0_harness/build_manifest.py            # baseline hashes + localisation self-test
$PY exp0_harness/accept.py                    # -> results/acceptance.md ; non-zero exit if any criterion fails
