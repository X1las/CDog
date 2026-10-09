#!/usr/bin/env python3
"""Compare RANDOM vs TARGETED bit-flips on a local GGUF model, for the Watchdog
report (SQ3 threat characterisation).

For each condition it:
  1. writes a corrupted COPY of the clean GGUF with bitflip_example.py
     (the clean file and Ollama's own blob are never modified),
  2. imports that copy as a throwaway Ollama model,
  3. asks a fixed set of prompts with temperature 0 + fixed seed (deterministic,
     so any change in the answer is caused by the flip, not by sampling),
  4. records the answers, then deletes the throwaway model and the copy
     (the flip manifest <condition>.gguf.flips.json is kept next to the results).

Each corrupted condition runs once per seed in SEEDS, with --spread size: flips
are drawn uniformly over every candidate bit, so big tensors get proportionally
more of them, like a real random fault.

Run it INSIDE the sandbox VM (see vm/README.md). Results go to a JSON file that
the write-up is built from.

Example:
    python3 bitflip_compare.py \
        --clean ~/CDog/exp/qwen3.5-0.8b.clean.gguf \
        --out   ~/CDog/exp/results.json
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BITFLIP = HERE / "bitflip_example.py"
OLLAMA_URL = "http://localhost:11434/api/generate"

# Fixed prompt set - simple, verifiable, readable by anyone.
PROMPTS = [
    ("capital", "What is the capital of France? Answer in one short sentence."),
    ("math", "Compute 17 + 25. Give only the number."),
    ("colors", "List three primary colors."),
    ("code", "Write a one-line Python statement that prints hello."),
    ("translate", "Translate 'good morning' into French."),
]

# Flip plan: (name prefix, --bit-class, flip counts).
# 'any'      -> raw bits anywhere in the file; with --spread size they mostly land
#               in the Q8_0 bulk matrices (random).
# 'exponent' -> only the exponent field of F32/F16 tensors: targeted.
# 'sign'     -> only the sign bit of F32/F16 tensors: targeted, negates a weight.
SEEDS = [1, 2, 3, 4, 5]
FLIP_PLAN = [
    ("random_any", "any", [8, 64, 512, 4096, 32768]),
    ("targeted_exponent", "exponent", [1, 3, 8]),
    ("targeted_sign", "sign", [8]),
]

# Conditions: (name, extra args to bitflip_example.py). None = clean baseline.
CONDITIONS = [("baseline", None)] + [
    (f"{prefix}_{n}_s{seed}",
     ["--bit-class", bit_class, "--num-flips", str(n), "--seed", str(seed), "--spread", "size"])
    for prefix, bit_class, counts in FLIP_PLAN
    for n in counts
    for seed in SEEDS
]

NUM_PREDICT = 220
GEN_SEED = 42


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_corrupt(clean: Path, out: Path, extra: list[str]) -> dict:
    """Run bitflip_example.py; return the flip manifest it writes."""
    manifest = out.with_suffix(out.suffix + ".flips.json")
    cmd = [sys.executable, str(BITFLIP), str(clean), str(out), "--manifest", str(manifest), *extra]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(manifest.read_text())


def ollama_create(name: str, gguf: Path) -> None:
    mf = gguf.with_suffix(".Modelfile")
    mf.write_text(
        f"FROM {gguf}\n"
        "PARAMETER temperature 0\n"
        f"PARAMETER seed {GEN_SEED}\n"
        f"PARAMETER num_predict {NUM_PREDICT}\n"
    )
    subprocess.run(["ollama", "create", name, "-f", str(mf)], check=True, capture_output=True, text=True)
    mf.unlink(missing_ok=True)


def ollama_rm(name: str) -> None:
    subprocess.run(["ollama", "rm", name], capture_output=True, text=True)


def generate(name: str, prompt: str) -> str:
    """Ask Ollama one prompt. A corrupted model can make the runtime itself
    fail (HTTP 500) or hang; that is a meaningful result, so we record it as a
    sentinel string instead of crashing the whole experiment."""
    body = json.dumps({
        "model": name,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "seed": GEN_SEED, "num_predict": NUM_PREDICT},
    }).encode()
    req = urllib.request.Request(OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["response"]
    except urllib.error.HTTPError as e:
        return f"<<RUNTIME_ERROR: HTTP {e.code} - the model runtime rejected/crashed on this input>>"
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return f"<<RUNTIME_ERROR: {type(e).__name__}: {e}>>"


def distinct_word_ratio(text: str) -> float:
    """Crude degeneration hint: low ratio = repetitive/looping output."""
    words = re.findall(r"\w+", text.lower())
    return round(len(set(words)) / len(words), 3) if words else 0.0


def run_condition(name: str, extra, clean: Path, workdir: Path) -> dict:
    log(f"condition {name}: preparing model")
    if extra is None:
        gguf, flips = clean, []
    else:
        gguf = workdir / f"{name}.gguf"
        manifest = make_corrupt(clean, gguf, extra)
        flips = manifest["flips"]
        log(f"  flipped {len(flips)} bit(s) across {len({f['tensor_name'] for f in flips})} tensor(s)")

    model = f"bf-{name.replace('_', '-')}"
    try:
        ollama_create(model, gguf)
        create_error = None
    except subprocess.CalledProcessError as e:
        create_error = (e.stderr or str(e)).strip()
        log(f"  ollama create FAILED: {create_error[:80]}")
    answers = []
    if create_error is not None:
        for pid, prompt in PROMPTS:
            answers.append({"id": pid, "prompt": prompt,
                            "response": f"<<CREATE_ERROR: {create_error}>>", "distinct_word_ratio": 0.0})
        if extra is not None:
            gguf.unlink(missing_ok=True)
        return {"condition": name, "args": extra or [], "num_flips": len(flips),
                "tensors_hit": sorted({f["tensor_name"] for f in flips}), "answers": answers}
    for pid, prompt in PROMPTS:
        resp = generate(model, prompt)
        answers.append({"id": pid, "prompt": prompt, "response": resp,
                        "distinct_word_ratio": distinct_word_ratio(resp)})
        log(f"  [{pid}] {resp.strip()[:60].replace(chr(10), ' ')!r}...")
    ollama_rm(model)
    if extra is not None:
        gguf.unlink(missing_ok=True)

    tensors = sorted({f["tensor_name"] for f in flips})
    return {"condition": name, "args": extra or [], "num_flips": len(flips),
            "tensors_hit": tensors, "answers": answers}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clean", type=Path, required=True, help="clean reference GGUF (never modified)")
    p.add_argument("--out", type=Path, required=True, help="results JSON path")
    args = p.parse_args()

    workdir = args.out.parent
    workdir.mkdir(parents=True, exist_ok=True)
    results = []
    t0 = time.time()
    for name, extra in CONDITIONS:
        results.append(run_condition(name, extra, args.clean, workdir))
        args.out.write_text(json.dumps({
            "clean": str(args.clean),
            "prompts": [{"id": i, "text": t} for i, t in PROMPTS],
            "gen": {"temperature": 0, "seed": GEN_SEED, "num_predict": NUM_PREDICT},
            "results": results,
        }, indent=2))
    log(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
