#!/usr/bin/env python3
"""Probe a single (or a few) bit-flip(s) against a LONG, diverse prompt bank,
to catch corruption the 5-question canary set in bitflip_disk_experiment.py
would miss - e.g. a flip that only breaks math or code, but not language.

For each --seeds value it:
  1. writes ONE corrupted COPY of the clean GGUF with bitflip_disk_attack.py
     (same --bit-class/--num-flips for every seed; the clean file and Ollama's
     own blob are never modified),
  2. imports that copy as a throwaway Ollama model,
  3. asks every prompt in prompt_bank.PROMPTS, deterministically (temperature
     0, fixed seed, thinking off),
  4. unloads/deletes the throwaway model and the copy (the flip manifest is
     kept).
A clean baseline run (no flip) is always included first for comparison.

Run it INSIDE the sandbox VM (see README.md). Everything goes to --outdir:
  results.json     full record (environment, every answer, attack info)
  answers.csv      one row per condition x prompt
  conditions.csv   one row per condition
  manifests/       one flip manifest per corrupted condition

Example:
    python3 bitflip_deep_probe.py --clean ~/models/qwen3.5-0.8b.gguf \\
        --outdir ~/CDog/exp/deep-probe-1 --num-flips 1 --seeds 1,2,3
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

from bitflip_disk_experiment import (
    GEN_SEED, NUM_PREDICT, distinct_word_ratio, environment, generate, log, make_corrupt, ollama_create,
    ollama_stop_and_rm, sha256,
)
from prompt_bank import PROMPTS


def build_conditions(seeds: list[int], bit_class: str, num_flips: int) -> list[tuple[str, list[str] | None]]:
    conditions: list[tuple[str, list[str] | None]] = [("baseline", None)]
    for s in seeds:
        conditions.append((f"flip_{bit_class}_{num_flips}_s{s:02d}",
                            ["--bit-class", bit_class, "--num-flips", str(num_flips),
                             "--seed", str(s), "--spread", "size"]))
    return conditions


def run_condition(name: str, extra: list[str] | None, clean: Path, outdir: Path) -> dict:
    log(f"condition {name}: preparing model")
    record = {"condition": name, "args": extra or [], "num_flips": 0, "tensors_hit": [],
              "create_error": None, "answers": []}

    if extra is None:
        gguf = clean
    else:
        gguf = outdir / f"{name}.gguf"
        manifest = make_corrupt(clean, gguf, outdir / "manifests" / f"{name}.flips.json", extra)
        record["num_flips"] = len(manifest["flips"])
        record["tensors_hit"] = sorted({f["tensor_name"] for f in manifest["flips"]})
        log(f"  flipped {record['num_flips']} bit(s) across {len(record['tensors_hit'])} tensor(s)")

    model = f"bfdp-{name.replace('_', '-')}"
    try:
        ollama_create(model, gguf)
    except subprocess.CalledProcessError as e:
        record["create_error"] = (e.stderr or str(e)).strip()
        log(f"  ollama create FAILED: {record['create_error'][:80]}")

    if record["create_error"] is None:
        for prompt_id, prompt, check in PROMPTS:
            ans = generate(model, prompt)
            ans.update(id=prompt_id, prompt=prompt,
                       correct=ans["error"] is None and check(ans["response"]),
                       distinct_word_ratio=distinct_word_ratio(ans["response"]))
            record["answers"].append(ans)
            shown = ans["error"] or ans["response"].strip()[:60].replace("\n", " ")
            log(f"  [{prompt_id}] {'OK ' if ans['correct'] else 'BAD'} {shown!r}")

    ollama_stop_and_rm(model)
    if extra is not None:
        gguf.unlink(missing_ok=True)
    return record


ANSWER_FIELDS = ["condition", "num_flips", "id", "correct", "error", "done_reason",
                 "distinct_word_ratio", "eval_tokens", "tokens_per_s", "wall_s", "response"]
CONDITION_FIELDS = ["condition", "num_flips", "n_tensors_hit", "create_error", "n_correct", "n_errors",
                    "mean_tokens_per_s", "pct_correct"]


def condition_row(rec: dict) -> dict:
    ok = [a for a in rec["answers"] if a["error"] is None]
    n_correct = sum(a["correct"] for a in rec["answers"])
    return {
        "condition": rec["condition"], "num_flips": rec["num_flips"],
        "n_tensors_hit": len(rec["tensors_hit"]), "create_error": bool(rec["create_error"]),
        "n_correct": n_correct, "n_errors": sum(a["error"] is not None for a in rec["answers"]),
        "mean_tokens_per_s": round(sum(a["tokens_per_s"] for a in ok) / len(ok), 2) if ok else "",
        "pct_correct": round(100 * n_correct / len(rec["answers"]), 1) if rec["answers"] else "",
    }


def write_outputs(outdir: Path, env: dict, started: str, results: list[dict]) -> None:
    (outdir / "results.json").write_text(json.dumps({
        "started": started,
        "environment": env,
        "prompts": [{"id": i, "text": t} for i, t, _ in PROMPTS],
        "gen": {"temperature": 0, "seed": GEN_SEED, "num_predict": NUM_PREDICT, "think": False},
        "results": results,
    }, indent=2))
    with (outdir / "answers.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ANSWER_FIELDS, extrasaction="ignore")
        w.writeheader()
        for rec in results:
            for a in rec["answers"]:
                w.writerow({"condition": rec["condition"], "num_flips": rec["num_flips"], **a})
    with (outdir / "conditions.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CONDITION_FIELDS)
        w.writeheader()
        w.writerows(condition_row(rec) for rec in results)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clean", type=Path, required=True, help="clean reference GGUF (never modified)")
    p.add_argument("--outdir", type=Path, required=True, help="directory for every output file")
    p.add_argument("--bit-class", choices=["any", "sign", "exponent", "mantissa"], default="any")
    p.add_argument("--num-flips", type=int, default=1, help="bits flipped per corrupted condition")
    p.add_argument("--seeds", default="1", help="comma-separated flip seeds, one corrupted condition each")
    args = p.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    conditions = build_conditions(seeds, args.bit_class, args.num_flips)
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "manifests").mkdir(exist_ok=True)

    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    log(f"{len(conditions)} condition(s), {len(PROMPTS)} prompts each -> {args.outdir}")
    env = environment(args.clean)
    env["scripts_sha256"][Path(__file__).name] = sha256(Path(__file__).resolve())
    for name in ("prompt_bank.py", "prompt_loader.py", "prompts_long.json"):
        env["scripts_sha256"][name] = sha256(Path(__file__).resolve().parent / name)
    log(f"environment: {env['hostname']}, {env['cpu_count']} vCPU, {env['mem_total_mb']} MB, {env['ollama_version']}")

    results = []
    t0 = time.time()
    for name, extra in conditions:
        results.append(run_condition(name, extra, args.clean, args.outdir))
        write_outputs(args.outdir, env, started, results)
    log(f"done in {time.time() - t0:.0f}s -> {args.outdir}")


if __name__ == "__main__":
    main()
