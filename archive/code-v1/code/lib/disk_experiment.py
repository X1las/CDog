"""Severity-sweep disk bit-flip experiment: RANDOM vs TARGETED flips across
many flip counts, scored against a given prompt set, while monitoring system
performance. Used by bitflip_disk_short.py (5-prompt canary set) and
bitflip_disk_long.py (27-prompt bank) - identical mechanics, different
prompt set passed into run().

For each condition it:
  1. writes a corrupted COPY of the clean GGUF with bitflip_disk_attack.py
     (the clean file and Ollama's own blob are never modified),
  2. imports that copy as a throwaway Ollama model,
  3. asks every prompt with temperature 0 + fixed seed + thinking off
     (deterministic, so any change in the answer is caused by the flip, not
     by sampling), and scores each answer against its expected content,
  4. records the answers, Ollama's own timings (load, prompt, generation,
     tokens/s) and the CPU/RAM trace of lib/perf.py, then unloads and
     deletes the throwaway model and the copy (the flip manifest is kept).

The run is made of ROUNDS. Round r = one clean baseline, then every corrupted
condition with flip seed r. Baselines are thus spread over the whole run, so a
drift of the host (load, heat) shows up in them instead of being mistaken for
an effect of the flips. Flips use --spread size: drawn uniformly over every
candidate bit, so big tensors get proportionally more of them, like a real
random fault.

Everything goes to --outdir:
  results.json     full record (environment, answers, timings, perf summaries)
  answers.csv      one row per condition x prompt
  conditions.csv   one row per condition
  perf_samples.csv CPU/RAM trace, one row every 0.5 s, labelled by phase
  manifests/       one flip manifest per corrupted condition
"""
from __future__ import annotations

import argparse
import re
import subprocess
import time
from pathlib import Path

from .attacks import DISK_ATTACK, run_disk_attack
from .config import GEN_SEED, NUM_PREDICT
from .gguf_source import ensure_clean_gguf
from .harness import ask_prompts, environment, lib_files, log, write_csv, write_json
from .ollama_client import ollama_create, ollama_stop_and_rm
from .perf import PerfMonitor

# Flip plan: (name prefix, --bit-class, flip counts).
# 'any'      -> raw bits anywhere in the file; with --spread size they mostly land
#               in the Q8_0 bulk matrices (random).
# 'exponent' -> only the exponent field of F32/F16 tensors: targeted.
# 'sign'     -> only the sign bit of F32/F16 tensors: targeted, negates a weight.
FLIP_PLAN = [
    ("random_any", "any", [8, 64, 512, 4096, 32768]),
    ("targeted_exponent", "exponent", [1, 3, 8]),
    ("targeted_sign", "sign", [8]),
]

ANSWER_FIELDS = ["condition", "group", "round", "num_flips", "id", "correct", "error", "done_reason",
                 "distinct_word_ratio", "eval_tokens", "tokens_per_s", "total_s", "load_s",
                 "prompt_eval_s", "eval_s", "wall_s", "response"]
CONDITION_FIELDS = ["condition", "group", "round", "num_flips", "n_tensors_hit", "create_error",
                    "n_correct", "n_errors", "mean_tokens_per_s", "first_load_s", "generate_wall_s",
                    "corrupt_s", "create_s", "runner_cpu_pct_mean", "runner_cpu_pct_max",
                    "runner_rss_mb_max", "vm_cpu_pct_mean", "vm_mem_used_mb_max", "vm_mem_total_mb_min"]


def build_conditions(rounds: int) -> list[tuple[str, int, list[str] | None]]:
    """[(name, round, extra args to bitflip_disk_attack.py)]; None = clean baseline.
    The flip seed of a corrupted condition is its round number."""
    conditions = []
    for r in range(1, rounds + 1):
        conditions.append((f"baseline_r{r:02d}", r, None))
        for prefix, bit_class, counts in FLIP_PLAN:
            for n in counts:
                conditions.append((f"{prefix}_{n}_s{r:02d}", r,
                                   ["--bit-class", bit_class, "--num-flips", str(n),
                                    "--seed", str(r), "--spread", "size"]))
    return conditions


def group_of(name: str) -> str:
    """'random_any_64_s03' -> 'random_any_64', 'baseline_r03' -> 'baseline'."""
    return re.sub(r"_(s|r)\d+$", "", name)


def run_condition(name: str, rnd: int, extra: list[str] | None, clean: Path, outdir: Path,
                   mon: PerfMonitor, prompts: list[tuple]) -> dict:
    log(f"condition {name}: preparing model")
    record = {"condition": name, "group": group_of(name), "round": rnd, "args": extra or [],
              "num_flips": 0, "tensors_hit": [], "create_error": None, "answers": [], "phases": {}}

    mark = len(mon.samples)
    mon.label = f"{name}/corrupt"
    t0 = time.monotonic()
    if extra is None:
        gguf = clean
    else:
        gguf = outdir / f"{name}.gguf"
        manifest = run_disk_attack(clean, gguf, outdir / "manifests" / f"{name}.flips.json", extra)
        record["num_flips"] = len(manifest["flips"])
        record["tensors_hit"] = sorted({f["tensor_name"] for f in manifest["flips"]})
        log(f"  flipped {record['num_flips']} bit(s) across {len(record['tensors_hit'])} tensor(s)")
    record["corrupt_s"] = round(time.monotonic() - t0, 3)
    record["phases"]["corrupt"] = mon.summary(mark)

    model = f"bf-{name.replace('_', '-')}"
    mark = len(mon.samples)
    mon.label = f"{name}/create"
    t0 = time.monotonic()
    try:
        ollama_create(model, gguf)
    except subprocess.CalledProcessError as e:
        record["create_error"] = (e.stderr or str(e)).strip()
        log(f"  ollama create FAILED: {record['create_error'][:80]}")
    record["create_s"] = round(time.monotonic() - t0, 3)
    record["phases"]["create"] = mon.summary(mark)

    if record["create_error"] is None:
        mark = len(mon.samples)
        record["answers"] = ask_prompts(model, prompts, mon=mon, label=f"{name}/generate")
        record["phases"]["generate"] = mon.summary(mark)

    mon.label = f"{name}/cleanup"
    ollama_stop_and_rm(model)
    if extra is not None:
        gguf.unlink(missing_ok=True)
    mon.label = "idle"
    return record


def condition_row(rec: dict) -> dict:
    ok = [a for a in rec["answers"] if a["error"] is None]
    gen = rec["phases"].get("generate", {})
    return {
        "condition": rec["condition"], "group": rec["group"], "round": rec["round"],
        "num_flips": rec["num_flips"], "n_tensors_hit": len(rec["tensors_hit"]),
        "create_error": bool(rec["create_error"]),
        "n_correct": sum(a["correct"] for a in rec["answers"]),
        "n_errors": sum(a["error"] is not None for a in rec["answers"]),
        "mean_tokens_per_s": round(sum(a["tokens_per_s"] for a in ok) / len(ok), 2) if ok else "",
        "first_load_s": rec["answers"][0].get("load_s", "") if rec["answers"] else "",
        "generate_wall_s": round(sum(a["wall_s"] for a in rec["answers"]), 2),
        "corrupt_s": rec["corrupt_s"], "create_s": rec["create_s"],
        "runner_cpu_pct_mean": gen.get("runner_cpu_pct_mean", ""),
        "runner_cpu_pct_max": gen.get("runner_cpu_pct_max", ""),
        "runner_rss_mb_max": gen.get("runner_rss_mb_max", ""),
        "vm_cpu_pct_mean": gen.get("vm_cpu_pct_mean", ""),
        "vm_mem_used_mb_max": gen.get("vm_mem_used_mb_max", ""),
        "vm_mem_total_mb_min": gen.get("vm_mem_total_mb_min", ""),
    }


def write_outputs(outdir: Path, env: dict, started: str, results: list[dict], prompts: list[tuple]) -> None:
    write_json(outdir / "results.json", {
        "started": started,
        "environment": env,
        "prompts": [{"id": i, "text": t} for i, t, _ in prompts],
        "gen": {"temperature": 0, "seed": GEN_SEED, "num_predict": NUM_PREDICT, "think": False},
        "flip_plan": [{"prefix": p, "bit_class": b, "counts": c} for p, b, c in FLIP_PLAN],
        "results": results,
    })
    write_csv(outdir / "answers.csv", ANSWER_FIELDS, (
        {**{k: rec[k] for k in ("condition", "group", "round", "num_flips")}, **a}
        for rec in results for a in rec["answers"]
    ))
    write_csv(outdir / "conditions.csv", CONDITION_FIELDS, (condition_row(rec) for rec in results))


def build_arg_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clean", type=Path, required=True,
                   help="clean reference GGUF (never modified); auto-extracted from --ollama-model if missing")
    p.add_argument("--ollama-model", default="qwen3.5:0.8b", help="used to auto-extract --clean if it doesn't exist")
    p.add_argument("--outdir", type=Path, required=True, help="directory for every output file")
    p.add_argument("--rounds", type=int, default=10, help="number of rounds (= flip seeds 1..N)")
    p.add_argument("--only", default=None,
                   help="comma-separated condition groups to keep, e.g. baseline,targeted_exponent_8")
    p.add_argument("--interval", type=float, default=0.5, help="perf sampling period in seconds")
    return p


def run(args: argparse.Namespace, prompts: list[tuple]) -> None:
    """Execute the full disk severity-sweep CLI flow for a parsed argparse
    Namespace built from build_arg_parser(), against the given prompt set."""
    clean = ensure_clean_gguf(args.clean, args.ollama_model)

    conditions = build_conditions(args.rounds)
    if args.only:
        keep = set(args.only.split(","))
        conditions = [c for c in conditions if group_of(c[0]) in keep]
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "manifests").mkdir(exist_ok=True)

    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    log(f"{len(conditions)} conditions, {args.rounds} round(s) -> {args.outdir}")
    env = environment(clean, [DISK_ATTACK, *lib_files()])
    log(f"environment: {env['hostname']}, {env['cpu_count']} vCPU, {env['mem_total_mb']} MB, {env['ollama_version']}")

    mon = PerfMonitor(args.outdir / "perf_samples.csv", interval=args.interval)
    mon.start()
    results = []
    t0 = time.time()
    try:
        for name, rnd, extra in conditions:
            results.append(run_condition(name, rnd, extra, clean, args.outdir, mon, prompts))
            write_outputs(args.outdir, env, started, results, prompts)
    finally:
        mon.stop()
    log(f"done in {time.time() - t0:.0f}s -> {args.outdir}")
