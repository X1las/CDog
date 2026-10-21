"""Control/before/during/after runtime (RAM) bit-flip experiment: compares
model behaviour WITHOUT an attack vs BEFORE / DURING / AFTER a live attack on
an already-running Ollama model's memory. Used by bitflip_runtime_short.py
(5-prompt canary set) and bitflip_runtime_long.py (27-prompt bank) -
identical mechanics, different prompt set passed into run().

Unlike lib/disk_experiment.py (which corrupts a GGUF file COPY and imports it
as a throwaway model), this harness attacks the WEIGHTS OF AN
ALREADY-RUNNING Ollama model in place, via bitflip_runtime_attack.py. Because
a runtime flip persists in a process's RAM until that process is replaced,
the model is explicitly unloaded ("ollama stop") and left to reload fresh
before every phase that must start from clean memory.

Each ROUND does:
  1. control - fresh clean load, ask every prompt, NO attack is ever invoked.
     This is the "without an attack" condition.
  2. before  - a second fresh clean load, ask every prompt (pre-attack state).
  3. during  - the attack subprocess is started in a background thread, and
     the SAME prompts are sent while it is still running, so the requests
     genuinely overlap the attack's execution window.
  4. after   - once the attack subprocess has finished (bits are flipped),
     the same prompts are sent again.
  5. the model is unloaded again, so the next round starts from clean memory.

Needs passwordless sudo for the attack subprocess (the Vagrant "vagrant" user
has this by default); otherwise run the whole script with sudo instead.

Known limitation: if a flip is severe enough to crash the runner process,
Ollama may silently respawn a fresh (clean) one on the next request. The
script detects this (comparing the runner PID before/after) and flags
`attack.runner_restarted` in the results instead of silently mislabeling a
clean reload as "after".

Everything goes to --outdir:
  results.json     full record (environment, settings, every answer, attack info)
  answers.csv      one row per round x phase x prompt
  rounds.csv       one row per round, phase summaries side by side
  perf_samples.csv CPU/RAM trace, one row every 0.5 s, labelled by phase
  manifests/       one flip manifest per round
"""
from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

from .attacks import RUNTIME_ATTACK, run_runtime_attack
from .config import GEN_SEED, NUM_PREDICT
from .gguf_source import ensure_clean_gguf
from .harness import ask_prompts, environment, lib_files, log, write_csv, write_json
from .ollama_client import ollama_processes, ollama_stop_and_wait, wait_for_runner_pid
from .perf import PerfMonitor

PHASES = ("control", "before", "during", "after")

ANSWER_FIELDS = ["round", "phase", "id", "correct", "error", "done_reason", "distinct_word_ratio",
                 "eval_tokens", "tokens_per_s", "total_s", "load_s", "prompt_eval_s", "eval_s", "wall_s", "response"]
ROUND_FIELDS = ["round", "attack_returncode", "attack_num_flips", "attack_n_tensors_hit", "attack_runner_restarted"]
for _phase in PHASES:
    ROUND_FIELDS += [f"{_phase}_n_correct", f"{_phase}_n_errors", f"{_phase}_mean_tokens_per_s",
                     f"{_phase}_mean_distinct_word_ratio"]


def capture_pid_into(box: dict) -> None:
    box["pid"] = wait_for_runner_pid()


def run_round(r: int, model: str, gguf: Path, bit_class: str, num_flips: int, outdir: Path,
              mon: PerfMonitor, prompts: list[tuple]) -> dict:
    log(f"round {r:02d}: control phase (no attack)")
    ollama_stop_and_wait(model)
    control_pid_box: dict = {}
    control_answers = ask_prompts(model, prompts, mon=mon, label=f"r{r:02d}/control",
                                   after_first=lambda: capture_pid_into(control_pid_box))

    log(f"round {r:02d}: before phase")
    ollama_stop_and_wait(model)
    pid_box: dict = {}
    before_answers = ask_prompts(model, prompts, mon=mon, label=f"r{r:02d}/before",
                                  after_first=lambda: capture_pid_into(pid_box))
    pid = pid_box["pid"]

    manifest_path = outdir / "manifests" / f"r{r:02d}.flips.json"
    attack_box: dict = {}

    def _attack():
        attack_box.update(run_runtime_attack(gguf, pid, bit_class, num_flips, r, manifest_path))

    log(f"round {r:02d}: launching attack + during phase")
    thread = threading.Thread(target=_attack)
    thread.start()
    during_answers = ask_prompts(model, prompts, mon=mon, label=f"r{r:02d}/during")
    thread.join()
    log(f"round {r:02d}: attack rc={attack_box.get('returncode')} flips={attack_box.get('num_flips')}")

    current_pid = next((p for p, role in ollama_processes().items() if role == "runner"), None)
    attack_box["runner_restarted"] = current_pid != pid
    if attack_box["runner_restarted"]:
        log(f"  WARNING: runner PID changed ({pid} -> {current_pid}); it likely crashed/respawned, "
            f"so the 'after' phase below may reflect a fresh clean reload instead of the corruption")

    log(f"round {r:02d}: after phase")
    after_answers = ask_prompts(model, prompts, mon=mon, label=f"r{r:02d}/after")

    ollama_stop_and_wait(model)
    mon.label = "idle"

    return {
        "round": r, "runner_pid": pid, "control_runner_pid": control_pid_box.get("pid"), "attack": attack_box,
        "phases": {"control": control_answers, "before": before_answers, "during": during_answers, "after": after_answers},
    }


def round_row(rec: dict) -> dict:
    row = {"round": rec["round"], "attack_returncode": rec["attack"].get("returncode"),
           "attack_num_flips": rec["attack"].get("num_flips", 0),
           "attack_n_tensors_hit": len(rec["attack"].get("tensors_hit", [])),
           "attack_runner_restarted": rec["attack"].get("runner_restarted", False)}
    for phase in PHASES:
        answers = rec["phases"][phase]
        ok = [a for a in answers if a["error"] is None]
        row[f"{phase}_n_correct"] = sum(a["correct"] for a in answers)
        row[f"{phase}_n_errors"] = sum(a["error"] is not None for a in answers)
        row[f"{phase}_mean_tokens_per_s"] = round(sum(a["tokens_per_s"] for a in ok) / len(ok), 2) if ok else ""
        row[f"{phase}_mean_distinct_word_ratio"] = (
            round(sum(a["distinct_word_ratio"] for a in answers) / len(answers), 3) if answers else ""
        )
    return row


def write_outputs(outdir: Path, env: dict, started: str, settings: dict, results: list[dict], prompts: list[tuple]) -> None:
    write_json(outdir / "results.json", {
        "started": started,
        "environment": env,
        "settings": settings,
        "prompts": [{"id": i, "text": t} for i, t, _ in prompts],
        "results": results,
    })
    write_csv(outdir / "answers.csv", ANSWER_FIELDS, (
        {"round": rec["round"], "phase": phase, **a}
        for rec in results for phase, answers in rec["phases"].items() for a in answers
    ))
    write_csv(outdir / "rounds.csv", ROUND_FIELDS, (round_row(rec) for rec in results))


def build_arg_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Ollama model name to prompt, e.g. qwen3.5:0.8b")
    p.add_argument("--gguf", type=Path, required=True,
                   help="GGUF file backing --model, used as the attack's clean reference for locating tensors; "
                   "auto-extracted from --model if missing")
    p.add_argument("--outdir", type=Path, required=True, help="directory for every output file")
    p.add_argument("--rounds", type=int, default=10, help="number of rounds (= flip seeds 1..N)")
    p.add_argument("--bit-class", choices=["any", "sign", "exponent", "mantissa"], default="any")
    p.add_argument("--num-flips", type=int, default=64, help="bits flipped live per round")
    p.add_argument("--interval", type=float, default=0.5, help="perf sampling period in seconds")
    return p


def run(args: argparse.Namespace, prompts: list[tuple]) -> None:
    """Execute the full runtime control/before/during/after CLI flow for a
    parsed argparse Namespace built from build_arg_parser()."""
    gguf = ensure_clean_gguf(args.gguf, args.model)

    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "manifests").mkdir(exist_ok=True)

    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    log(f"{args.rounds} round(s), model={args.model}, bit_class={args.bit_class}, "
        f"num_flips={args.num_flips} -> {args.outdir}")
    env = environment(gguf, [RUNTIME_ATTACK, *lib_files()])
    log(f"environment: {env['hostname']}, {env['cpu_count']} vCPU, {env['mem_total_mb']} MB, {env['ollama_version']}")

    settings = {"model": args.model, "gguf": str(gguf), "bit_class": args.bit_class,
                "num_flips": args.num_flips, "rounds": args.rounds,
                "gen": {"temperature": 0, "seed": GEN_SEED, "num_predict": NUM_PREDICT, "think": False}}

    mon = PerfMonitor(args.outdir / "perf_samples.csv", interval=args.interval)
    mon.start()
    results = []
    t0 = time.time()
    try:
        for r in range(1, args.rounds + 1):
            results.append(run_round(r, args.model, gguf, args.bit_class, args.num_flips, args.outdir, mon, prompts))
            write_outputs(args.outdir, env, started, settings, results, prompts)
    finally:
        ollama_stop_and_wait(args.model)
        mon.stop()
    log(f"done in {time.time() - t0:.0f}s -> {args.outdir}")
