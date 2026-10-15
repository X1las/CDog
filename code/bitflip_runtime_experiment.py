#!/usr/bin/env python3
"""Compare model behaviour WITHOUT an attack vs BEFORE / DURING / AFTER a live
runtime (RAM) bit-flip attack, for the Watchdog report.

Unlike bitflip_disk_experiment.py (which corrupts a GGUF file COPY and imports
it as a throwaway model), this harness attacks the WEIGHTS OF AN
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
has this by default); otherwise run this whole script with sudo instead.

Known limitation: if a flip is severe enough to crash the runner process,
Ollama may silently respawn a fresh (clean) one on the next request. The
script detects this (comparing the runner PID before/after) and flags
`attack.runner_restarted` in the results instead of silently mislabeling a
clean reload as "after".

Run it INSIDE the sandbox VM (see README.md). Everything goes to --outdir:
  results.json     full record (environment, settings, every answer, attack info)
  answers.csv      one row per round x phase x prompt
  rounds.csv       one row per round, phase summaries side by side
  perf_samples.csv CPU/RAM trace, one row every 0.5 s, labelled by phase
  manifests/       one flip manifest per round

Example:
    python3 bitflip_runtime_experiment.py \\
        --model qwen3.5:0.8b --gguf ~/models/qwen3.5-0.8b.gguf \\
        --outdir ~/CDog/exp/runtime-run-1 --rounds 10
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from bitflip_disk_experiment import GEN_SEED, NUM_PREDICT, PROMPTS, distinct_word_ratio, environment, generate, log, sha256
from perf_monitor import PerfMonitor, ollama_processes

HERE = Path(__file__).resolve().parent
RUNTIME_ATK = HERE / "bitflip_runtime_attack.py"
PHASES = ("control", "before", "during", "after")


def wait_for_runner_pid(timeout: float = 60.0, poll: float = 0.5) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for pid, role in ollama_processes().items():
            if role == "runner":
                return pid
        time.sleep(poll)
    raise TimeoutError("no Ollama runner process appeared in time")


def wait_for_unload(timeout: float = 30.0, poll: float = 0.5) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not any(role == "runner" for role in ollama_processes().values()):
            return
        time.sleep(poll)
    log("WARNING: runner process still present after stop timeout")


def ollama_stop(model: str) -> None:
    subprocess.run(["ollama", "stop", model], capture_output=True, text=True)
    wait_for_unload()


def run_phase(model: str, label: str, mon: PerfMonitor, need_pid: bool) -> tuple[list[dict], int | None]:
    """Ask every prompt, labelling perf samples with `label`. If `need_pid`,
    the runner PID is captured right after the first prompt (which is what
    actually triggers Ollama to load the model)."""
    mon.label = label
    answers = []
    pid = None
    for i, (prompt_id, prompt, check) in enumerate(PROMPTS):
        ans = generate(model, prompt)
        ans.update(id=prompt_id, prompt=prompt, correct=ans["error"] is None and check(ans["response"]),
                   distinct_word_ratio=distinct_word_ratio(ans["response"]))
        answers.append(ans)
        shown = ans["error"] or ans["response"].strip()[:60].replace("\n", " ")
        log(f"  [{label}:{prompt_id}] {'OK ' if ans['correct'] else 'BAD'} {shown!r}")
        if need_pid and pid is None:
            pid = wait_for_runner_pid()
    return answers, pid


def run_attack(gguf: Path, pid: int, bit_class: str, num_flips: int, seed: int, manifest_path: Path) -> dict:
    cmd = ["sudo", sys.executable, str(RUNTIME_ATK), str(gguf), "--pid", str(pid),
           "--bit-class", bit_class, "--num-flips", str(num_flips), "--seed", str(seed),
           "--manifest", str(manifest_path), "--yes"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    result = {"returncode": proc.returncode, "stdout_tail": proc.stdout[-500:], "stderr_tail": proc.stderr[-500:]}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        result["num_flips"] = len(manifest["flips"])
        result["tensors_hit"] = sorted({f["tensor_name"] for f in manifest["flips"]})
    else:
        result["num_flips"] = 0
        result["tensors_hit"] = []
    return result


def run_round(r: int, model: str, gguf: Path, bit_class: str, num_flips: int, outdir: Path, mon: PerfMonitor) -> dict:
    log(f"round {r:02d}: control phase (no attack)")
    ollama_stop(model)
    control_answers, control_pid = run_phase(model, f"r{r:02d}/control", mon, need_pid=True)

    log(f"round {r:02d}: before phase")
    ollama_stop(model)
    before_answers, pid = run_phase(model, f"r{r:02d}/before", mon, need_pid=True)

    manifest_path = outdir / "manifests" / f"r{r:02d}.flips.json"
    attack_box: dict = {}

    def _attack():
        attack_box.update(run_attack(gguf, pid, bit_class, num_flips, r, manifest_path))

    log(f"round {r:02d}: launching attack + during phase")
    mon.label = f"r{r:02d}/during"
    thread = threading.Thread(target=_attack)
    thread.start()
    during_answers, _ = run_phase(model, f"r{r:02d}/during", mon, need_pid=False)
    thread.join()
    log(f"round {r:02d}: attack rc={attack_box.get('returncode')} flips={attack_box.get('num_flips')}")

    current_pid = next((p for p, role in ollama_processes().items() if role == "runner"), None)
    attack_box["runner_restarted"] = current_pid != pid
    if attack_box["runner_restarted"]:
        log(f"  WARNING: runner PID changed ({pid} -> {current_pid}); it likely crashed/respawned, "
            f"so the 'after' phase below may reflect a fresh clean reload instead of the corruption")

    log(f"round {r:02d}: after phase")
    after_answers, _ = run_phase(model, f"r{r:02d}/after", mon, need_pid=False)

    ollama_stop(model)
    mon.label = "idle"

    return {
        "round": r, "runner_pid": pid, "control_runner_pid": control_pid, "attack": attack_box,
        "phases": {"control": control_answers, "before": before_answers, "during": during_answers, "after": after_answers},
    }


ANSWER_FIELDS = ["round", "phase", "id", "correct", "error", "done_reason", "distinct_word_ratio",
                 "eval_tokens", "tokens_per_s", "total_s", "load_s", "prompt_eval_s", "eval_s", "wall_s", "response"]
ROUND_FIELDS = ["round", "attack_returncode", "attack_num_flips", "attack_n_tensors_hit", "attack_runner_restarted"]
for _phase in PHASES:
    ROUND_FIELDS += [f"{_phase}_n_correct", f"{_phase}_n_errors", f"{_phase}_mean_tokens_per_s",
                     f"{_phase}_mean_distinct_word_ratio"]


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


def write_outputs(outdir: Path, env: dict, started: str, settings: dict, results: list[dict]) -> None:
    (outdir / "results.json").write_text(json.dumps({
        "started": started,
        "environment": env,
        "settings": settings,
        "prompts": [{"id": i, "text": t} for i, t, _ in PROMPTS],
        "results": results,
    }, indent=2))
    with (outdir / "answers.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ANSWER_FIELDS, extrasaction="ignore")
        w.writeheader()
        for rec in results:
            for phase, answers in rec["phases"].items():
                for a in answers:
                    w.writerow({"round": rec["round"], "phase": phase, **a})
    with (outdir / "rounds.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ROUND_FIELDS)
        w.writeheader()
        w.writerows(round_row(rec) for rec in results)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Ollama model name to prompt, e.g. qwen3.5:0.8b")
    p.add_argument("--gguf", type=Path, required=True,
                   help="GGUF file backing --model, used as the attack's clean reference for locating tensors")
    p.add_argument("--outdir", type=Path, required=True, help="directory for every output file")
    p.add_argument("--rounds", type=int, default=10, help="number of rounds (= flip seeds 1..N)")
    p.add_argument("--bit-class", choices=["any", "sign", "exponent", "mantissa"], default="any")
    p.add_argument("--num-flips", type=int, default=64, help="bits flipped live per round")
    p.add_argument("--interval", type=float, default=0.5, help="perf sampling period in seconds")
    args = p.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "manifests").mkdir(exist_ok=True)

    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    log(f"{args.rounds} round(s), model={args.model}, bit_class={args.bit_class}, "
        f"num_flips={args.num_flips} -> {args.outdir}")
    env = environment(args.gguf)
    env["scripts_sha256"][RUNTIME_ATK.name] = sha256(RUNTIME_ATK)
    env["scripts_sha256"][Path(__file__).name] = sha256(Path(__file__).resolve())
    log(f"environment: {env['hostname']}, {env['cpu_count']} vCPU, {env['mem_total_mb']} MB, {env['ollama_version']}")

    settings = {"model": args.model, "gguf": str(args.gguf), "bit_class": args.bit_class,
                "num_flips": args.num_flips, "rounds": args.rounds,
                "gen": {"temperature": 0, "seed": GEN_SEED, "num_predict": NUM_PREDICT, "think": False}}

    mon = PerfMonitor(args.outdir / "perf_samples.csv", interval=args.interval)
    mon.start()
    results = []
    t0 = time.time()
    try:
        for r in range(1, args.rounds + 1):
            results.append(run_round(r, args.model, args.gguf, args.bit_class, args.num_flips, args.outdir, mon))
            write_outputs(args.outdir, env, started, settings, results)
    finally:
        ollama_stop(args.model)
        mon.stop()
    log(f"done in {time.time() - t0:.0f}s -> {args.outdir}")


if __name__ == "__main__":
    main()
