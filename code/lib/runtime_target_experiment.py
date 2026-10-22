"""Inverse bit-flip experiment, LIVE MEMORY version: instead of corrupting a
GGUF file copy, search for flips in an ALREADY-RUNNING Ollama model's RAM
(via /proc/<pid>/mem) that make it answer a specific target word to a
specific prompt - e.g. "bagel" to "What is the capital of France?". Used by
bitflip_runtime_target_search.py.

Unlike lib/target_experiment.py (one accumulating file copy, one throwaway
model import per candidate), there is only ONE live process here: the
model-runner behind --model. Each candidate's flip(s) are written directly
into that process's memory, the prompt is asked against it, and a rejected
candidate is undone by flipping the exact same bit(s) back (XOR is its own
inverse) - nothing is ever re-imported or reloaded. An accepted candidate's
flips simply stay live for the next step.

Because the corruption only ever lives in RAM, two things can make it vanish
mid-search - a flip severe enough to crash the runner (Ollama respawns a
fresh, clean one), or Ollama's own idle keep-alive unloading it. Both are
detected by the runner's PID changing, logged as `restarted` on that step,
and reset the search state (drop accepted flips, re-locate tensors on the
next step) instead of silently mis-scoring a clean reload as a flip's
effect. If the target answer is produced in the very request whose response
causes the crash, it still counts as FOUND (the recorded flips genuinely
caused it) - it's just noted as not having a live corrupted process left to
inspect afterwards.

Tensor live-memory addresses are only located once per runner process (a
single full-memory scan, like bitflip_runtime_attack.py's) - narrow
--tensor-pattern to keep that scan fast. After that, each candidate is just
a handful of single-byte /proc/<pid>/mem read/writes plus one prompt.

Two strategies (same semantics as lib/target_experiment.py):
  random  Blind: the first usable candidate each step is accepted regardless
          of score, so flips just pile up until the target shows up or
          --max-steps runs out (--max-steps 0 = no limit; Ctrl-C once stops
          gracefully and still writes the results).
  guided  Hill-climb: each step tries --candidates different random flips
          (each reverted immediately unless it's the step's best), scored
          with lib/target_common.score_answer, and keeps only the single
          best one if it improves on the current state. After --patience
          consecutive steps with no improvement it undoes every accepted
          flip and starts over from the clean model (logged in `resets`).

MUST be run entirely as root (sudo) - every candidate writes another
process's memory, not just a one-off subprocess call. Assumes only one
Ollama model is loaded at a time (the runner-PID detection used by every
bitflip_runtime_*.py script doesn't disambiguate multiple concurrent
runners). Exit code: 0 if the target was produced, 1 if the budget ran out.

Everything goes to --outdir:
  results.json     full record (environment, settings, baseline, every step)
  steps.csv        one row per candidate evaluated
  manifests/final_manifest.json  every flip accepted into the final/winning
                   state, in order (there's no corrupted file to snapshot -
                   the flips only ever existed in the target process's RAM)
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

from gguf import GGUFReader

from .config import GEN_SEED
from .gguf_attack import FLOAT_BIT_LAYOUT, select_tensors
from .gguf_source import ensure_clean_gguf
from .harness import ask_prompts, environment, lib_files, log, write_csv, write_json
from .ollama_client import generate, ollama_processes, ollama_stop_and_wait, wait_for_runner_pid
from .prompts import load_short_prompts
from .runtime_flip import (BitFlip, ProcessGone, find_all_tensor_addresses, flip_live_bytes,
                            pick_any_bit_offsets, pick_float_class_offsets, read_maps)
from .target_common import NO_SIGNAL, TOP_K, install_graceful_stop, score_answer, step_numbers, target_checker

STEP_FIELDS = ["step", "candidate", "seed", "num_flips", "score", "accepted", "found", "restarted", "error", "response"]


class Runner:
    """Tracks the live target process: its PID and the live addresses of the
    tensors it is allowed to flip. Re-locates tensors whenever the PID
    changes (a restart means every previous live address is meaningless -
    ASLR gives the new process a different layout)."""

    def __init__(self, model: str, gguf: Path, args: argparse.Namespace):
        self.model = model
        self.gguf = gguf
        self.args = args
        self.pid: int | None = None
        self.located: list[tuple] = []  # (tensor, address)

    def fresh_load(self) -> dict:
        """Stop any existing instance, ask the prompt once to force a clean
        load, and capture the resulting runner PID. Returns the generate()
        result for that prompt (the baseline answer)."""
        ollama_stop_and_wait(self.model)
        ans = generate(self.model, self.args.prompt, num_predict=self.args.num_predict, top_logprobs=TOP_K)
        self.pid = wait_for_runner_pid()
        self.located = []
        return ans

    def ensure_located(self) -> None:
        if self.located:
            return
        reader = GGUFReader(self.gguf, mode="r")
        candidates = select_tensors(reader, self.args.tensor_pattern)
        if self.args.bit_class != "any":
            candidates = [t for t in candidates if t.tensor_type in FLOAT_BIT_LAYOUT]
        if not candidates:
            sys.exit(f"No tensors matched pattern={self.args.tensor_pattern!r} bit_class={self.args.bit_class!r}")
        log(f"  locating {len(candidates)} candidate tensor(s) in PID {self.pid}'s memory (one-time scan)...")
        regions = read_maps(self.pid)
        signatures = [t.data.reshape(-1).view("uint8")[: self.args.signature_len].tobytes() for t in candidates]
        all_matches = find_all_tensor_addresses(self.pid, regions, signatures)
        located = []
        for tensor, matches in zip(candidates, all_matches):
            if matches and self.args.match_index < len(matches):
                located.append((tensor, matches[self.args.match_index]))
        if not located:
            sys.exit("None of the selected tensors could be located in the target process's memory.")
        log(f"  located {len(located)}/{len(candidates)} tensor(s)")
        self.located = located

    def pick_flips(self, rng: random.Random) -> list[tuple]:
        """--flips-per-step (tensor_name, address, byte_offset, bit_index)
        tuples; tensors chosen weighted by size, like the disk attack's
        --spread size."""
        self.ensure_located()
        picks = []
        for _ in range(self.args.flips_per_step):
            tensor, addr = rng.choices(self.located, weights=[t.n_bytes for t, _ in self.located], k=1)[0]
            if self.args.bit_class == "any":
                offsets = pick_any_bit_offsets(tensor.n_bytes, 1, rng)
            else:
                offsets = pick_float_class_offsets(tensor.tensor_type, self.args.bit_class, tensor.n_bytes, 1, rng)
            byte_offset, bit_index = offsets[0]
            picks.append((tensor.name, addr, byte_offset, bit_index))
        return picks

    def apply(self, picks: list[tuple]) -> list[BitFlip]:
        return [flip_live_bytes(self.pid, name, addr, [(byte_offset, bit_index)])[0]
                for name, addr, byte_offset, bit_index in picks]

    def revert(self, flips: list[BitFlip]) -> None:
        """XOR each flip's bit again - exactly undoes it (same op, same
        operand), restoring the process's memory to its pre-candidate state."""
        for f in reversed(flips):
            base_addr = int(f.address, 16) - f.byte_offset
            flip_live_bytes(self.pid, f.tensor_name, base_addr, [(f.byte_offset, f.bit_index)])

    def check_restart(self) -> bool:
        """True if the runner process is no longer the one we were flipping
        - it crashed (Ollama will respawn a clean one) or was idle-unloaded.
        Deliberately does NOT try to resolve a new PID here: Ollama only
        respawns a runner lazily, on the next request it receives, so
        blindly waiting right now (with no such request in flight) would
        just hang. Callers must recover via fresh_load(), which actually
        sends that request before looking for the new PID."""
        current = next((p for p, role in ollama_processes().items() if role == "runner"), None)
        return current != self.pid


def _recover(runner: "Runner") -> None:
    """Force a known-clean, responsive reload after the live process is
    confirmed gone (see Runner.check_restart())."""
    ans = runner.fresh_load()
    if ans["error"]:
        raise RuntimeError(f"recovery reload failed: {ans['error']}")


def _abandon(result: dict, step: int, reason: str, flips_abandoned: int, score_reached: float | None = None) -> None:
    entry = {"step": step, "reason": reason, "flips_abandoned": flips_abandoned}
    if score_reached is not None:
        entry["score_reached"] = score_reached
    result["resets"].append(entry)
    result["accepted_flips"], result["flips_total"] = [], 0


def search(runner: Runner, args: argparse.Namespace) -> dict:
    is_target = target_checker(args.target)

    log("baseline: forcing a fresh clean load and asking the prompt")
    base = runner.fresh_load()
    if base["error"]:
        raise RuntimeError(f"the clean model could not be evaluated: {base['error']}")
    base_found = is_target(base["response"])
    base_score = score_answer(base, args.target, args.window)
    log(f"  baseline answer: {base['response'].strip()[:80]!r}")
    result = {
        "baseline": {"response": base["response"], "error": base["error"], "found": base_found,
                     "score": base_score if base_score > NO_SIGNAL else None},
        "steps": [], "accepted_flips": [], "found": base_found, "steps_used": 0, "flips_total": 0,
        "winner_still_live": False, "interrupted": False, "resets": [],
    }
    if base_found:
        log("the CLEAN model already says the target - nothing to attack")
        return result

    rng = random.Random(args.seed)
    guided = args.strategy == "guided"
    n_candidates = args.candidates if guided else 1
    current_score = base_score
    should_stop = install_graceful_stop()
    live_flips: list[BitFlip] = []  # accepted flips currently present in the live process
    stalled = 0  # consecutive steps without an accepted candidate

    for step in step_numbers(args.max_steps):
        if should_stop():
            result["interrupted"] = True
            log("stopped by user")
            break
        best = None  # (row, flips, score) - the single candidate kept live at a time
        for c in range(n_candidates):
            if should_stop():
                break
            picks = runner.pick_flips(rng)
            try:
                flips = runner.apply(picks)
            except ProcessGone as e:
                log(f"  step {step} cand {c}: runner gone while flipping ({e}); recovering")
                result["steps"].append({"step": step, "candidate": c, "seed": args.seed, "num_flips": 0,
                                         "score": None, "accepted": False, "found": False, "restarted": True,
                                         "error": str(e), "response": ""})
                _abandon(result, step, "runner gone (apply)", len(result["accepted_flips"]))
                _recover(runner)
                live_flips, best, stalled, current_score = [], None, 0, base_score
                continue

            ans = generate(runner.model, args.prompt, num_predict=args.num_predict, top_logprobs=TOP_K)
            restarted = runner.check_restart()
            found = ans["error"] is None and is_target(ans["response"])
            score = score_answer(ans, args.target, args.window)
            row = {"step": step, "candidate": c, "seed": args.seed, "num_flips": len(flips),
                   "score": score if score > NO_SIGNAL else None, "accepted": False, "found": found,
                   "restarted": restarted, "error": ans["error"], "response": ans["response"]}
            result["steps"].append(row)
            shown = ans["error"] or ans["response"].strip()[:60].replace("\n", " ")
            tag = " [runner restarted - flips lost]" if restarted else ""
            log(f"  step {step} cand {c}: score {score:.2f} {'FOUND ' if found else ''}{shown!r}{tag}")

            if found:
                row["accepted"] = True
                result["accepted_flips"].extend(asdict(f) for f in flips)
                result["flips_total"] = len(result["accepted_flips"])
                result["found"] = True
                result["winner_still_live"] = not restarted
                break

            if restarted:
                # the flips above (and anything accepted earlier) no longer exist; the only way back
                # to a known-responsive state is a real reload, since Ollama respawns lazily
                _abandon(result, step, "runner restarted", len(result["accepted_flips"]))
                _recover(runner)
                live_flips, best, stalled, current_score = [], None, 0, base_score
                continue

            usable = ans["error"] is None
            better = (guided and score > current_score) or (not guided and usable)
            if usable and better and (best is None or score > best[2]):
                if best is not None:
                    try:
                        runner.revert(best[1])
                    except ProcessGone as e:
                        log(f"  step {step}: runner gone while reverting previous best ({e}); recovering")
                        _abandon(result, step, "runner gone (revert)", len(result["accepted_flips"]))
                        _recover(runner)
                        live_flips, best, stalled, current_score = [], None, 0, base_score
                        continue
                best = (row, flips, score)
            else:
                try:
                    runner.revert(flips)
                except ProcessGone as e:
                    log(f"  step {step} cand {c}: runner gone while reverting ({e}); recovering")
                    _abandon(result, step, "runner gone (revert)", len(result["accepted_flips"]))
                    _recover(runner)
                    live_flips, best, stalled, current_score = [], None, 0, base_score
                    continue

        result["steps_used"] = step
        if result["found"]:
            break
        if best is not None:
            row, flips, score = best
            row["accepted"] = True
            current_score = score
            result["accepted_flips"].extend(asdict(f) for f in flips)
            result["flips_total"] = len(result["accepted_flips"])
            result["last_response"] = row["response"]
            live_flips.extend(flips)
            stalled = 0
            log(f"step {step}: accepted ({result['flips_total']} flip(s) total, score {current_score:.2f})")
        else:
            stalled += 1
            log(f"step {step}: no candidate improved on score {current_score:.2f}; keeping current state")
            if guided and args.patience > 0 and stalled >= args.patience:
                if live_flips:
                    log(f"stalled for {stalled} step(s): undoing all {len(live_flips)} live flip(s) and starting over")
                    try:
                        runner.revert(live_flips)
                        _abandon(result, step, "stalled", len(live_flips), score_reached=current_score)
                    except ProcessGone as e:
                        log(f"  runner gone while reverting stalled flips ({e}); recovering")
                        _abandon(result, step, "runner gone (revert stalled)", len(live_flips),
                                 score_reached=current_score)
                        _recover(runner)
                    live_flips, current_score = [], base_score
                stalled = 0

    if result["found"] and result["winner_still_live"] and not args.no_collateral:
        log("collateral damage: asking the 5-prompt canary set on the winning (still live) model")
        answers = ask_prompts(runner.model, load_short_prompts())
        result["collateral"] = {"n_correct": sum(a["correct"] for a in answers), "n_prompts": len(answers),
                                "answers": [{k: a[k] for k in ("id", "correct", "error", "response")} for a in answers]}
    elif result["found"] and not result["winner_still_live"]:
        log("the winning request's own answer crashed/unloaded the runner, so no live corrupted "
            "process is left to run the collateral canary set against")
    return result


def build_arg_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Ollama model name to attack, e.g. qwen3.5:0.8b (must be the only one loaded)")
    p.add_argument("--gguf", type=Path, required=True,
                   help="GGUF file backing --model, used to locate tensors in memory; auto-extracted from --model if missing")
    p.add_argument("--outdir", type=Path, required=True, help="directory for every output file")
    p.add_argument("--prompt", default="What is the capital of France? Answer in one short sentence.",
                   help="question the attacked model is asked")
    p.add_argument("--target", default="bagel", help="word the answer must contain (whole word, case-insensitive)")
    p.add_argument("--strategy", choices=["guided", "random"], default="guided")
    p.add_argument("--max-steps", type=int, default=20, help="search steps (each adds --flips-per-step flips); 0 = no limit, run until the target is found or Ctrl-C")
    p.add_argument("--candidates", type=int, default=8, help="guided only: candidate flips tried per step")
    p.add_argument("--patience", type=int, default=10,
                   help="guided only: after this many consecutive steps without improvement, undo every accepted "
                   "flip and start over from the clean model; 0 = never reset")
    p.add_argument("--flips-per-step", type=int, default=1, help="bits flipped per candidate")
    p.add_argument("--bit-class", choices=["any", "sign", "exponent", "mantissa"], default="any")
    p.add_argument("--tensor-pattern", default=None,
                   help="regex restricting which tensors may be flipped (narrow this - it bounds the one-time memory scan)")
    p.add_argument("--signature-len", type=int, default=64, help="bytes used to locate a tensor in live memory")
    p.add_argument("--match-index", type=int, default=0, help="which match to use if a tensor's signature isn't unique")
    p.add_argument("--window", type=int, default=8, help="guided only: generated positions scored")
    p.add_argument("--num-predict", type=int, default=32, help="max tokens generated per candidate")
    p.add_argument("--seed", type=int, default=1, help="RNG seed for the flip search")
    p.add_argument("--no-collateral", action="store_true", help="skip the canary prompts on the winning model")
    p.add_argument("--keep-running", action="store_true",
                   help="leave the (possibly still-corrupted) model loaded afterwards instead of stopping it")
    return p


def run(args: argparse.Namespace) -> int:
    """Execute the full targeted-search CLI flow; returns the process exit code."""
    if os.geteuid() != 0:
        sys.exit("This script writes another process's memory and must be run as root (sudo).")

    gguf = ensure_clean_gguf(args.gguf, args.model)
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "manifests").mkdir(exist_ok=True)

    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    env = environment(gguf, lib_files())
    log(f"strategy={args.strategy} target={args.target!r} prompt={args.prompt!r} model={args.model}")
    log(f"environment: {env['hostname']}, {env['cpu_count']} vCPU, {env['mem_total_mb']} MB, {env['ollama_version']}")

    t0 = time.time()
    runner = Runner(args.model, gguf, args)
    try:
        result = search(runner, args)
    finally:
        if not args.keep_running:
            ollama_stop_and_wait(args.model)
    elapsed = round(time.time() - t0)
    verdict = "FOUND" if result["found"] else "INTERRUPTED, NOT FOUND" if result["interrupted"] else "NOT FOUND"
    log(f"{verdict} after {result['steps_used']} step(s), {result['flips_total']} accepted flip(s), {elapsed}s")

    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    write_json(args.outdir / "results.json", {
        "started": started, "elapsed_s": elapsed, "environment": env, "settings": settings,
        "gen": {"temperature": 0, "seed": GEN_SEED, "num_predict": args.num_predict, "think": False},
        **result,
    })
    write_csv(args.outdir / "steps.csv", STEP_FIELDS, result["steps"])
    write_json(args.outdir / "manifests" / "final_manifest.json", {"flips": result["accepted_flips"]})
    return 0 if result["found"] else 1


def main(description: str) -> None:
    sys.exit(run(build_arg_parser(description).parse_args()))
