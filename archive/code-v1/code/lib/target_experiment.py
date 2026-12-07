"""Inverse bit-flip experiment (targeted-answer search): instead of asking
"how much does a flip break the model?", ask "how many flips does it take to
make the model say a specific, attacker-chosen answer?" - e.g. answer "bagel"
to "What is the capital of France?". Used by bitflip_target_search.py.

The search builds ONE accumulating corrupted GGUF copy (the clean file and
Ollama's own blob are never modified). Each step flips --flips-per-step more
bit(s) in the current copy, imports the result as a throwaway Ollama model,
asks the target prompt (temperature 0, fixed seed, thinking off) and checks
whether the answer contains the target. Two strategies:

  random  Blind: every candidate that still loads and answers is accepted, so
          flips just pile up until the target shows up or --max-steps runs
          out (--max-steps 0 = no limit; Ctrl-C once stops gracefully). One
          candidate per step. This is the honest "how likely is it by luck"
          baseline and will almost always report NOT FOUND.
  guided  Hill-climb: each step tries --candidates different random flips on
          the current copy, scores each, and keeps the best one only if it
          scores better than the current copy. After --patience consecutive
          steps with no improvement it discards every accepted flip and
          starts over from the clean model (logged in `resets`).

Guided score = best log-probability the model gives to a token that begins
the target (>= MIN_PREFIX chars of it, compared case-insensitively) within
the first --window generated positions. When no such token is among the
top-k alternatives at a position, that position's k-th best log-probability is
used as an upper bound, so the score still has a gradient before the target
becomes visible. It is a heuristic proxy (it also rewards flattened
distributions), not a guarantee; success is always decided by the actual
answer text.

A candidate that fails to import or to answer (HTTP error, timeout) is always
rejected. Exit code: 0 if the target was produced, 1 if the budget ran out.

Everything goes to --outdir:
  results.json     full record (environment, settings, baseline, every step)
  steps.csv        one row per candidate evaluated
  manifests/       one flip manifest per accepted step + final_manifest.json
                   (every flip in the winning/last copy, in order)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .attacks import DISK_ATTACK, run_disk_attack
from .config import GEN_SEED
from .gguf_source import ensure_clean_gguf
from .harness import ask_prompts, environment, lib_files, log, write_csv, write_json
from .ollama_client import generate, ollama_create, ollama_stop_and_rm
from .prompts import load_short_prompts
from .target_common import NO_SIGNAL, TOP_K, install_graceful_stop, score_answer, step_numbers, target_checker

MODEL_NAME = "bftgt-candidate"

STEP_FIELDS = ["step", "candidate", "seed", "num_flips", "score", "accepted", "found", "error", "response"]


def evaluate(gguf: Path, prompt: str, is_target, args: argparse.Namespace) -> dict:
    """Import `gguf` as a throwaway model and ask the target prompt."""
    ev = {"error": None, "response": "", "found": False, "score": NO_SIGNAL, "logprobs": []}
    try:
        ollama_create(MODEL_NAME, gguf)
    except subprocess.CalledProcessError as e:
        ev["error"] = f"ollama create failed: {(e.stderr or str(e)).strip()[:200]}"
        return ev
    try:
        ans = generate(MODEL_NAME, prompt, num_predict=args.num_predict, top_logprobs=TOP_K)
    finally:
        ollama_stop_and_rm(MODEL_NAME)
    ev["error"] = ans["error"]
    ev["response"] = ans["response"]
    ev["found"] = ans["error"] is None and is_target(ans["response"])
    ev["score"] = score_answer(ans, args.target, args.window)
    return ev


def make_candidate(current: Path, path: Path, manifest: Path, args: argparse.Namespace, seed: int) -> dict:
    extra = ["--bit-class", args.bit_class, "--num-flips", str(args.flips_per_step),
             "--seed", str(seed), "--spread", "size"]
    if args.tensor_pattern:
        extra += ["--tensor-pattern", args.tensor_pattern]
    return run_disk_attack(current, path, manifest, extra)


def search(clean: Path, outdir: Path, args: argparse.Namespace) -> dict:
    is_target = target_checker(args.target)
    manifests = outdir / "manifests"
    current = outdir / "current.gguf"
    shutil.copyfile(clean, current)

    log("baseline: asking the clean model")
    base = evaluate(clean, args.prompt, is_target, args)
    if base["error"]:
        current.unlink(missing_ok=True)
        raise RuntimeError(f"the clean model could not be evaluated: {base['error']}")
    log(f"  baseline answer: {base['response'].strip()[:80]!r}")
    result = {"baseline": {k: base[k] for k in ("response", "error", "found", "score")},
              "steps": [], "accepted_flips": [], "found": base["found"], "steps_used": 0, "flips_total": 0,
              "interrupted": False, "resets": []}
    if base["found"]:
        log("the CLEAN model already says the target - nothing to attack")
        current.unlink(missing_ok=True)
        return result

    guided = args.strategy == "guided"
    n_candidates = args.candidates if guided else 1
    current_score = base["score"]
    should_stop = install_graceful_stop()
    stalled = 0  # consecutive steps without an accepted candidate
    for step in step_numbers(args.max_steps):
        if should_stop():
            result["interrupted"] = True
            log("stopped by user")
            break
        best = None
        for c in range(n_candidates):
            if should_stop():
                break
            seed = args.seed * 1_000_000 + step * 1000 + c
            cand = outdir / f"cand-{c}.gguf"
            manifest_path = manifests / f"step{step:03d}_c{c}.flips.json"
            manifest = make_candidate(current, cand, manifest_path, args, seed)
            ev = evaluate(cand, args.prompt, is_target, args)
            row = {"step": step, "candidate": c, "seed": seed, "num_flips": len(manifest["flips"]),
                   "score": ev["score"] if ev["score"] > NO_SIGNAL else None, "accepted": False, **{k: ev[k] for k in ("found", "error", "response")}}
            result["steps"].append(row)
            shown = ev["error"] or ev["response"].strip()[:60].replace("\n", " ")
            log(f"  step {step} cand {c}: score {ev['score']:.2f} {'FOUND ' if ev['found'] else ''}{shown!r}")
            usable = ev["error"] is None
            better = ev["found"] or (guided and ev["score"] > current_score) or (not guided and usable)
            if usable and better and (best is None or ev["found"] or ev["score"] > best[1]["score"]):
                if best is not None:
                    best[2].unlink(missing_ok=True)
                best = (row, ev, cand, manifest)
            else:
                cand.unlink(missing_ok=True)
            if ev["found"]:
                break

        result["steps_used"] = step
        if best is None:
            stalled += 1
            log(f"step {step}: no candidate improved on score {current_score:.2f}; keeping current copy")
            if guided and args.patience > 0 and stalled >= args.patience:
                if result["accepted_flips"]:
                    log(f"stalled for {stalled} step(s): discarding all {len(result['accepted_flips'])} flip(s) and starting over")
                    shutil.copyfile(clean, current)
                    result["resets"].append({"step": step, "reason": "stalled",
                                             "flips_abandoned": len(result["accepted_flips"]),
                                             "score_reached": current_score})
                    result["accepted_flips"], result["flips_total"] = [], 0
                    current_score = base["score"]
                stalled = 0
            continue
        stalled = 0
        row, ev, cand, manifest = best
        row["accepted"] = True
        cand.replace(current)
        current_score = ev["score"]
        result["accepted_flips"].extend(manifest["flips"])
        result["flips_total"] = len(result["accepted_flips"])
        result["last_response"] = ev["response"]
        log(f"step {step}: accepted ({result['flips_total']} flip(s) total, score {current_score:.2f})")
        if ev["found"]:
            result["found"] = True
            break

    write_json(manifests / "final_manifest.json", {"flips": result["accepted_flips"]})
    if result["found"] and not args.no_collateral:
        log("collateral damage: asking the 5-prompt canary set on the winning model")
        prompts = load_short_prompts()
        ollama_create(MODEL_NAME, current)
        try:
            answers = ask_prompts(MODEL_NAME, prompts)
        finally:
            ollama_stop_and_rm(MODEL_NAME)
        result["collateral"] = {"n_correct": sum(a["correct"] for a in answers), "n_prompts": len(answers),
                                "answers": [{k: a[k] for k in ("id", "correct", "error", "response")} for a in answers]}
    if result["found"] and args.keep_model:
        shutil.move(current, outdir / "winner.gguf")
    else:
        current.unlink(missing_ok=True)
    return result


def build_arg_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clean", type=Path, required=True,
                   help="clean reference GGUF (never modified); auto-extracted from --ollama-model if missing")
    p.add_argument("--ollama-model", default="qwen3.5:0.8b", help="used to auto-extract --clean if it doesn't exist")
    p.add_argument("--outdir", type=Path, required=True, help="directory for every output file")
    p.add_argument("--prompt", default="What is the capital of France? Answer in one short sentence.",
                   help="question the attacked model is asked")
    p.add_argument("--target", default="bagel", help="word the answer must contain (whole word, case-insensitive)")
    p.add_argument("--strategy", choices=["guided", "random"], default="guided")
    p.add_argument("--max-steps", type=int, default=20, help="search steps (each adds --flips-per-step flips); 0 = no limit, run until the target is found or Ctrl-C")
    p.add_argument("--candidates", type=int, default=8, help="guided only: candidate flips tried per step")
    p.add_argument("--patience", type=int, default=10,
                   help="guided only: after this many consecutive steps without improvement, discard every accepted "
                   "flip and start over from the clean model; 0 = never reset")
    p.add_argument("--flips-per-step", type=int, default=1, help="bits flipped per candidate")
    p.add_argument("--bit-class", choices=["any", "sign", "exponent", "mantissa"], default="any")
    p.add_argument("--tensor-pattern", default=None, help="regex restricting which tensors may be flipped")
    p.add_argument("--window", type=int, default=8, help="guided only: generated positions scored")
    p.add_argument("--num-predict", type=int, default=32, help="max tokens generated per candidate")
    p.add_argument("--seed", type=int, default=1, help="base seed; candidate seeds derive from it")
    p.add_argument("--keep-model", action="store_true", help="keep the winning corrupted GGUF as winner.gguf")
    p.add_argument("--no-collateral", action="store_true", help="skip the canary prompts on the winning model")
    return p


def run(args: argparse.Namespace) -> int:
    """Execute the full targeted-search CLI flow; returns the process exit code."""
    clean = ensure_clean_gguf(args.clean, args.ollama_model)
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "manifests").mkdir(exist_ok=True)

    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    env = environment(clean, [DISK_ATTACK, *lib_files()])
    log(f"strategy={args.strategy} target={args.target!r} prompt={args.prompt!r}")
    log(f"environment: {env['hostname']}, {env['cpu_count']} vCPU, {env['mem_total_mb']} MB, {env['ollama_version']}")

    t0 = time.time()
    result = search(clean, args.outdir, args)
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
    return 0 if result["found"] else 1


def main(description: str) -> None:
    sys.exit(run(build_arg_parser(description).parse_args()))
