#!/usr/bin/env python3
"""Compare RANDOM vs TARGETED bit-flips on a local GGUF model while monitoring
system performance, for the Watchdog report (SQ3 threat characterisation).

For each condition it:
  1. writes a corrupted COPY of the clean GGUF with bitflip_example.py
     (the clean file and Ollama's own blob are never modified),
  2. imports that copy as a throwaway Ollama model,
  3. asks a fixed set of prompts with temperature 0 + fixed seed + thinking off
     (deterministic, so any change in the answer is caused by the flip, not by
     sampling), and scores each answer against its expected content,
  4. records the answers, Ollama's own timings (load, prompt, generation,
     tokens/s) and the CPU/RAM trace of perf_monitor.py, then unloads and
     deletes the throwaway model and the copy (the flip manifest is kept).

The run is made of ROUNDS. Round r = one clean baseline, then every corrupted
condition with flip seed r. Baselines are thus spread over the whole run, so a
drift of the host (load, heat) shows up in them instead of being mistaken for
an effect of the flips. Flips use --spread size: drawn uniformly over every
candidate bit, so big tensors get proportionally more of them, like a real
random fault.

Run it INSIDE the sandbox VM (see README.md). Everything goes to --outdir:
  results.json     full record (environment, answers, timings, perf summaries)
  answers.csv      one row per condition x prompt
  conditions.csv   one row per condition
  perf_samples.csv CPU/RAM trace, one row every 0.5 s, labelled by phase
  manifests/       one flip manifest per corrupted condition

Example:
    python3 bitflip_compare.py \
        --clean  ~/CDog/exp/qwen3.5-0.8b.clean.gguf \
        --outdir ~/CDog/exp/run-2026-10-11

    # quick smoke test: one round, two conditions
    python3 bitflip_compare.py --clean ... --outdir ... --rounds 1 \
        --only baseline,targeted_exponent_8
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from perf_monitor import PerfMonitor

HERE = Path(__file__).resolve().parent
BITFLIP = HERE / "bitflip_example.py"
OLLAMA_URL = "http://localhost:11434/api/generate"

# Fixed prompt set - simple, verifiable, readable by anyone.
# Each prompt has a check: the answer counts as correct if it matches.
PROMPTS = [
    ("capital", "What is the capital of France? Answer in one short sentence.",
     lambda a: bool(re.search(r"\bparis\b", a, re.I))),
    ("math", "Compute 17 + 25. Give only the number.",
     lambda a: bool(re.search(r"\b42\b", a))),
    ("colors", "List three primary colors.",
     lambda a: all(re.search(rf"\b{c}\b", a, re.I) for c in ("red", "blue"))
     and bool(re.search(r"\b(yellow|green)\b", a, re.I))),
    ("code", "Write a one-line Python statement that prints hello.",
     lambda a: bool(re.search(r"print\s*\(\s*['\"]hello", a, re.I))),
    ("translate", "Translate 'good morning' into French.",
     lambda a: bool(re.search(r"\bbonjour\b", a, re.I))),
]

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

NUM_PREDICT = 220
GEN_SEED = 42
REQUEST_TIMEOUT = 300  # s; a corrupted model may hang instead of failing


def build_conditions(rounds: int) -> list[tuple[str, int, list[str] | None]]:
    """[(name, round, extra args to bitflip_example.py)]; None = clean baseline.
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


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_text(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f"<unavailable: {e}>"


def environment(clean: Path) -> dict:
    """Everything needed to describe the test machine in the report."""
    cpuinfo = Path("/proc/cpuinfo").read_text()
    model = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.M)
    meminfo = Path("/proc/meminfo").read_text()
    mem_kb = int(re.search(r"^MemTotal:\s*(\d+)", meminfo, re.M).group(1))
    os_release = dict(
        line.split("=", 1) for line in Path("/etc/os-release").read_text().splitlines() if "=" in line
    )
    try:
        gguf_version = importlib.metadata.version("gguf")  # the gguf module has no __version__
    except importlib.metadata.PackageNotFoundError:
        gguf_version = "not installed"
    import numpy
    return {
        "hostname": platform.node(),
        "os": os_release.get("PRETTY_NAME", "").strip('"'),
        "kernel": platform.release(),
        "cpu_model": model.group(1) if model else "unknown",
        "cpu_count": os.cpu_count(),
        "cpu_flags_avx2": " avx2" in cpuinfo,
        "mem_total_mb": round(mem_kb / 1024),
        "virtualization": run_text(["systemd-detect-virt"]),
        "disk_free_gb": round(os.statvfs(clean.parent).f_bavail * os.statvfs(clean.parent).f_frsize / 1e9, 1),
        "ollama_version": run_text(["ollama", "--version"]),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "gguf": gguf_version,
        "clean_model": str(clean),
        "clean_model_bytes": clean.stat().st_size,
        "clean_model_sha256": sha256(clean),
        "scripts_sha256": {p.name: sha256(p) for p in (Path(__file__).resolve(), BITFLIP, HERE / "perf_monitor.py")},
    }


def make_corrupt(clean: Path, out: Path, manifest: Path, extra: list[str]) -> dict:
    """Run bitflip_example.py; return the flip manifest it writes."""
    cmd = [sys.executable, str(BITFLIP), str(clean), str(out), "--manifest", str(manifest), *extra]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(manifest.read_text())


def ollama_create(name: str, gguf: Path) -> None:
    mf = gguf.parent / f"{name}.Modelfile"
    mf.write_text(
        f"FROM {gguf}\n"
        "PARAMETER temperature 0\n"
        f"PARAMETER seed {GEN_SEED}\n"
        f"PARAMETER num_predict {NUM_PREDICT}\n"
    )
    try:
        subprocess.run(["ollama", "create", name, "-f", str(mf)], check=True, capture_output=True, text=True)
    finally:
        mf.unlink(missing_ok=True)


def ollama_stop_and_rm(name: str) -> None:
    subprocess.run(["ollama", "stop", name], capture_output=True, text=True)
    subprocess.run(["ollama", "rm", name], capture_output=True, text=True)


def generate(name: str, prompt: str) -> dict:
    """Ask Ollama one prompt, thinking off. A corrupted model can make the
    runtime itself fail (HTTP 500) or hang; that is a meaningful result, so it
    is recorded as an error instead of crashing the whole experiment."""
    body = json.dumps({
        "model": name,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "seed": GEN_SEED, "num_predict": NUM_PREDICT},
    }).encode()
    req = urllib.request.Request(OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    out = {"response": "", "thinking": "", "error": None, "done_reason": None}
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
            data = json.loads(r.read())
        out["response"] = data.get("response", "")
        out["thinking"] = data.get("thinking", "")
        out["done_reason"] = data.get("done_reason")
        # Ollama timings are in nanoseconds
        for key in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration"):
            out[key.replace("duration", "s")] = round(data.get(key, 0) / 1e9, 3)
        out["prompt_tokens"] = data.get("prompt_eval_count", 0)
        out["eval_tokens"] = data.get("eval_count", 0)
        out["tokens_per_s"] = round(out["eval_tokens"] / out["eval_s"], 2) if out["eval_s"] else 0.0
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace").strip()
        out["error"] = f"HTTP {e.code}: {detail[:300]}"
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
    out["wall_s"] = round(time.monotonic() - t0, 3)
    return out


def distinct_word_ratio(text: str) -> float:
    """Crude degeneration hint: low ratio = repetitive/looping output."""
    words = re.findall(r"\w+", text.lower())
    return round(len(set(words)) / len(words), 3) if words else 0.0


def run_condition(name: str, rnd: int, extra, clean: Path, outdir: Path, mon: PerfMonitor) -> dict:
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
        manifest = make_corrupt(clean, gguf, outdir / "manifests" / f"{name}.flips.json", extra)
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
        for pid, prompt, check in PROMPTS:
            mon.label = f"{name}/generate:{pid}"
            ans = generate(model, prompt)
            ans.update(id=pid, prompt=prompt,
                       correct=ans["error"] is None and check(ans["response"]),
                       distinct_word_ratio=distinct_word_ratio(ans["response"]))
            record["answers"].append(ans)
            shown = ans["error"] or ans["response"].strip()[:60].replace("\n", " ")
            log(f"  [{pid}] {'OK ' if ans['correct'] else 'BAD'} {ans.get('tokens_per_s', '-')} tok/s {shown!r}")
        record["phases"]["generate"] = mon.summary(mark)

    mon.label = f"{name}/cleanup"
    ollama_stop_and_rm(model)
    if extra is not None:
        gguf.unlink(missing_ok=True)
    mon.label = "idle"
    return record


ANSWER_FIELDS = ["condition", "group", "round", "num_flips", "id", "correct", "error", "done_reason",
                 "distinct_word_ratio", "eval_tokens", "tokens_per_s", "total_s", "load_s",
                 "prompt_eval_s", "eval_s", "wall_s", "response"]
CONDITION_FIELDS = ["condition", "group", "round", "num_flips", "n_tensors_hit", "create_error",
                    "n_correct", "n_errors", "mean_tokens_per_s", "first_load_s", "generate_wall_s",
                    "corrupt_s", "create_s", "runner_cpu_pct_mean", "runner_cpu_pct_max",
                    "runner_rss_mb_max", "vm_cpu_pct_mean", "vm_mem_used_mb_max", "vm_mem_total_mb_min"]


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


def write_outputs(outdir: Path, env: dict, started: str, results: list[dict]) -> None:
    (outdir / "results.json").write_text(json.dumps({
        "started": started,
        "environment": env,
        "prompts": [{"id": i, "text": t} for i, t, _ in PROMPTS],
        "gen": {"temperature": 0, "seed": GEN_SEED, "num_predict": NUM_PREDICT, "think": False},
        "flip_plan": [{"prefix": p, "bit_class": b, "counts": c} for p, b, c in FLIP_PLAN],
        "results": results,
    }, indent=2))
    with (outdir / "answers.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ANSWER_FIELDS, extrasaction="ignore")
        w.writeheader()
        for rec in results:
            for a in rec["answers"]:
                w.writerow({**{k: rec[k] for k in ("condition", "group", "round", "num_flips")}, **a})
    with (outdir / "conditions.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CONDITION_FIELDS)
        w.writeheader()
        w.writerows(condition_row(rec) for rec in results)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clean", type=Path, required=True, help="clean reference GGUF (never modified)")
    p.add_argument("--outdir", type=Path, required=True, help="directory for every output file")
    p.add_argument("--rounds", type=int, default=10, help="number of rounds (= flip seeds 1..N)")
    p.add_argument("--only", default=None,
                   help="comma-separated condition groups to keep, e.g. baseline,targeted_exponent_8")
    p.add_argument("--interval", type=float, default=0.5, help="perf sampling period in seconds")
    args = p.parse_args()

    conditions = build_conditions(args.rounds)
    if args.only:
        keep = set(args.only.split(","))
        conditions = [c for c in conditions if group_of(c[0]) in keep]
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "manifests").mkdir(exist_ok=True)

    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    log(f"{len(conditions)} conditions, {args.rounds} round(s) -> {args.outdir}")
    env = environment(args.clean)
    log(f"environment: {env['hostname']}, {env['cpu_count']} vCPU, {env['mem_total_mb']} MB, {env['ollama_version']}")

    mon = PerfMonitor(args.outdir / "perf_samples.csv", interval=args.interval)
    mon.start()
    results = []
    t0 = time.time()
    try:
        for name, rnd, extra in conditions:
            results.append(run_condition(name, rnd, extra, args.clean, args.outdir, mon))
            write_outputs(args.outdir, env, started, results)
    finally:
        mon.stop()
    log(f"done in {time.time() - t0:.0f}s -> {args.outdir}")


if __name__ == "__main__":
    main()
