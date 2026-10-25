#!/usr/bin/env python3
"""EXP-1 executor: run every sample of a plan (Route A: flip a scratch copy of the GGUF, reload, measure).

Resumable: rows are appended to results/samples_<name>.csv as they finish; re-running skips finished sample_keys
(so a plan with a larger K just adds the new draws).
Sequential per worker, W workers in parallel (each owns a private 1.1 GB scratch copy; the original is never opened for writing).

    python exp1_sensitivity/run.py --plan exp1_sensitivity/results/plan_standard.csv --name standard --workers 2 --threads 6
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.evalflip import SCRATCH, EvalConfig, ensure_clean_reference, eval_flip  # noqa: E402
from lib.flip import ScratchModel  # noqa: E402
from lib.paths import PINS, SIM  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULT_COLS = ["status", "rc", "ppl_q", "ppl_base", "dppl", "ln_ppl_ratio", "mean_kld", "kld_se", "kld_median", "kld_p99", "max_kld",
               "same_top_p", "rms_dp", "mean_dp", "byte_old", "byte_new", "gen_run", "audit", "gibberish", "diverges", "common_prefix", "why",
               "gen_text", "wall_ppl", "wall_gen", "worker", "finished_at", "err_tail"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--name", required=True, help="output is results/samples_<name>.csv")
    ap.add_argument("--model", default="main")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=6, help="llama.cpp threads per worker")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="stop after N new samples (0 = all)")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop launching new samples after this long (0 = no limit)")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--gen-kld", type=float, default=None, help="generate text when mean KLD exceeds this (default 0.02, ~3x the null-perturbation floor)")
    ap.add_argument("--audit-every", type=int, default=6, help="also generate for 1 in N sub-threshold samples (0 = never)")
    a = ap.parse_args()

    cfg = EvalConfig(model_key=a.model, ctx=a.ctx, chunks=a.chunks, threads=a.threads)
    if a.gen_kld is not None:
        cfg.gen_kld_threshold = a.gen_kld
    print(f"generation trigger: mean KLD > {cfg.gen_kld_threshold:g}, plus audit of 1 in {a.audit_every} of the rest")

    ref = ensure_clean_reference(cfg)
    print(f"clean reference: PPL {ref['ppl']:.4f}; clean text: {ref['gen_text'][:80]!r}")

    plan = pd.read_csv(a.plan)
    out = HERE / "results" / f"samples_{a.name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        prev = pd.read_csv(out, usecols=["sample_key", "status"])
        done = dict(zip(prev.sample_key, prev.status))
    todo = plan[~plan.sample_key.isin([s for s, st in done.items() if a.retry_failed is False or st == "ok"])]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"{len(plan)} planned, {len(done)} already done, {len(todo)} to run  [{a.workers} workers x {a.threads} threads]")
    if todo.empty:
        return

    cols = list(plan.columns) + RESULT_COLS
    new_file = not out.exists()
    fh = open(out, "a", newline="", encoding="utf-8")
    wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
    if new_file:
        wr.writeheader()
    lock = threading.Lock()
    t0 = time.time()
    n_done = [0]
    stop = threading.Event()
    src = cfg.model
    scratch = {}

    def worker_init(w):
        if w not in scratch:
            scratch[w] = ScratchModel(src, SCRATCH / f"{a.model}_w{w}.gguf")
        return scratch[w]

    def job(args):
        i, row = args
        if stop.is_set():
            return
        w = i % a.workers
        sm = worker_init(w)
        audit = bool(a.audit_every) and zlib.crc32(row.sample_key.encode()) % a.audit_every == 0
        r = eval_flip(cfg, ref, sm, int(row.abs_offset), int(row.bit_in_byte), audit=audit)
        r.update(worker=w, finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        rec = {**row._asdict(), **r}
        with lock:
            wr.writerow(rec)
            fh.flush()
            n_done[0] += 1
            n = n_done[0]
            if n % 10 == 0 or n == len(todo):
                el = time.time() - t0
                rate = n / el * 60
                print(f"[{n}/{len(todo)}] {rate:.1f} samples/min, elapsed {el / 60:.1f} min, ETA {(len(todo) - n) / max(rate, 1e-9):.0f} min", flush=True)
        if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
            stop.set()

    # round-robin ownership of scratch files: sample i always uses worker i % W, but we want true parallelism, so use one
    # sequential lane per worker.
    lanes = [[] for _ in range(a.workers)]
    for i, row in enumerate(todo.itertuples(index=False)):
        lanes[i % a.workers].append((i, row))

    def lane(items):
        for it in items:
            if stop.is_set():
                break
            job(it)

    try:
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(lane, lanes))
    except KeyboardInterrupt:
        stop.set()
        print("interrupted: waiting for in-flight samples to restore their scratch files ...")
    finally:
        fh.close()
        meta = dict(plan=a.plan, name=a.name, args=vars(a), llama_cpp_commit=PINS["llama_cpp"]["commit"], model=PINS["models"][a.model],
                    clean_ppl=ref["ppl"], gen_kld_threshold=cfg.gen_kld_threshold, python=platform.python_version(), platform=platform.platform(),
                    last_run_minutes=(time.time() - t0) / 60, last_run_samples=n_done[0], finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
        (HERE / "results" / f"meta_{a.name}.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    for sm in scratch.values():
        assert sm._undo is None


if __name__ == "__main__":
    main()
