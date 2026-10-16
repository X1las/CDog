#!/usr/bin/env python3
"""Reproducibility check: re-run N already-recorded flips from a private fresh scratch copy, with a different thread count / process layout than
the original run, and require *exactly* equal numbers (status, PPL, mean KLD, top-1 agreement, bytes, and the gibberish flag when generation ran).

    python exp1_sensitivity/verify_repro.py --name standard --n 12 --threads 12
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.evalflip import SCRATCH, EvalConfig, ensure_clean_reference, eval_flip  # noqa: E402
from lib.flip import ScratchModel  # noqa: E402

HERE = Path(__file__).resolve().parent


def same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    d = pd.read_csv(HERE / "results" / f"samples_{a.name}.csv")
    d = d[d.status == "ok"]
    rng = np.random.default_rng(a.seed)
    loud = d[d.mean_kld > 0.02]
    pick = pd.concat([d.iloc[rng.choice(len(d), a.n - a.n // 3, replace=False)], loud.iloc[rng.choice(len(loud), a.n // 3, replace=False)]]).drop_duplicates("sample_key")
    cfg = EvalConfig(threads=a.threads)
    ref = ensure_clean_reference(cfg)
    sm = ScratchModel(cfg.model, SCRATCH / "main_repro.gguf")
    bad, rows = 0, []
    for r in pick.itertuples(index=False):
        audit = bool(zlib.crc32(r.sample_key.encode()) % 6 == 0)
        n = eval_flip(cfg, ref, sm, int(r.abs_offset), int(r.bit_in_byte), audit=audit)
        checks = {k: same(float(n[k]) if not isinstance(n[k], str) else n[k], float(getattr(r, k)) if not isinstance(getattr(r, k), str) else getattr(r, k))
                  for k in ("ppl_q", "mean_kld", "same_top_p", "byte_old", "byte_new")}
        checks["status"] = n["status"] == r.status
        checks["gibberish"] = same(float(n["gibberish"]), float(r.gibberish))
        ok = all(checks.values())
        bad += not ok
        rows.append(dict(sample_key=r.sample_key, mean_kld_orig=r.mean_kld, mean_kld_rerun=n["mean_kld"], identical=ok))
        print(("OK  " if ok else "FAIL"), r.sample_key, f"orig {r.mean_kld:.6g}  rerun {n['mean_kld']:.6g}", "" if ok else checks, flush=True)
    assert sm.verify_clean()
    res = dict(name=a.name, rerun_threads=a.threads, n=len(rows), mismatches=bad, PASS=bad == 0, rows=rows)
    (HERE / "results" / f"repro_check_{a.name}.json").write_text(json.dumps(res, indent=2))
    print(f"{len(rows) - bad}/{len(rows)} flips reproduced exactly")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
