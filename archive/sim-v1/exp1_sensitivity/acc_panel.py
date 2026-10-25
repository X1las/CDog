#!/usr/bin/env python3
"""EXP-1 accuracy panel (protocol metric: delta accuracy). HellaSwag costs ~1.7 s/task/model, so it is NOT run on every flip:
it is run on one representative flip per chosen cell - the sample whose mean KLD is the median of that cell - plus the clean model.

    python exp1_sensitivity/acc_panel.py --name standard --tasks 100 --cells d.b14,d.b13,d.b12,d.b15,dmin.b14,sc.b05,m.b05,qs.b03,d.b00

Accuracy is the fraction of the first N tasks of llama.cpp's fixed shuffle (seed 1) whose correct ending has the best length-normalised log-likelihood.
With N=100 the binomial s.e. is ~5 points: only large effects are resolvable.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import metrics as M  # noqa: E402
from lib.evalflip import SCRATCH  # noqa: E402
from lib.flip import ScratchModel  # noqa: E402
from lib.paths import DATA, model_path  # noqa: E402

HERE = Path(__file__).resolve().parent
COLS = ["cell", "sample_key", "location", "tensor", "acc", "n", "mean_kld", "wall"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tasks", type=int, default=100)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--cells", default="d.b14,d.b13,d.b12,d.b15,dmin.b14,sc.b05,m.b05,qs.b03,d.b00")
    a = ap.parse_args()
    d = pd.read_csv(HERE / "results" / f"samples_{a.name}.csv")
    d = d[~d.cell.str.endswith("|control")]
    model = model_path("main")
    out_path = HERE / "results" / f"acc_panel_{a.name}.csv"
    done = set(pd.read_csv(out_path).cell) if out_path.exists() else set()
    rows = []
    if "clean" not in done:
        h = M.hellaswag(model, DATA / "hellaswag_val_full.txt", a.tasks, a.threads)
        rows.append(dict(cell="clean", sample_key="", location="", tensor="", acc=h["acc"], n=h["n"], mean_kld=0.0, wall=h["wall"]))
        print(rows[-1], flush=True)
    clean_acc = None
    sm = ScratchModel(model, SCRATCH / "main_acc.gguf")
    for cell in a.cells.split(","):
        if cell in done:
            continue
        g = d[(d.cell == cell) & (d.status == "ok")].sort_values("mean_kld")
        if g.empty:
            print("no samples for", cell)
            continue
        r = g.iloc[len(g) // 2]
        sm.flip(int(r.abs_offset), int(r.bit_in_byte))
        try:
            h = M.hellaswag(sm.dst, DATA / "hellaswag_val_full.txt", a.tasks, a.threads)
        finally:
            sm.restore()
        rows.append(dict(cell=cell, sample_key=r.sample_key, location=r.location, tensor=r.tensor, acc=h["acc"], n=h["n"], mean_kld=r.mean_kld, wall=h["wall"]))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).reindex(columns=COLS).to_csv(out_path, mode="a", header=not out_path.exists(), index=False)
        rows = []
    if rows:
        pd.DataFrame(rows).reindex(columns=COLS).to_csv(out_path, mode="a", header=not out_path.exists(), index=False)
    assert sm.verify_clean()
    t = pd.read_csv(out_path)
    ca = float(t[t.cell == "clean"].acc.iloc[0])
    t["dacc"] = t.acc - ca
    t.to_csv(out_path, index=False)
    print(t[["cell", "acc", "dacc", "mean_kld"]].to_string())


if __name__ == "__main__":
    main()
