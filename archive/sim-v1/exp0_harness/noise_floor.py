#!/usr/bin/env python3
"""EXP-0.3 / 0.4: determinism and noise floors.

A. repeatability   clean model vs its own reference, 5 repeats, same config      -> must be bit-identical
B. invariance      1/4/6/12 threads; repack on/off (repack changes arithmetic, so it is *reported*, not required to match)
C. sub-threshold   perturbations that cannot matter (unseen embedding row, 1-ULP F32 norm weight) -> must give exactly 0
D. floor vs depth  the SMALLEST Q4_K perturbation (fp16 d mantissa LSB of one block) in ffn_up at 15 depths x 3 blocks.
                   This is the number that gates every "a flip changed behaviour" claim: ANY real weight change re-rolls the
                   int8 activation rounding downstream and moves mean KLD to a depth-dependent floor (not to zero).

    python exp0_harness/noise_floor.py [--quick]
Writes results/noise_floor.json, results/floor_by_layer.csv, results/floor_by_layer.png
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import gguf_map as g  # noqa: E402
from lib import metrics as M  # noqa: E402
from lib.evalflip import SCRATCH, EvalConfig, ensure_clean_reference, eval_flip  # noqa: E402
from lib.flip import FlipSpec, ScratchModel, file_offset  # noqa: E402
from lib.paths import DATA, model_path  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
SEED = 20261009


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="main")
    ap.add_argument("--quick", action="store_true", help="fewer repeats/layers (pipeline check only)")
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    cfg = EvalConfig(model_key=a.model, threads=6)
    ref = ensure_clean_reference(cfg)
    model = cfg.model
    out: dict = {"model": model.name, "ctx": cfg.ctx, "chunks": cfg.chunks, "clean_ppl": ref["ppl"]}
    t0 = time.time()

    # ---------------------------------------------------------------- A. repeatability
    reps = 2 if a.quick else 5
    runs = [M.ppl_kl(model, cfg.text_file, cfg.base_kld, cfg.ctx, cfg.chunks, cfg.threads) for _ in range(reps)]
    gens = [M.generate(model, cfg.gen_prompt, cfg.gen_tokens, cfg.threads)["text"] for _ in range(reps)]
    out["A_repeatability"] = dict(
        repeats=reps, ppl_q=[r["ppl_q"] for r in runs], mean_kld=[r["mean_kld"] for r in runs], same_top_p=[r["same_top_p"] for r in runs],
        ppl_spread=float(np.ptp([r["ppl_q"] for r in runs])), kld_max=float(max(r["mean_kld"] for r in runs)),
        generation_identical=len(set(gens)) == 1 and gens[0].strip() == ref["gen_text"].strip())
    print("A", out["A_repeatability"], flush=True)

    # ---------------------------------------------------------------- B. thread / repack invariance
    B = []
    for th in ((4, 12) if a.quick else (1, 4, 6, 12)):
        r = M.ppl_kl(model, cfg.text_file, cfg.base_kld, cfg.ctx, cfg.chunks, th)
        B.append(dict(threads=th, ppl_q=r["ppl_q"], mean_kld=r["mean_kld"], same_top_p=r["same_top_p"], wall=r["wall_ppl"]))
    out["B_thread_invariance"] = B
    out["B_threads_bit_identical"] = len({b["ppl_q"] for b in B}) == 1
    print("B", B, flush=True)

    # ---------------------------------------------------------------- C. sub-threshold controls
    sm = ScratchModel(model, SCRATCH / f"{a.model}_noise.gguf")
    alltens = {t.name: t for t in g.load_tensors(model)}
    q4 = g.q4k_tensors(model)
    ids = json.loads((DATA / f"eval_tokens_{model.stem}_{cfg.ctx * cfg.chunks}.json").read_text()) if (DATA / f"eval_tokens_{model.stem}_{cfg.ctx * cfg.chunks}.json").exists() else None
    if ids is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp1_sensitivity"))
        from plan import eval_token_ids
        ids = eval_token_ids(model, cfg.text_file, cfg.ctx * cfg.chunks)
    emb = alltens["token_embd.weight"]
    bpr = emb.shape[0] // 256
    rng = np.random.default_rng(SEED)
    unseen_rows = [int(r) for r in rng.choice(np.setdiff1d(np.arange(emb.shape[1]), ids), 3, replace=False)]
    C = []
    for row in unseen_rows:
        off, bit = file_offset(emb, row * bpr + int(rng.integers(bpr)), FlipSpec("d", 14))
        r = eval_flip(cfg, ref, sm, off, bit)
        C.append(dict(control="unseen_embedding_row d.b14 (x65536)", mean_kld=r["mean_kld"], same_top_p=r["same_top_p"], ppl_q=r["ppl_q"]))
    for layer in (2, 14, 27):
        t = alltens[f"blk.{layer}.ffn_norm.weight"]
        r = eval_flip(cfg, ref, sm, t.data_offset + 4 * 100, 0)
        C.append(dict(control=f"F32 norm weight 1-ULP (L{layer})", mean_kld=r["mean_kld"], same_top_p=r["same_top_p"], ppl_q=r["ppl_q"]))
    out["C_subthreshold_controls"] = C
    out["C_all_exactly_zero"] = all(abs(c["mean_kld"]) < 1.5e-6 and c["same_top_p"] == 100.0 for c in C)
    print("C", out["C_all_exactly_zero"], flush=True)

    # ---------------------------------------------------------------- D. null-perturbation floor vs depth
    n_layers = g.model_meta(model)["n_layers"]
    layers = [0, 13, 27] if a.quick else sorted({*range(0, n_layers, 2), n_layers - 1})
    per = 1 if a.quick else 3
    rows = []
    for layer in layers:
        t = alltens[f"blk.{layer}.ffn_up.weight"]
        assert t.qtype == "Q4_K"
        for k in range(per):
            blk = int(rng.integers(t.n_blocks))
            off, bit = file_offset(t, blk, FlipSpec("d", 0))
            r = eval_flip(cfg, ref, sm, off, bit)
            rows.append(dict(layer=layer, block=blk, mean_kld=r["mean_kld"], same_top_p=r["same_top_p"], dppl=r["dppl"], status=r["status"]))
        print(f"  D layer {layer:2d}: " + " ".join(f"{x['mean_kld']:.2e}" for x in rows[-per:]), flush=True)
    assert sm.verify_clean(), "scratch copy no longer identical to the source model"
    df = pd.DataFrame(rows)
    df.to_csv(RES / "floor_by_layer.csv", index=False)
    by = df.groupby("layer").mean_kld.agg(["median", "max"])
    third = lambda lo, hi: df[(df.layer >= lo) & (df.layer < hi)].mean_kld  # noqa: E731
    out["D_floor_by_depth"] = {
        "early_median": float(third(0, n_layers // 3).median()), "mid_median": float(third(n_layers // 3, 2 * n_layers // 3).median()),
        "late_median": float(third(2 * n_layers // 3, n_layers).median()), "overall_max": float(df.mean_kld.max()),
        "last_layer_median": float(df[df.layer == n_layers - 1].mean_kld.median())}
    out["gen_kld_threshold_used"] = 0.02
    out["gen_kld_threshold_ok"] = bool(df.mean_kld.max() * 2 < 0.02)
    out["minutes"] = (time.time() - t0) / 60
    (RES / "noise_floor.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.scatter(df.layer, df.mean_kld.clip(lower=1e-7), s=18, alpha=.7, label="d bit0 flip (smallest Q4_K perturbation)")
    ax.plot(by.index, by["median"].clip(lower=1e-7), lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("layer of the flipped ffn_up block")
    ax.set_ylabel("mean KLD vs clean (nats)")
    ax.set_title("Null-perturbation floor: any weight change re-rolls int8\nactivation rounding; floor shrinks toward the last layer", fontsize=9)
    ax.axhline(1e-6, ls=":", c="gray")
    ax.text(0.2, 1.4e-6, "clean-vs-clean instrument floor (~1e-6)", fontsize=7, color="gray")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "floor_by_layer.png", dpi=150)

    print(json.dumps({k: out[k] for k in ("A_repeatability", "B_threads_bit_identical", "C_all_exactly_zero", "D_floor_by_depth", "gen_kld_threshold_ok")}, indent=2, default=float))


if __name__ == "__main__":
    main()
