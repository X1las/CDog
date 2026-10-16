#!/usr/bin/env python3
"""EXP-0 acceptance gate: collate the result JSONs into results/acceptance.md; exit 1 if any criterion fails.
Protocol acceptance: "clean runs reproducible; noise floor recorded; a single known flip produces a measurable, repeatable change."
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"


def J(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    nf, sm, mf, ts = J("noise_floor.json"), J("smoke_flip.json"), J("manifest_selftest.json"), J("test_flip_semantics.json")
    rows = []

    def add(crit, ok, detail):
        rows.append((crit, "PASS" if ok else "FAIL", detail))

    if nf:
        A, D = nf["A_repeatability"], nf["D_floor_by_depth"]
        add("Clean runs reproducible (5 repeats: PPL, KL, top-1, generation bit-identical)", A["ppl_spread"] == 0 and A["kld_max"] < 1.5e-6 and A["generation_identical"],
            f"PPL spread {A['ppl_spread']}, max KLD {A['kld_max']}, generation identical: {A['generation_identical']}")
        add("Results independent of thread count (1/4/6/12)", nf["B_threads_bit_identical"], f"PPL per thread count: {[b['ppl_q'] for b in nf['B_thread_invariance']]}")
        add("Sub-threshold controls give exactly 0 (unseen embedding row x65536; 1-ULP F32 norm weight)", nf["C_all_exactly_zero"],
            "; ".join(f"{c['control']}: KLD {c['mean_kld']:.1e}" for c in nf["C_subthreshold_controls"]))
        add("Noise floor recorded (null-perturbation floor vs depth)", True,
            f"early {D['early_median']:.2e}, mid {D['mid_median']:.2e}, late {D['late_median']:.2e}, last layer {D['last_layer_median']:.2e}, max {D['overall_max']:.2e}")
        add("Generation trigger (mean KLD 0.02) is >= 2x the largest null floor", nf["gen_kld_threshold_ok"], f"largest null-floor sample {D['overall_max']:.2e}")
    else:
        add("noise_floor.py has run", False, "results/noise_floor.json missing")
    add("Offset math verified against gguf-py dequantiser (every field/bit/coordinate)", bool(ts and ts["PASS"]), f"{ts['flips_checked']} flips, {ts['failures']} failures" if ts else "missing")
    add("Smoke flip (d bit 14, mid-network): exactly one bit changed, repeatable, large effect", bool(sm and sm["PASS"]),
        f"PPL {sm['clean_ppl']:.2f} -> {sm['flipped_ppl']:.3g}, mean KLD {sm['mean_kld']:.2f}, top-1 {sm['same_top_p']:.2f}%, gibberish={sm['gibberish']}" if sm else "missing")
    add("Baseline hash manifest built and localises one flip per field class", bool(mf and mf["PASS"]),
        f"{mf['tensors']} tensors, chunk={mf['chunk_blocks']} blocks; hdr-only hash = {100 * mf['hdr_fraction']:.1f}% of Q4_K bytes but only {mf['hdr_speedup_vs_full']:.1f}x faster" if mf else "missing")
    ok = all(r[1] == "PASS" for r in rows)
    md = ["# EXP-0 acceptance", "", "| criterion | result | detail |", "|---|---|---|"] + [f"| {c} | **{s}** | {d} |" for c, s, d in rows] + ["", f"**EXP-0 {'PASSED' if ok else 'FAILED'}**", ""]
    (RES / "acceptance.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
