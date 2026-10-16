#!/usr/bin/env python3
"""EXP-1 analysis: raw rows (samples_<name>.csv) -> tables + figures. Never edits the CSV.

Key idea (see README "Why the analysis is not just a median"): any non-trivial weight change re-rolls int8 activation rounding downstream
and lands mean KLD on a depth-dependent *null floor* (~6e-3 early layers, ~0 in the last). So damage is judged against that floor:
    floor(layer)  = running median of mean-KLD over the NULL cells (d/dmin bits 0-3: perturbations of <= 0.8 % of one block's scale)
    above_floor   = mean_kld > max(3 * floor(layer), 1e-4)
    catastrophic  = mean_kld > 1 nat  or  generated text flagged gibberish  or  non-finite logits / crash
    quiet         = above_floor and not catastrophic   (the stealth candidates)

    python exp1_sensitivity/analyze.py --name standard
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.flip import FIELD_BITS, FlipSpec, block_byte_bit  # noqa: E402

HERE = Path(__file__).resolve().parent
FIELDS = list(FIELD_BITS)
COL = {"d": "#c0392b", "dmin": "#e67e22", "sc": "#2980b9", "m": "#16a085", "qs": "#7f8c8d"}
NULL_CELLS = [("d", b) for b in range(4)] + [("dmin", b) for b in range(4)]
CATA_KLD = 1.0


def boot_ci(x, fn=np.median, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    r = np.random.default_rng(seed)
    b = [fn(r.choice(x, len(x))) for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan)
    ci = stats.binomtest(int(k), int(n)).proportion_ci(method="wilson")
    return float(ci.low), float(ci.high)


def load(name):
    d = pd.read_csv(HERE / "results" / f"samples_{name}.csv")
    d = d[~d.cell.str.endswith("|control")].copy() if False else d
    d["control"] = d.cell.str.endswith("|control")
    d["fatal"] = d.status.isin(["nonfinite", "crash", "timeout"])
    d["kld"] = d.mean_kld.where(~d.fatal, np.inf)
    d["lkld"] = np.log10(d.kld.clip(lower=1e-7, upper=1e3))
    return d


def fit_floor(d):
    """running median (+-2 layers) of mean KLD over the null cells; layer -1 (embedding) uses layer 0 (it feeds every layer)."""
    m = np.zeros(len(d), bool)
    for f, b in NULL_CELLS:
        m |= (d.field == f) & (d.bit == b)
    nul = d[m & ~d.control & (d.layer >= 0) & ~d.fatal & (d.location != "emb_unseen")][["layer", "mean_kld"]]
    f0 = HERE.parent / "exp0_harness" / "results" / "floor_by_layer.csv"   # EXP-0's dedicated null samples (d bit0, ffn_up, 15 depths)
    if f0.exists():
        nul = pd.concat([nul, pd.read_csv(f0)[["layer", "mean_kld"]]], ignore_index=True)
    layers = np.arange(0, max(int(d.layer.max()), 0) + 1)
    fl = np.full(len(layers), np.nan)
    for L in layers:
        w = nul[(nul.layer - L).abs() <= 2]
        if len(w) >= 3:
            fl[L] = w.mean_kld.median()
    fl = pd.Series(fl).interpolate(limit_direction="both").fillna(0.0).to_numpy()
    return layers, fl, nul


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    out = HERE / "results" / f"analysis_{a.name}"
    out.mkdir(parents=True, exist_ok=True)
    d = load(a.name)
    main_d = d[~d.control].copy()
    layers, fl, nul = fit_floor(main_d)
    floor_of = lambda L: fl[np.clip(np.where(L < 0, 0, L), 0, len(fl) - 1).astype(int)]  # noqa: E731
    main_d["floor"] = floor_of(main_d.layer.to_numpy())
    main_d["above_floor"] = main_d.kld > np.maximum(3 * main_d.floor, 1e-4)
    gib = main_d.gibberish.fillna(0).astype(bool)
    main_d["catastrophic"] = main_d.fatal | (main_d.kld > CATA_KLD) | gib
    main_d["quiet"] = main_d.above_floor & ~main_d.catastrophic
    main_d["excess"] = (main_d.kld - main_d.floor).clip(lower=0)

    # ------------------------------------------------------------------ audit of the generation trigger
    aud = main_d[main_d.audit == True]  # noqa: E712
    audit = dict(n_audited=int(len(aud)), n_gibberish=int(aud.gibberish.fillna(0).sum()),
                 max_kld_audited=float(aud.mean_kld.max()) if len(aud) else None, n_diverged=int(aud.diverges.fillna(0).sum()))

    # ------------------------------------------------------------------ per (field, bit) table
    rows = []
    for (f, b), g in main_d.groupby(["field", "bit"]):
        lo, hi = boot_ci(g.lkld)
        pc = wilson(g.catastrophic.sum(), len(g))
        pa = wilson(g.above_floor.sum(), len(g))
        pq = wilson(g.quiet.sum(), len(g))
        rows.append(dict(field=f, bit=b, n=len(g), median_kld=float(g.kld.median()), median_log10kld=float(g.lkld.median()),
                         ci_lo_log10=lo, ci_hi_log10=hi, ci_width_log10=hi - lo, mean_log10kld=float(g.lkld.mean()),
                         p_above_floor=g.above_floor.mean(), p_above_lo=pa[0], p_above_hi=pa[1],
                         p_catastrophic=g.catastrophic.mean(), p_cata_lo=pc[0], p_cata_hi=pc[1],
                         p_quiet=g.quiet.mean(), p_quiet_lo=pq[0], p_quiet_hi=pq[1],
                         p_gibberish=float(gib[g.index].mean()), median_dw_rel=float(g.dw_rel.replace(np.inf, np.nan).median()),
                         median_dppl=float(g.dppl.replace([np.inf, -np.inf], np.nan).median()),
                         median_top1_pct=float(g.same_top_p.median()), n_fatal=int(g.fatal.sum())))
    cells = pd.DataFrame(rows)
    cells["field"] = pd.Categorical(cells.field, FIELDS, ordered=True)
    cells = cells.sort_values(["field", "bit"])
    cells.to_csv(out / "table_cells.csv", index=False)

    # ------------------------------------------------------------------ per-location (headline fields pooled by class)
    def klass(r):
        if r.field in ("d", "dmin"):
            return f"{r.field} exp-top2 (b13,b14)" if r.bit in (13, 14) else (f"{r.field} exp-low3 (b10-12)" if r.bit >= 10 else (f"{r.field} sign" if r.bit == 15 else f"{r.field} mantissa"))
        return r.field
    main_d["klass"] = main_d.apply(klass, axis=1)
    loc = main_d.groupby(["klass", "location"]).agg(n=("kld", "size"), median_log10kld=("lkld", "median"), p_cata=("catastrophic", "mean"),
                                                 p_quiet=("quiet", "mean"), p_above=("above_floor", "mean")).reset_index()
    loc.to_csv(out / "table_location.csv", index=False)
    depth = main_d.groupby(["klass", "depth"]).agg(n=("kld", "size"), median_log10kld=("lkld", "median"), p_cata=("catastrophic", "mean")).reset_index()
    depth.to_csv(out / "table_depth.csv", index=False)
    role = main_d[main_d.group.isin(["attention", "ffn"])].groupby(["klass", "role"]).agg(n=("kld", "size"), median_log10kld=("lkld", "median"), p_cata=("catastrophic", "mean")).reset_index()
    role.to_csv(out / "table_role.csv", index=False)
    # pooled over the loud bits (d,dmin x bits 13,14): which tensor roles survive a x256 / x65536 scale error on one 256-weight block?
    top2 = main_d[main_d.field.isin(["d", "dmin"]) & main_d.bit.isin([13, 14])]
    rr = []
    for rl, g in top2.groupby("role"):
        lo, hi = wilson(g.catastrophic.sum(), len(g))
        rr.append(dict(role=rl, n=len(g), n_catastrophic=int(g.catastrophic.sum()), p_catastrophic=g.catastrophic.mean(), p_cata_lo=lo, p_cata_hi=hi,
                       n_above_floor=int(g.above_floor.sum()), n_quiet=int(g.quiet.sum()), p_quiet=g.quiet.mean(), median_log10kld=float(g.lkld.median())))
    pd.DataFrame(rr).sort_values("p_catastrophic").to_csv(out / "table_role_top2.csv", index=False)
    ctl = d[d.control].groupby("field").agg(n=("kld", "size"), max_kld=("kld", "max"), median_kld=("kld", "median"), min_top1=("same_top_p", "min")).reset_index()
    ctl.to_csv(out / "table_control_emb_unseen.csv", index=False)

    # ------------------------------------------------------------------ damage per byte (block map)
    P = cells.set_index(["field", "bit"])
    cell_cata = {k: P.loc[k, "p_catastrophic"] for k in P.index}
    cell_lk = {k: P.loc[k, "median_log10kld"] for k in P.index}
    cell_above = {k: P.loc[k, "p_above_floor"] for k in P.index}
    bitmap = {}
    for f in ("sc", "m"):
        for j in range(8):
            for p in range(6):
                bitmap[block_byte_bit(FlipSpec(f, p, j=j))] = (f, p)
    for by in range(0, 4):
        for bi in range(8):
            bitmap[(by, bi)] = ("d" if by < 2 else "dmin", 8 * (by % 2) + bi)
    for by in range(16, 144):
        for bi in range(8):
            bitmap[(by, bi)] = ("qs", bi % 4)
    assert len(bitmap) == 144 * 8
    byte_rows = []
    for by in range(144):
        ks = [bitmap[(by, bi)] for bi in range(8)]
        ks = [k for k in ks if k in cell_cata]
        if not ks:
            continue
        byte_rows.append(dict(byte=by, region="hdr" if by < 4 else ("scales" if by < 16 else "qs"), p_cata=np.mean([cell_cata[k] for k in ks]),
                              p_above_floor=np.mean([cell_above[k] for k in ks]), mean_log10kld=np.mean([cell_lk[k] for k in ks])))
    bytes_df = pd.DataFrame(byte_rows)
    bytes_df.to_csv(out / "table_bytes.csv", index=False)
    reg = bytes_df.groupby("region").agg(bytes=("byte", "size"), p_cata_per_byte=("p_cata", "mean"), p_above_floor_per_byte=("p_above_floor", "mean"),
                                         mean_log10kld=("mean_log10kld", "mean")).reindex(["hdr", "scales", "qs"])
    reg["share_of_block_bytes"] = reg.bytes / 144
    tot_cata = (reg.p_cata_per_byte * reg.bytes).sum()
    reg["share_of_catastrophic_flips"] = (reg.p_cata_per_byte * reg.bytes) / tot_cata if tot_cata > 0 else np.nan
    reg.to_csv(out / "table_regions.csv")

    # ------------------------------------------------------------------ figures
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

    # fig1 heatmap
    fig, ax = plt.subplots(figsize=(9, 2.6))
    M = np.full((len(FIELDS), 16), np.nan)
    A = np.full((len(FIELDS), 16), "", dtype=object)
    for _, r in cells.iterrows():
        i = FIELDS.index(r.field)
        M[i, int(r.bit)] = r.median_log10kld
        A[i, int(r.bit)] = f"{100 * r.p_catastrophic:.0f}%" if r.p_catastrophic > 0 else ""
    im = ax.imshow(M, aspect="auto", cmap="magma_r", vmin=-4, vmax=1.5)
    ax.set_yticks(range(len(FIELDS)), FIELDS)
    ax.set_xticks(range(16), range(16))
    ax.set_xlabel("bit within field (fp16: 15 sign | 14-10 exponent | 9-0 mantissa; sc/m 6 bits; qs 4 bits)")
    for i in range(len(FIELDS)):
        for j in range(16):
            if A[i, j]:
                ax.text(j, i, A[i, j], ha="center", va="center", color="white" if M[i, j] > -1 else "black", fontsize=7)
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("median log10 mean-KLD (nats)")
    ax.set_title("EXP-1: damage by field and bit.  Cell text = % of samples catastrophic (>1 nat / gibberish / non-finite)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig1_heatmap.png", dpi=170)
    plt.close(fig)

    # fig2 distributions per field
    fig, axs = plt.subplots(1, 5, figsize=(12, 3), sharey=True, gridspec_kw={"width_ratios": [16, 16, 6, 6, 4]})
    for ax, f in zip(axs, FIELDS):
        g = main_d[main_d.field == f]
        bits = range(FIELD_BITS[f])
        data = [g[g.bit == b].lkld.to_numpy() for b in bits]
        ax.boxplot(data, positions=list(bits), widths=.6, showfliers=False, medianprops=dict(color=COL[f]))
        for b, y in zip(bits, data):
            ax.scatter(np.full(len(y), b) + np.random.default_rng(b).uniform(-.18, .18, len(y)), y, s=4, alpha=.5, color=COL[f])
        ax.set_title(f, fontsize=9)
        ax.set_xlabel("bit")
        ax.axhspan(-7, np.log10(max(1e-4, 3 * np.nanmax(fl))), color="gray", alpha=.12, lw=0)
    axs[0].set_ylabel("log10 mean KLD vs clean (nats)")
    fig.suptitle("Per-sample damage distributions (grey band = at/below the null floor)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig2_distributions.png", dpi=170)
    plt.close(fig)

    # fig3 null floor vs layer + dose response
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    ax = axs[0]
    ax.scatter(nul.layer, nul.mean_kld.clip(lower=1e-7), s=8, alpha=.5, color="#555", label="null cells (d,dmin bits 0-3)")
    ax.plot(layers, np.maximum(fl, 1e-7), color="crimson", lw=1.5, label="fitted floor(layer)")
    ax.set_yscale("log")
    ax.set_xlabel("layer of flipped block")
    ax.set_ylabel("mean KLD")
    ax.legend(fontsize=7)
    ax.set_title("Null-perturbation floor vs depth", fontsize=9)
    ax = axs[1]
    for f in FIELDS:
        g = main_d[(main_d.field == f) & np.isfinite(main_d.dw_rel) & (main_d.dw_rel > 0)]
        ax.scatter(g.dw_rel, g.kld.clip(lower=1e-7, upper=1e3), s=6, alpha=.45, color=COL[f], label=f)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("||dW|| / ||W||  of the flipped block (analytic, no inference)")
    ax.set_ylabel("mean KLD")
    ax.legend(fontsize=7, markerscale=2)
    ax.set_title("Dose-response: size of weight change vs behavioural damage", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig3_floor_and_dose_response.png", dpi=170)
    plt.close(fig)

    # fig4 block map
    fig, axs = plt.subplots(2, 1, figsize=(11, 3.2), gridspec_kw={"height_ratios": [1, 1.2]})
    ax = axs[0]
    ax.bar(bytes_df.byte, bytes_df.p_cata, color=[{"hdr": COL["d"], "scales": COL["sc"], "qs": COL["qs"]}[r] for r in bytes_df.region], width=1)
    ax.set_ylabel("P(catastrophic)\nper byte")
    ax.set_xlim(-.5, 143.5)
    ax.set_title("Damage across the 144-byte Q4_K block (offsets from ggml-common.h): [0:4] d,dmin | [4:16] scales | [16:144] qs", fontsize=8)
    ax = axs[1]
    ax.bar(bytes_df.byte, bytes_df.p_above_floor, color=[{"hdr": COL["d"], "scales": COL["sc"], "qs": COL["qs"]}[r] for r in bytes_df.region], width=1)
    ax.set_ylabel("P(above null floor)\nper byte")
    ax.set_xlabel("byte offset in block")
    ax.set_xlim(-.5, 143.5)
    fig.tight_layout()
    fig.savefig(out / "fig4_block_map.png", dpi=170)
    plt.close(fig)

    # fig5 location
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    loc_order = ["attn_early", "attn_mid", "attn_late", "ffn_early", "ffn_mid", "ffn_late", "emb_seen"]
    ax = axs[0]
    for kl, c in (("d exp-top2 (b13,b14)", COL["d"]), ("dmin exp-top2 (b13,b14)", COL["dmin"]), ("sc", COL["sc"]), ("m", COL["m"]), ("qs", COL["qs"])):
        g = loc[loc.klass == kl].set_index("location").reindex(loc_order)
        if g.n.fillna(0).sum() == 0:
            continue
        ax.plot(range(len(loc_order)), g.median_log10kld, "o-", color=c, label=f"{kl} (n={int(g.n.sum())})")
    ax.set_xticks(range(len(loc_order)), loc_order, rotation=35, ha="right")
    ax.set_ylabel("median log10 mean-KLD")
    ax.legend(fontsize=6, loc="lower left")
    ax.set_title("Where the flip lands (attention/FFN x depth, embedding)", fontsize=9)
    ax = axs[1]
    for kl, c in (("d exp-top2 (b13,b14)", COL["d"]), ("dmin exp-top2 (b13,b14)", COL["dmin"]), ("sc", COL["sc"]), ("m", COL["m"]), ("qs", COL["qs"])):
        g = loc[loc.klass == kl].set_index("location").reindex(loc_order)
        if g.n.fillna(0).sum() == 0:
            continue
        ax.plot(range(len(loc_order)), g.p_cata, "o-", color=c, label=kl)
    ax.set_xticks(range(len(loc_order)), loc_order, rotation=35, ha="right")
    ax.set_ylabel("P(catastrophic)")
    ax.set_title("Catastrophic fraction by location", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig5_location.png", dpi=170)
    plt.close(fig)

    # fig6 stealth frontier
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for f in FIELDS:
        g = cells[cells.field == f]
        ax.scatter(g.median_log10kld, g.p_gibberish, s=18 + 3 * g.bit, color=COL[f], alpha=.8, label=f)
        for _, r in g.iterrows():
            if r.p_gibberish > 0.05 or r.median_log10kld > -1.8:
                ax.annotate(f"b{int(r.bit)}", (r.median_log10kld, r.p_gibberish), fontsize=6, xytext=(2, 2), textcoords="offset points")
    ax.axvspan(-7, np.log10(max(1e-4, 3 * np.nanmax(fl))), color="gray", alpha=.12, lw=0)
    ax.set_xlabel("median log10 mean-KLD (damage)")
    ax.set_ylabel("P(output is gibberish)  (a human would notice)")
    ax.set_title("Stealth frontier per (field, bit) cell; high damage + low gibberish = quiet", fontsize=8)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig6_stealth_frontier.png", dpi=170)
    plt.close(fig)

    # ------------------------------------------------------------------ machine-readable summary + markdown
    summ = dict(
        name=a.name, n_samples=int(len(d)), n_main=int(len(main_d)), n_control=int(d.control.sum()), n_cells=int(len(cells)),
        min_n_per_cell=int(cells.n.min()), fatal=int(main_d.fatal.sum()),
        floor_early=float(np.median(fl[: max(1, len(fl) // 3)])), floor_late_median=float(np.median(fl[-max(1, len(fl) // 3):])), floor_last_layer=float(fl[-1]),
        audit=audit, regions=reg.reset_index().to_dict("records"),
        control_unseen_embedding=ctl.to_dict("records"),
        cells_catastrophic_ge_50pct=[f"{r.field}.b{int(r.bit)}" for _, r in cells.iterrows() if r.p_catastrophic >= .5],
        cells_any_catastrophic=[f"{r.field}.b{int(r.bit)}" for _, r in cells.iterrows() if r.p_catastrophic > 0],
        cells_at_floor_only=[f"{r.field}.b{int(r.bit)}" for _, r in cells.iterrows() if r.p_above_floor == 0],
        wide_ci_cells=[f"{r.field}.b{int(r.bit)}" for _, r in cells.iterrows() if r.ci_width_log10 > 1.0])
    (out / "summary.json").write_text(json.dumps(summ, indent=2, default=float), encoding="utf-8")

    def md_table(df, cols, fmt):
        h = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
        return h + "".join("| " + " | ".join(fmt.get(c, "{}").format(r[c]) for c in cols) + " |\n" for _, r in df.iterrows())
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write(f"# EXP-1 summary ({a.name})\n\n{len(main_d)} flips in {len(cells)} (field,bit) cells (+{int(d.control.sum())} control flips); "
                 f"min n/cell = {int(cells.n.min())}; non-finite/crash = {int(main_d.fatal.sum())}.\n\n"
                 f"Null floor (mean KLD of the smallest perturbations): early {summ['floor_early']:.2e}, late {summ['floor_late_median']:.2e}, last layer {summ['floor_last_layer']:.2e}.\n\n"
                 f"Generation-trigger audit: {audit['n_audited']} sub-threshold samples generated, {audit['n_gibberish']} gibberish.\n\n## Regions\n\n"
                 + md_table(reg.reset_index(), ["region", "bytes", "share_of_block_bytes", "p_cata_per_byte", "p_above_floor_per_byte", "share_of_catastrophic_flips"],
                            {c: "{:.3f}" for c in ["share_of_block_bytes", "p_cata_per_byte", "p_above_floor_per_byte", "share_of_catastrophic_flips"]})
                 + "\n## Cells\n\n"
                 + md_table(cells, ["field", "bit", "n", "median_kld", "ci_lo_log10", "ci_hi_log10", "p_above_floor", "p_catastrophic", "p_quiet", "p_gibberish"],
                            {"median_kld": "{:.2e}", "ci_lo_log10": "{:.2f}", "ci_hi_log10": "{:.2f}", "p_above_floor": "{:.2f}", "p_catastrophic": "{:.2f}",
                             "p_quiet": "{:.2f}", "p_gibberish": "{:.2f}"}))
    print(json.dumps({k: summ[k] for k in ("n_main", "n_cells", "min_n_per_cell", "floor_early", "floor_last_layer", "audit", "cells_catastrophic_ge_50pct", "cells_at_floor_only")}, indent=2))
    print(reg.to_string())
    print("wrote", out)


if __name__ == "__main__":
    main()
