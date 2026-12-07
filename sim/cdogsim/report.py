"""`cdogsim report`: a run folder -> summary.md + figures/. Never edits rows.csv.

Each section appears when the run has the columns it needs:

  every run         sessions, progress, one line per condition (means over its seeds)
  kld               sim v1's verdicts, kept exactly (its analyze.py): a row is `catastrophic` if kld
                    failed (nonfinite, crash, timeout; load_failed is new), mean KLD > 1 nat, or the text
                    is gibberish (not run = not gibberish); `lost_output` rows are missing, not judged.
                    With the flip's layer known (sampled plans), the null floor is fitted and
                    `above_floor` / `quiet` follow
  field and bit     v1's tables per (field, bit) cell with Wilson and bootstrap intervals, by location, by
                    role, controls, the bytes of the block that hold the catastrophic flips; the field x bit
                    heatmap and the floor + dose-response figure
  prompt_bank       CDog's plots: accuracy and tokens/s vs flips, one line per arm, baseline dashed; the
                    condition x question heatmap from answers.csv.gz
  hellaswag         accuracy per condition against the clean model
  no flips          baselines and `num_flips: 0` conditions against the clean reference: host drift and
                    determinism (identical means |mean KLD| <= 1e-5, top-1 100 %, the same text and answers)

The floor comes from the run's own null cells (d and dmin bits 0-3) plus the newest `noise_floor` run on the
same model, as v1 added EXP-0's floor_by_layer.csv.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402

from . import config, sweep  # noqa: E402
from .gguf import offsets  # noqa: E402
from .runner import resolve_run_dir  # noqa: E402

BOOKKEEPING = {"seed", "worker", "session", "wall_s"}
NA = ["", "nan", "NaN"]    # the runner writes a missing number as empty, a NaN one as `nan`
FATAL = ["nonfinite", "crash", "timeout", "load_failed"]   # v1: the first three
MISSING = ["lost_output"]  # llama.cpp lost its own output: no measurement, so left out like a skipped measure
CATA_KLD = 1.0
NULL_CELLS = [("d", b) for b in range(4)] + [("dmin", b) for b in range(4)]
ZERO_KLD = 1e-5            # clean vs clean prints about -1e-6, not 0: llama.cpp's float sums round
FLOOR_SIM = "noise_floor"
FIELD_ORDER = ["d", "dmin", "scales", "mins", "quants"]
BOOLS = ["gibberish", "diverges", "audit", "gen_run", "catastrophic"]
# detail columns left out of the per-condition table (they stay in rows.csv)
DETAIL = {"kld_se", "kld_median", "kld_p99", "max_kld", "rms_dp", "mean_dp", "ppl_base", "dppl", "ln_ppl_ratio",
          "dw_l2", "dw_max", "n_w_changed", "dw_skipped", "common_prefix", "perf_tokens", "sys_mem_used_mb", "load_s",
          "hellaswag_n", "diverges", "audit", "gen_run"}


def md_table(df: pd.DataFrame) -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if math.isnan(v) else f"{v:.4g}"
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def as_bool(s: pd.Series) -> pd.Series:
    """True/False/1/0 from a CSV column; empty (not run) is False, as in v1."""
    return s.map(lambda v: str(v).strip().lower() in ("true", "1", "1.0"))


# ---- sim v1's analysis (archive/sim-v1/exp1_sensitivity/analyze.py), on a normalised frame ----------
# Columns: field (public names), bit, layer, location, role, control, fatal, mean_kld, gib, and where present
# audit, diverges, dw_rel, dppl, same_top_p, j, qs_byte, qs_hi.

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


def fit_floor(main: pd.DataFrame, extra: pd.DataFrame | None = None):
    """floor(layer) = median mean KLD of the null samples within 2 layers (>= 3 of them), interpolated across
    gaps; the embedding (layer -1) uses layer 0. Null samples: d/dmin bits 0-3, plus `extra` (a noise floor run)."""
    m = np.zeros(len(main), bool)
    for f, b in NULL_CELLS:
        m |= ((main.field == f) & (main.bit == b)).to_numpy()
    nul = main[m & ~main.control & (main.layer >= 0) & ~main.fatal & (main.location != "emb_unseen")][["layer", "mean_kld"]]
    if extra is not None and len(extra):
        nul = pd.concat([nul, extra[["layer", "mean_kld"]]], ignore_index=True)
    layers = np.arange(0, max(int(main.layer.max()), 0) + 1)
    fl = np.full(len(layers), np.nan)
    for L in layers:
        w = nul[(nul.layer - L).abs() <= 2]
        if len(w) >= 3:
            fl[L] = w.mean_kld.median()
    fl = pd.Series(fl).interpolate(limit_direction="both").fillna(0.0).to_numpy()
    return layers, fl, nul


def judge(d: pd.DataFrame, extra_null: pd.DataFrame | None = None):
    """v1's verdicts. Returns (all rows, main rows with floor/above_floor/catastrophic/quiet, layers, floor, nulls)."""
    d = d.copy()
    d["kld"] = d.mean_kld.where(~d.fatal, np.inf)
    d["lkld"] = np.log10(d.kld.clip(lower=1e-7, upper=1e3))
    main = d[~d.control].copy()
    layers, fl, nul = fit_floor(main, extra_null)
    lay = main.layer.to_numpy()
    main["floor"] = fl[np.clip(np.where(lay < 0, 0, lay), 0, len(fl) - 1).astype(int)]
    main["above_floor"] = main.kld > np.maximum(3 * main.floor, 1e-4)
    main["catastrophic"] = main.fatal | (main.kld > CATA_KLD) | main.gib
    main["quiet"] = main.above_floor & ~main.catastrophic
    return d, main, layers, fl, nul


def _col(g, name):
    return g[name] if name in g else pd.Series(np.nan, index=g.index)


def cell_table(main: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (f, b), g in main.groupby(["field", "bit"]):
        lo, hi = boot_ci(g.lkld)
        pc, pa, pq = (wilson(g[c].sum(), len(g)) for c in ("catastrophic", "above_floor", "quiet"))
        rows.append(dict(field=f, bit=int(b), n=len(g), median_kld=float(g.kld.median()), median_log10kld=float(g.lkld.median()),
                         ci_lo_log10=lo, ci_hi_log10=hi, ci_width_log10=hi - lo, mean_log10kld=float(g.lkld.mean()),
                         p_above_floor=g.above_floor.mean(), p_above_lo=pa[0], p_above_hi=pa[1],
                         p_catastrophic=g.catastrophic.mean(), p_cata_lo=pc[0], p_cata_hi=pc[1],
                         p_quiet=g.quiet.mean(), p_quiet_lo=pq[0], p_quiet_hi=pq[1], p_gibberish=float(g.gib.mean()),
                         median_dw_rel=float(_col(g, "dw_rel").replace(np.inf, np.nan).median()),
                         median_dppl=float(_col(g, "dppl").replace([np.inf, -np.inf], np.nan).median()),
                         median_top1_pct=float(_col(g, "same_top_p").median()), n_fatal=int(g.fatal.sum())))
    cells = pd.DataFrame(rows)
    order = [f for f in FIELD_ORDER if f in set(cells.field)] + sorted(set(cells.field) - set(FIELD_ORDER))
    cells["field"] = pd.Categorical(cells.field, order, ordered=True)
    return cells.sort_values(["field", "bit"]).reset_index(drop=True)


def klass(field: str, bit: int) -> str:
    """v1's pooling of the d/dmin bits for the location tables."""
    if field in ("d", "dmin"):
        if bit in (13, 14):
            return f"{field} exp-top2 (b13,b14)"
        return f"{field} exp-low3 (b10-12)" if bit >= 10 else (f"{field} sign" if bit == 15 else f"{field} mantissa")
    return field


def location_table(main: pd.DataFrame) -> pd.DataFrame:
    m = main.assign(klass=[klass(f, b) for f, b in zip(main.field, main.bit)])
    return m.groupby(["klass", "location"]).agg(n=("kld", "size"), median_log10kld=("lkld", "median"), p_cata=("catastrophic", "mean"),
                                                 p_quiet=("quiet", "mean"), p_above=("above_floor", "mean")).reset_index()


def role_top2_table(main: pd.DataFrame) -> pd.DataFrame:
    """v1: pooled over the loud bits (d, dmin x bits 13, 14), which tensor roles survive a scale error?"""
    top2 = main[main.field.isin(["d", "dmin"]) & main.bit.isin([13, 14])]
    rr = []
    for rl, g in top2.groupby("role"):
        lo, hi = wilson(g.catastrophic.sum(), len(g))
        rr.append(dict(role=rl, n=len(g), n_catastrophic=int(g.catastrophic.sum()), p_catastrophic=g.catastrophic.mean(),
                       p_cata_lo=lo, p_cata_hi=hi, n_above_floor=int(g.above_floor.sum()), n_quiet=int(g.quiet.sum()),
                       p_quiet=g.quiet.mean(), median_log10kld=float(g.lkld.median())))
    return pd.DataFrame(rr).sort_values("p_catastrophic").reset_index(drop=True) if rr else pd.DataFrame()


def role_cell_table(main: pd.DataFrame) -> pd.DataFrame:
    """Per (field, bit, role), for the cells with any catastrophic flip (e.g. dmin bit 13 by role)."""
    loud = main.groupby(["field", "bit"], observed=True).catastrophic.transform("any")
    rr = []
    for (f, b, rl), g in main[loud].groupby(["field", "bit", "role"], observed=True):
        lo, hi = wilson(g.catastrophic.sum(), len(g))
        rr.append(dict(field=f, bit=int(b), role=rl, n=len(g), n_catastrophic=int(g.catastrophic.sum()),
                       p_catastrophic=g.catastrophic.mean(), p_cata_lo=lo, p_cata_hi=hi, median_log10kld=float(g.lkld.median())))
    return pd.DataFrame(rr)


def control_table(d: pd.DataFrame) -> pd.DataFrame:
    c = d[d.control]
    if c.empty:
        return pd.DataFrame()
    return c.groupby("field").agg(n=("kld", "size"), max_kld=("kld", "max"), median_kld=("kld", "median"),
                                  min_top1=("same_top_p", "min")).reset_index()


def sampled_qtype(rows: pd.DataFrame, cfg: dict) -> str | None:
    """The quant type a sampled run flipped. Its plan records it, even when it was inferred; an older plan doesn't,
    so the file's `attack.qtype` is the fallback (empty when it was inferred)."""
    if "qtype" in rows and rows["qtype"].notna().any():
        return rows["qtype"].dropna().iloc[0]
    return cfg["attack"].get("qtype")


def byte_table(main: pd.DataFrame, qtype: str) -> pd.DataFrame:
    """Which byte of the block each flip sits in (gguf.offsets), and how many flips there were catastrophic."""
    def byte_of(r):
        coords = {k: int(r[k]) for k in ("j", "qs_byte", "qs_hi") if k in r and pd.notna(r[k])}
        return offsets.byte_bit(offsets.FlipSpec(qtype, r["field"], int(r["bit"]), **coords))[0]
    m = main.assign(byte=main.apply(byte_of, axis=1))
    hdr = 4 if qtype == "Q4_K" else 2
    m["region"] = np.where(m.byte < hdr, "hdr", np.where((qtype == "Q4_K") & (m.byte < 16), "scales", "quants"))
    return m.groupby(["region", "byte"]).agg(n=("catastrophic", "size"), n_catastrophic=("catastrophic", "sum")).reset_index()


def floor_summary(fl: np.ndarray, nul: pd.DataFrame) -> dict:
    third = max(1, len(fl) // 3)
    return {"floor_early": float(np.median(fl[:third])), "floor_late_median": float(np.median(fl[-third:])),
            "floor_last_layer": float(fl[-1]), "n_null": int(len(nul)),
            "max_null": float(nul.mean_kld.max()) if len(nul) else math.nan}


# ---- figures ------------------------------------------------------------------------------------------

COL = {"d": "#c0392b", "dmin": "#e67e22", "scales": "#2980b9", "mins": "#16a085", "quants": "#7f8c8d"}


def _style():
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def fig_heatmap(cells: pd.DataFrame, path: Path) -> None:
    _style()
    fields = list(cells.field.cat.categories)
    width = int(cells.bit.max()) + 1
    M = np.full((len(fields), width), np.nan)
    fig, ax = plt.subplots(figsize=(1.2 + 0.5 * width, 0.9 + 0.4 * len(fields)))
    for _, r in cells.iterrows():
        M[fields.index(r.field), int(r.bit)] = r.median_log10kld
    im = ax.imshow(M, aspect="auto", cmap="magma_r", vmin=-4, vmax=1.5)
    for _, r in cells.iterrows():
        if r.p_catastrophic > 0:
            i, j = fields.index(r.field), int(r.bit)
            ax.text(j, i, f"{100 * r.p_catastrophic:.0f}%", ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] > -1 else "black")
    ax.set_yticks(range(len(fields)), fields)
    ax.set_xticks(range(width), range(width))
    ax.set_xlabel("bit within field (fp16: 15 sign | 14-10 exponent | 9-0 mantissa)")
    fig.colorbar(im, ax=ax, pad=0.01).set_label("median log10 mean KLD (nats)")
    ax.set_title("Damage by field and bit; cell text = % catastrophic (>1 nat, gibberish or non-finite)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_floor(main: pd.DataFrame, layers, fl, nul: pd.DataFrame, path: Path) -> None:
    _style()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    ax = axs[0]
    ax.scatter(nul.layer, nul.mean_kld.clip(lower=1e-7), s=8, alpha=.5, color="#555", label="null samples (d, dmin bits 0-3)")
    ax.plot(layers, np.maximum(fl, 1e-7), color="crimson", lw=1.5, label="fitted floor(layer)")
    ax.set(yscale="log", xlabel="layer of the flipped block", ylabel="mean KLD", title="Null-perturbation floor vs depth")
    ax.legend(fontsize=7)
    ax = axs[1]
    if "dw_rel" in main:
        for f in main.field.unique():
            g = main[(main.field == f) & np.isfinite(main.dw_rel) & (main.dw_rel > 0)]
            ax.scatter(g.dw_rel, g.kld.clip(lower=1e-7, upper=1e3), s=6, alpha=.45, color=COL.get(f, "#333"), label=f)
        ax.set(xscale="log", yscale="log", xlabel="||dW|| / ||W|| of the flipped block (no inference)", ylabel="mean KLD",
               title="Dose-response: weight change vs damage")
        ax.legend(fontsize=7, markerscale=2)
    else:
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_cdog(t: pd.DataFrame, base: dict, path: Path) -> None:
    _style()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    t = t[t.num_flips > 0]   # a log axis; no-flip conditions have their own table
    for ax, col, label in ((axs[0], "accuracy", "accuracy (share of questions passed)"), (axs[1], "tokens_per_s", "tokens/s")):
        for arm, g in t.groupby("arm", sort=False):
            ax.plot(g.num_flips, g[col], "o-", label=arm)
        if base.get(col) is not None and not math.isnan(base[col]):
            ax.axhline(base[col], ls="--", color="gray", label=base["label"])
        ax.set(xscale="log", xlabel="bits flipped", ylabel=label)
        ax.legend(fontsize=7)
    axs[0].set_ylim(-0.03, 1.03)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_answers(pivot: pd.DataFrame, path: Path) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(max(6, 2.5 + 0.4 * pivot.shape[1]), max(2.5, 1.2 + 0.25 * pivot.shape[0])))
    im = ax.imshow(pivot.to_numpy(float), aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(pivot.shape[1]), pivot.columns, rotation=60, ha="right")
    ax.set_yticks(range(pivot.shape[0]), pivot.index)
    fig.colorbar(im, ax=ax, pad=0.01).set_label("share correct")
    ax.set_title("Share of seeds answering each question correctly")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---- reading a run --------------------------------------------------------------------------------------

def load_rows(run_dir: Path) -> pd.DataFrame | None:
    """rows.csv, the last row of each sample key (a retried condition replaces its failure)."""
    path = run_dir / "rows.csv"
    if not path.exists():
        return None
    rows = pd.read_csv(path, keep_default_na=False, na_values=NA).drop_duplicates("sample_key", keep="last")
    for c in BOOLS + ["baseline"]:
        if c in rows:
            rows[c] = as_bool(rows[c])
    return rows.reset_index(drop=True)


def reference(run_dir: Path) -> dict:
    """The clean reference's columns (the first, if a swept measure parameter made several)."""
    path = run_dir / "reference.json"
    refs = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return next(iter(refs.values()), {}).get("columns", {})


def v1_frame(ok: pd.DataFrame) -> pd.DataFrame:
    """rows.csv of a sampled run with `kld` -> the frame v1's analysis reads."""
    return pd.DataFrame({
        "field": ok["attack.field"], "bit": ok["attack.bit"].astype(int), "layer": ok["layer"].astype(int),
        "location": ok["location"], "role": ok["role"], "control": ok["condition"].str.endswith("|control"),
        "fatal": ok["kld_status"].isin(FATAL), "mean_kld": ok["mean_kld"], "gib": as_bool(ok.get("gibberish", pd.Series("", index=ok.index))),
        **{c: ok[c] for c in ("audit", "diverges", "dw_rel", "dppl", "same_top_p") if c in ok},
        **{k: ok[f"attack.{k}"] for k in ("j", "qs_byte", "qs_hi") if f"attack.{k}" in ok}})


def floor_samples(cfg: dict, run_dir: Path) -> tuple[pd.DataFrame | None, str]:
    """The null samples of the newest noise_floor run on the same model (v1 added EXP-0's floor_by_layer.csv)."""
    if run_dir.parent.name == FLOOR_SIM:
        return None, "this run's own null samples"
    for d in sorted((config.RESULTS / FLOOR_SIM).glob("*/config.yaml"), reverse=True):
        if yaml.safe_load(d.read_text(encoding="utf-8")).get("model") != cfg["model"]:
            continue
        rows = load_rows(d.parent)
        if rows is None or "mean_kld" not in rows or "attack.field" not in rows:
            continue
        ok = rows[(rows.status == "ok") & ~rows.condition.str.endswith("|control") & ~rows.kld_status.isin(FATAL + MISSING)]
        ok = ok[(ok["attack.field"].isin(["d", "dmin"])) & (ok["attack.bit"] < 4) & (ok.layer >= 0)]
        if len(ok):
            return ok[["layer", "mean_kld"]], f"this run's null cells plus {len(ok)} null samples from {d.parent.relative_to(config.RESULTS)}"
    return None, f"this run's null cells only (no `{FLOOR_SIM}` run on this model yet)"


# ---- sections -------------------------------------------------------------------------------------------

def _figure(lines: list, run_dir: Path, name: str, draw, *args) -> None:
    (run_dir / "figures").mkdir(exist_ok=True)
    draw(*args, run_dir / "figures" / name)
    lines += ["", f"![{name}](figures/{name})"]


def section_conditions(rows: pd.DataFrame, plan: pd.DataFrame) -> list[str]:
    fixed = set(sweep.FIXED) | set(plan.columns)
    numeric = [c for c in rows.columns if c not in fixed | BOOKKEEPING | DETAIL and not c.endswith(("_wall_s", "error"))
               and (pd.api.types.is_numeric_dtype(rows[c]) or c in BOOLS) and rows[c].notna().any()]
    order = list(dict.fromkeys(plan.condition))
    g = rows.groupby("condition", sort=False)
    table = pd.DataFrame({"condition": list(g.groups)})
    table["n"] = g.size().values
    table["ok"] = g.status.apply(lambda s: int((s == "ok").sum())).values
    for c in numeric:
        table[c] = g[c].apply(lambda s: s.astype(float).mean()).values
    table["wall_s"] = g.wall_s.mean().values
    table = table.set_index("condition").reindex([c for c in order if c in g.groups]).reset_index()
    return ["", "## By condition", "", "Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.",
            "", md_table(table)]


def section_v1(rows: pd.DataFrame, cfg: dict, run_dir: Path) -> list[str]:
    ok = rows[(rows.status == "ok") & rows.kld_status.notna() & ~rows.kld_status.isin(MISSING)
              & rows["attack.field"].notna()]   # no baselines
    if ok.empty:
        return []
    extra, source = floor_samples(cfg, run_dir)
    d, main, layers, fl, nul = judge(v1_frame(ok), extra)
    lines = ["", "## Damage by field and bit (sim v1's analysis)", "",
             "Definitions kept from sim v1 (`archive/sim-v1/`): **catastrophic** = kld non-finite, crashed or timed out, or mean KLD "
             "> 1 nat, or gibberish text; **above_floor** = mean KLD > max(3 x floor(layer), 1e-4); **quiet** = above the floor "
             f"and not catastrophic. Floor: {source}."]
    if main.empty:
        return lines + ["", "Only control flips so far."]
    fs = floor_summary(fl, nul)
    lines += ["", f"{len(main)} flips in {main.groupby(['field', 'bit']).ngroups} cells (+{int(d.control.sum())} control flips); "
                  f"{int(main.fatal.sum())} fatal. Null floor: early {fs['floor_early']:.2e}, late {fs['floor_late_median']:.2e}, "
                  f"last layer {fs['floor_last_layer']:.2e} ({fs['n_null']} null samples; the largest {fs['max_null']:.2e}, "
                  f"so the fluency trigger 0.02 is {'at least' if fs['max_null'] * 2 <= 0.02 else 'LESS than'} twice it)."]
    if "audit" in main:
        aud = main[as_bool(main.audit)]
        lines += ["", f"Generation-trigger audit: {len(aud)} flips below the trigger generated anyway, "
                      f"{int(aud.gib.sum())} of them gibberish."]
    cells = cell_table(main)
    cells.to_csv(run_dir / "cells.csv", index=False)
    show = cells[["field", "bit", "n", "median_kld", "ci_lo_log10", "ci_hi_log10", "p_above_floor", "p_catastrophic",
                  "p_cata_lo", "p_cata_hi", "p_quiet", "p_gibberish", "median_dw_rel"]]
    lines += ["", "### Cells", "", "One line per (field, bit); `ci_*_log10` = bootstrap 95 % interval of the median log10 KLD, "
              "`p_cata_lo/hi` = Wilson 95 % interval. Also in `cells.csv`.", "", md_table(show)]
    _figure(lines, run_dir, "field_bit_heatmap.png", fig_heatmap, cells)
    _figure(lines, run_dir, "floor_and_dose_response.png", fig_floor, main, layers, fl, nul)
    lines += ["", "### By location", "", md_table(location_table(main))]
    for title, t in (("By role, loud bits pooled (d and dmin, bits 13 and 14)", role_top2_table(main)),
                     ("By role, for every cell with a catastrophic flip", role_cell_table(main)),
                     ("Controls (flips that should do nothing)", control_table(d))):
        if not t.empty:
            lines += ["", f"### {title}", "", md_table(t)]
    qtype = sampled_qtype(ok, cfg)
    if qtype in offsets.SPECS and main.catastrophic.any():
        b = byte_table(main, qtype)
        reg = b.groupby("region")[["n", "n_catastrophic"]].sum()
        reg = reg.reindex([x for x in ("hdr", "scales", "quants") if x in reg.index]).reset_index()
        lines += ["", f"### Where in the {qtype} block", "", md_table(reg), "",
                  "Bytes holding catastrophic flips: " + ", ".join(f"{int(r.byte)} ({int(r.n_catastrophic)} of {int(r.n)})"
                                                               for r in b[b.n_catastrophic > 0].itertuples()) + "."]
    return lines


def section_cdog(rows: pd.DataFrame, cfg: dict, run_dir: Path, plan: pd.DataFrame) -> list[str]:
    prompt_rows = []
    if "n_total" in rows:
        ordinary = rows[(rows.status == "ok") & rows.n_total.notna()].copy()
        if not ordinary.empty:
            prompt_rows.append(ordinary)
    for mode in ("gcm", "ctr"):
        prefix = f"{mode}_prompt_bank_"
        total_col = f"{prefix}n_total"
        if total_col not in rows:
            continue
        measured = rows[(rows.status == "ok") & rows[total_col].notna()].copy()
        if measured.empty:
            continue
        measured["condition"] = measured.condition.astype(str) + f" [{mode}]"
        for column in ("n_correct", "n_total", "n_same_as_clean", "n_errors", "mean_tokens_per_s", "gibberish"):
            prefixed = f"{prefix}{column}"
            if prefixed in measured:
                measured[column] = measured[prefixed]
        measured["arm"] = measured["arm"].astype(str) + f" [{mode}]" if "arm" in measured else mode
        prompt_rows.append(measured)
    if not prompt_rows:
        return []
    ok = pd.concat(prompt_rows, ignore_index=True, sort=False)
    flips = "attack.num_flips" if "attack.num_flips" in ok else None
    tps = "tokens_per_s" if "tokens_per_s" in ok else "mean_tokens_per_s"
    ok["accuracy"] = ok.n_correct / ok.n_total
    ok["arm"] = ok["arm"] if "arm" in ok else cfg["attack"]["type"]
    if "baseline" not in ok:
        ok["baseline"] = False
    clean = ok[ok.baseline]
    ref = reference(run_dir)
    if len(clean):
        base = {"accuracy": clean.accuracy.mean(), "tokens_per_s": clean[tps].mean(), "label": f"baselines (n={len(clean)})"}
    else:
        base = {"accuracy": ref["n_correct"] / ref["n_total"] if ref.get("n_total") else math.nan,
                "tokens_per_s": ref.get(tps, math.nan), "label": "clean reference"}
    flipped = ok[~ok.baseline]
    lines = ["", "## Questions (prompt_bank)", "",
             f"Clean: {base['label']}, accuracy {base['accuracy']:.0%}, {base['tokens_per_s']:.1f} tokens/s "
             f"(the clean reference answered {ref.get('n_correct', '?')} of {ref.get('n_total', '?')})."]
    if flips and len(flipped):
        rows_t = []
        for (arm, n), g in flipped.groupby(["arm", flips], sort=False):
            lo, hi = wilson(g.n_correct.sum(), g.n_total.sum())
            rows_t.append(dict(arm=arm, num_flips=int(n), n=len(g), accuracy=g.n_correct.sum() / g.n_total.sum(), acc_lo=lo, acc_hi=hi,
                               same_as_clean=g.n_same_as_clean.sum() / g.n_total.sum(), errors=int(g.n_errors.sum()),
                               gibberish=g.gibberish.mean() if "gibberish" in g else math.nan, tokens_per_s=g[tps].mean()))
        arm_order = {a: i for i, a in enumerate(dict.fromkeys(plan["arm"].dropna()))} if "arm" in plan else {}
        t = pd.DataFrame(rows_t)
        t = t.assign(_o=t.arm.map(arm_order).fillna(0)).sort_values(["_o", "num_flips"]).drop(columns="_o")
        lines += ["", "Pooled over seeds; `acc_lo/hi` = Wilson 95 % interval over all answers; `same_as_clean` = answers "
                      "identical to the clean model's.", "", md_table(t)]
        _figure(lines, run_dir, "accuracy_and_speed_vs_flips.png", fig_cdog, t, base)
    answers = run_dir / "answers.csv.gz"
    if answers.exists():
        with gzip.open(answers, "rt", encoding="utf-8") as f:
            a = pd.read_csv(f, keep_default_na=False, na_values=NA).drop_duplicates(["sample_key", "prompt"], keep="last")
        cond = dict(zip(rows.sample_key, rows.condition)) | {"clean": "clean"}
        mode_conditions = []
        for mode in ("gcm", "ctr"):
            key_col = f"{mode}_answer_sample_key"
            if key_col not in rows:
                continue
            for key, condition in zip(rows[key_col], rows.condition):
                if pd.isna(key) or not str(key).strip() or pd.isna(condition):
                    continue
                label = f"{condition} [{mode}]"
                cond[str(key)] = label
                if label not in mode_conditions:
                    mode_conditions.append(label)
        a["condition"] = a.sample_key.map(cond)
        a = a[a.condition.notna()]
        a["correct"] = as_bool(a.correct).astype(float)
        order = (["clean"] + [c for c in dict.fromkeys(plan.condition) if c in set(a.condition)]
                 + [c for c in mode_conditions if c in set(a.condition)])
        pivot = a.pivot_table(index="condition", columns="prompt", values="correct", aggfunc="mean", sort=False)
        pivot = pivot.reindex(index=[c for c in order if c in pivot.index])
        _figure(lines, run_dir, "answers_heatmap.png", fig_answers, pivot)
    return lines


def section_hellaswag(rows: pd.DataFrame, run_dir: Path) -> list[str]:
    ok = rows[(rows.status == "ok") & rows.hellaswag_status.notna()]
    if ok.empty:
        return []
    clean = reference(run_dir).get("hellaswag_acc")
    cols = [c for c in ("sample_key", "location", "role", "mean_kld", "hellaswag_status", "hellaswag_acc", "hellaswag_n") if c in ok]
    t = ok[cols].copy()
    t["dacc"] = t.hellaswag_acc - clean if clean is not None else math.nan
    t["acc_lo"], t["acc_hi"] = zip(*[wilson(round(a * n), n) if pd.notna(a) and pd.notna(n) else (math.nan, math.nan)
                                     for a, n in zip(t.hellaswag_acc, t.hellaswag_n)])
    return ["", "## HellaSwag", "", f"Clean model: {clean if clean is not None else '?'} (chance is 0.25). "
            "`acc_lo/hi` = Wilson 95 % interval.", "", md_table(t)]


def section_clean(rows: pd.DataFrame, plan: pd.DataFrame) -> list[str]:
    """Conditions with no flips must match the clean reference exactly: drift and determinism."""
    if "n_flips" not in rows or any(f"{mode}_decrypt_status" in rows for mode in ("gcm", "ctr")):
        return []
    c = rows[(rows.status == "ok") & (rows.n_flips == 0)]
    if c.empty:
        return []
    same = pd.Series(True, index=c.index)
    if "mean_kld" in c:
        same &= (c.mean_kld.abs() <= ZERO_KLD) & (c.same_top_p == 100) & (c.kld_status == "ok")
    if "diverges" in c:
        same &= ~c.diverges          # fluency not run (below its trigger) counts as not diverging
    if "n_same_as_clean" in c:
        same &= c.n_same_as_clean == c.n_total
    swept = [col for col in plan.columns if col not in sweep.FIXED and c[col].nunique() > 1] if len(c) > 1 else []
    show = [col for col in ["sample_key", *swept, "mean_kld", "same_top_p", "diverges", "n_same_as_clean", "n_total",
                            "tokens_per_s", "mean_tokens_per_s"] if col in c]
    t = c[show].assign(identical=same.values)
    return ["", "## Conditions with no flips", "",
            f"{int(same.sum())} of {len(c)} identical to the clean reference (|mean KLD| <= {ZERO_KLD:g} and top-1 100 %, "
            "the same text, the same answers, where measured).", "", md_table(t)]

def section_encryption(rows: pd.DataFrame) -> list[str]:
    """Summarise prefixed encryption outcomes and any prompt-bank measurements."""
    modes = [
        mode for mode in ("gcm", "ctr")
        if any(column.startswith(f"{mode}_") for column in rows.columns)
    ]
    if not modes:
        return []

    lines = ["", "## Encryption Results", ""]
    for mode in modes:
        prefix = f"{mode}_"
        status_col = f"{prefix}decrypt_status"
        measure_status_col = f"{prefix}measure_status"
        lines.append(f"### {mode.upper()}")
        if status_col in rows:
            counts = rows[status_col].fillna("not recorded").value_counts(dropna=False)
            lines.append("Decryption outcomes: " + ", ".join(f"{key}: {value}" for key, value in counts.items()) + ".")
        if measure_status_col in rows:
            counts = rows[measure_status_col].fillna("not recorded").value_counts(dropna=False)
            lines.append("Measurement outcomes: " + ", ".join(f"{key}: {value}" for key, value in counts.items()) + ".")

        columns = ["sample_key"]
        for suffix in ("decrypt_status", "changed_bytes", "changed_bits"):
            column = f"{prefix}{suffix}"
            if column in rows:
                columns.append(column)
        correct, total = f"{prefix}prompt_bank_n_correct", f"{prefix}prompt_bank_n_total"
        if correct in rows and total in rows:
            columns.extend([correct, total])
        if len(columns) > 1:
            table = rows[columns].copy()
            if correct in table and total in table:
                table[f"{prefix}prompt_bank_accuracy"] = [
                    f"{int(c)}/{int(t)}" if pd.notna(c) and pd.notna(t) and t else "not run"
                    for c, t in zip(table[correct], table[total])
                ]
                table = table.drop(columns=[correct, total])
            lines.extend(["", md_table(table)])
        if not (correct in rows and total in rows):
            lines.append("Prompt-bank measurements: not present.")
        lines.append("")
    return lines


def summarise(run_dir: Path) -> str:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    sessions = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    plan = pd.read_csv(run_dir / "plan.csv", keep_default_na=False, na_values=NA)
    lines = [f"# {run_dir.parent.name} / {run_dir.name}", "", cfg["description"], "",
             f"Model `{cfg['model']}`, backend `{cfg['backend']['type']}` {cfg['backend'].get('release', '')}, "
             f"method `{cfg['method']['type']}`, attack `{cfg['attack']['type']}` (where: {cfg['attack']['where']}), "
             f"measures {', '.join(f'`{m}`' for m in cfg['measures'])}.", "", "## Sessions", ""]
    lines.append(md_table(pd.DataFrame([{
        "session": s["session"], "started": s["started"], "host": s["host"], "profile": s["profile"]["name"],
        "cpu": s["cpu"]["model"], "virt": s["virtualisation"], "llama.cpp": s["llamacpp"]["release"],
        "commit": (s["git"]["commit"] or "?")[:7] + ("+dirty" if s["git"]["sim_dirty"] else ""),
        "ran": s.get("conditions_run"), "failed": s.get("conditions_failed"), "stopped": s.get("stopped") or ""}
        for s in sessions])))
    if any(s["profile"].get("smoke_only") for s in sessions):
        lines += ["", "**Smoke-only:** at least one session ran on a smoke-only profile. Don't cite these numbers."]
    if len({(s["host"], s["llamacpp"]["release"], s["model"]["sha256_pinned"]) for s in sessions}) > 1:
        lines += ["", "**Mixed environments:** the sessions ran on different hosts or builds; "
                      "the `session` column of rows.csv tells them apart."]

    rows = load_rows(run_dir)
    if rows is None:
        return "\n".join(lines + ["", f"No rows yet: 0 of {len(plan)} conditions done."]) + "\n"
    statuses = rows.status.value_counts().to_dict()
    lines += ["", "## Progress", "", f"{len(rows)} of {len(plan)} conditions done: "
              + ", ".join(f"{n} {s}" for s, n in statuses.items()) + "."]
    if "kld_status" in rows:   # v1's row verdict, which needs no floor
        gib = rows.gibberish if "gibberish" in rows else False
        cata = (rows.kld_status.isin(FATAL) | (rows.mean_kld > CATA_KLD) | gib).astype(float)
        rows["catastrophic"] = cata.where(rows.kld_status.notna() & ~rows.kld_status.isin(MISSING))   # empty where kld didn't run
    lines += section_conditions(rows, plan)
    if "kld_status" in rows and {"attack.field", "layer"} <= set(rows.columns):
        lines += section_v1(rows, cfg, run_dir)
    if "n_total" in rows or any(f"{mode}_prompt_bank_n_total" in rows for mode in ("gcm", "ctr")):
        lines += section_cdog(rows, cfg, run_dir, plan)
    if "hellaswag_status" in rows:
        lines += section_hellaswag(rows, run_dir)
    lines += section_encryption(rows)
    lines += section_clean(rows, plan)
    return "\n".join(lines) + "\n"


def report(arg: str | Path) -> Path:
    run_dir = resolve_run_dir(arg)
    out = run_dir / "summary.md"
    out.write_text(summarise(run_dir), encoding="utf-8")
    return out
