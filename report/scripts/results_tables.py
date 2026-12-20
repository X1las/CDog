#!/usr/bin/env python3
"""Write the LaTeX tables of the SQ1/SQ2 results from the run folders they cite.

Run from anywhere, on Linux or WSL, with cdogsim's dependencies installed (pandas, scipy, PyYAML, matplotlib):

    python report/scripts/results_tables.py

It writes one file per table to report/sections/7. testing/tables/, which results_sq1_sq2.tex and
appendix_results.tex \\input. Each file holds a complete tabular (the longtable of the appendix holds its caption
too, as longtable requires); the captions of the other tables stay in the .tex files.

Every number is recomputed at full precision with cdogsim's own report code (sim/cdogsim/report.py of this
checkout, the code that wrote each run's summary.md), or read from the run's cells.csv, and rounded once:
  - KL divergences, in nats: 3 significant figures
  - log10 KL divergences and their intervals: 2 decimals
  - shares, accuracies and Wilson bounds: whole percentages; an accuracy difference: whole percentage points
  - anything else (tokens/s, perplexity, mean counts): as summary.md prints it, 4 significant figures
Halves round up (away from zero), on the decimal value Python prints for the float.
"""
from __future__ import annotations

import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "sim"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import cdogsim  # noqa: E402
from cdogsim import report as rp  # noqa: E402

if not Path(cdogsim.__file__).resolve().is_relative_to(REPO):
    sys.exit(f"cdogsim was imported from {cdogsim.__file__}, not from {REPO / 'sim'}")

RESULTS = REPO / "sim" / "results"
OUT = REPO / "report" / "sections" / "7. testing" / "tables"

RUNS = {
    "q4k_field": "q4k_field_sensitivity/2026-10-20_1848",
    "q4k_headline": "q4k_headline/2026-10-21_0944",
    "dmin_role": "dmin_b13_by_role/2026-10-21_1349",
    "rand_targeted": "random_vs_targeted/2026-10-21_1222",
    "noise_floor": "noise_floor/2026-10-20_1840",
    "determinism": "determinism/2026-10-20_1830",
    "hellaswag": "hellaswag_panel/2026-10-21_1700",
    "runtime": "runtime_before_after/2026-12-07_2054",   # the rerun after the live-method fix (ed0ce9a)
    "encryption": "encrypted_model/2026-11-07_1408",
}

MINUS = "$-$"


# ---- rounding --------------------------------------------------------------------------------------------

def _num(d: Decimal) -> str:
    if d == 0:
        return format(abs(d), "f")           # no "-0"
    s = format(d, "f")
    return MINUS + s[1:] if s.startswith("-") else s


def _check(x) -> float | None:
    x = float(x)
    return None if pd.isna(x) else x


def kld(x) -> str:
    """3 significant figures, as a plain decimal."""
    x = _check(x)
    if x is None:
        return ""
    if x == 0:
        return "0"
    d = Decimal(repr(x))
    r = d.quantize(Decimal(1).scaleb(d.adjusted() - 2), rounding=ROUND_HALF_UP)
    if r.adjusted() > d.adjusted():          # 9.996 -> 10.00: one digit too many
        r = r.quantize(Decimal(1).scaleb(r.adjusted() - 2), rounding=ROUND_HALF_UP)
    return _num(r)


def log10(x) -> str:
    """2 decimals."""
    x = _check(x)
    return "" if x is None else _num(Decimal(repr(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def pct(x) -> str:
    """A share as a whole percentage (or a difference of shares as whole percentage points)."""
    x = _check(x)
    return "" if x is None else _num((Decimal(repr(x)) * 100).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def g4(x) -> str:
    """As summary.md prints it."""
    x = _check(x)
    if x is None:
        return ""
    s = f"{x:.4g}"
    return "0" if float(s) == 0 else (MINUS + s[1:] if s.startswith("-") else s)


def ci(lo, hi, fmt) -> str:
    return f"[{fmt(lo)}, {fmt(hi)}]"


def tt(s) -> str:
    return r"\texttt{" + str(s).replace("_", r"\_").replace("#", r"\#") + "}"


def row(*cells) -> str:
    return "        " + " & ".join(str(c) for c in cells) + r" \\"


# ---- reading runs with cdogsim's report code ---------------------------------------------------------------

def run_dir(key: str) -> Path:
    return RESULTS / RUNS[key]


def judged(key: str):
    """section_v1's frames: (all rows, main rows with verdicts, layers, floor, null samples)."""
    d = run_dir(key)
    cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    rows = rp.load_rows(d)
    ok = rows[(rows.status == "ok") & rows.kld_status.notna() & ~rows.kld_status.isin(rp.MISSING)
              & rows["attack.field"].notna()]
    extra, _ = rp.floor_samples(cfg, d)
    return rp.judge(rp.v1_frame(ok), extra)


def cells(key: str) -> pd.DataFrame:
    return pd.read_csv(run_dir(key) / "cells.csv")


def load(key: str) -> pd.DataFrame:
    """rows.csv as summarise() reads it, with v1's row verdict `catastrophic` where kld ran."""
    rows = rp.load_rows(run_dir(key))
    if "kld_status" in rows:
        gib = rows.gibberish if "gibberish" in rows else False
        cata = (rows.kld_status.isin(rp.FATAL) | (rows.mean_kld > rp.CATA_KLD) | gib).astype(float)
        rows["catastrophic"] = cata.where(rows.kld_status.notna() & ~rows.kld_status.isin(rp.MISSING))
    return rows


def by_condition(key: str, columns: list[str]) -> pd.DataFrame:
    """section_conditions: means over seeds, per condition, in plan order; failed rows count in n."""
    d = run_dir(key)
    rows = load(key)
    plan = pd.read_csv(d / "plan.csv", keep_default_na=False, na_values=rp.NA)
    order = [c for c in dict.fromkeys(plan.condition) if c in set(rows.condition)]
    g = rows.groupby("condition", sort=False)
    t = pd.DataFrame({"n": g.size()})
    for c in columns:
        t[c] = g[c].apply(lambda s: s.astype(float).mean())
    return t.reindex(order)


# ---- tables ---------------------------------------------------------------------------------------------------

CELL_HEAD = [
    r"         &  &  &  &  & \multicolumn{4}{c}{share of the $n$ flips that are (\%)} \\",
    r"        \cmidrule(lr){6-9}",
    r"        field & bit & $n$ & \shortstack[c]{median\\KLD} & \shortstack[c]{95\,\% CI of median\\$\log_{10}$ KLD}"
    r" & \shortstack[c]{above the\\floor} & catastrophic & \shortstack[c]{Wilson 95\,\%\\interval} & quiet \\",
]


def cell_rows(c: pd.DataFrame, gap_between_fields: bool) -> list[str]:
    out, prev = [], None
    for r in c.itertuples():
        if gap_between_fields and prev is not None and r.field != prev:
            out.append(r"\addlinespace")
        prev = r.field
        out.append(row(tt(r.field), int(r.bit), int(r.n), kld(r.median_kld), ci(r.ci_lo_log10, r.ci_hi_log10, log10),
                       pct(r.p_above_floor), pct(r.p_catastrophic), ci(r.p_cata_lo, r.p_cata_hi, pct), pct(r.p_quiet)))
    return out


def q4k_field() -> str:
    head = "\n".join(CELL_HEAD)
    caption = (r"\caption{Damage of single flips in each (field, bit) cell of a Q4\_K block; Qwen2.5-1.5B-Instruct "
               r"(Q4\_K\_M), flips in the file. Run \texttt{sim/\allowbreak results/\allowbreak q4k\_field\_sensitivity/"
               r"\allowbreak 2026-10-20\_1848}. $n$ is the number of flips per cell. The median KLD (nats) is over the "
               r"cell's flips; the interval of the median $\log_{10}$ KLD is a bootstrap 95\,\% interval, and the interval "
               r"of the catastrophic share is a Wilson 95\,\% interval. Figure~\ref{fig:res-q4k-field} shows the same "
               r"cells.}")
    return "\n".join([
        r"{\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{longtable}{@{}lrrrcrrcr@{}}",
        caption,
        r"\label{tab:res-q4k-field} \\",
        r"\toprule", head, r"\midrule", r"\endfirsthead",
        r"\multicolumn{9}{@{}l@{}}{\emph{Table~\thetable{} continued}} \\",
        r"\toprule", head, r"\midrule", r"\endhead",
        r"\bottomrule", r"\endfoot",
        r"\bottomrule", r"\endlastfoot",
        *cell_rows(cells("q4k_field"), gap_between_fields=True),
        r"\end{longtable}",
        r"}",
    ])


def q4k_headline() -> str:
    return "\n".join([r"\begin{tabular}{@{}lrrrcrrcr@{}}", r"        \toprule", *CELL_HEAD, r"        \midrule",
                      *cell_rows(cells("q4k_headline"), gap_between_fields=False),
                      r"        \bottomrule", r"\end{tabular}"])


def dmin_role() -> str:
    _, main, *_ = judged("dmin_role")
    t = rp.role_top2_table(main)
    lines = [r"\begin{tabular}{@{}lrrrcrrrr@{}}", r"        \toprule",
             r"         &  & \multicolumn{3}{c}{catastrophic} & \shortstack[c]{above the\\floor} & \multicolumn{2}{c}{quiet} &  \\",
             r"        \cmidrule(lr){3-5}\cmidrule(lr){7-8}",
             r"        role & $n$ & flips & share (\%) & \shortstack[c]{Wilson 95\,\%\\interval (\%)} & flips & flips"
             r" & share (\%) & \shortstack[c]{median\\$\log_{10}$ KLD} \\",
             r"        \midrule"]
    for r in t.itertuples():
        lines.append(row(tt(r.role), int(r.n), int(r.n_catastrophic), pct(r.p_catastrophic), ci(r.p_cata_lo, r.p_cata_hi, pct),
                         int(r.n_above_floor), int(r.n_quiet), pct(r.p_quiet), log10(r.median_log10kld)))
    return "\n".join([*lines, r"        \bottomrule", r"\end{tabular}"])


def rand_targeted() -> str:
    """section_cdog's prompt_bank table, for a run without encryption columns."""
    d = run_dir("rand_targeted")
    rows = rp.load_rows(d)
    plan = pd.read_csv(d / "plan.csv", keep_default_na=False, na_values=rp.NA)
    ok = rows[(rows.status == "ok") & rows.n_total.notna()].copy()
    tps = "tokens_per_s" if "tokens_per_s" in ok else "mean_tokens_per_s"
    ok["accuracy"] = ok.n_correct / ok.n_total
    clean, flipped = ok[ok.baseline], ok[~ok.baseline]
    arm_order = {a: i for i, a in enumerate(dict.fromkeys(plan["arm"].dropna()))}
    groups = sorted(flipped.groupby(["arm", "attack.num_flips"], sort=False),
                    key=lambda kv: (arm_order.get(kv[0][0], 0), kv[0][1]))
    lines = [r"\begin{tabular}{@{}lrrrcrrrr@{}}", r"        \toprule",
             r"        arm & flips & $n$ & \shortstack[c]{accuracy\\(\%)} & \shortstack[c]{Wilson 95\,\%\\interval (\%)}"
             r" & \shortstack[c]{same as\\clean (\%)} & errors & \shortstack[c]{gibberish\\(\%)} & tokens/s \\",
             r"        \midrule"]
    prev = None
    for (arm, n), g in groups:
        if prev is not None and arm != prev:
            lines.append(r"        \midrule")
        prev = arm
        lo, hi = rp.wilson(g.n_correct.sum(), g.n_total.sum())
        lines.append(row(tt(arm), int(n), len(g), pct(g.n_correct.sum() / g.n_total.sum()), ci(lo, hi, pct),
                         pct(g.n_same_as_clean.sum() / g.n_total.sum()), int(g.n_errors.sum()),
                         pct(g.gibberish.mean()), g4(g[tps].mean())))
    lines += [r"        \midrule",
              rf"        \multicolumn{{9}}{{@{{}}l@{{}}}}{{Clean baselines ($n={len(clean)}$): accuracy "
              rf"{pct(clean.accuracy.mean())}\,\%, {clean[tps].mean():.1f} tokens/s.}} \\",
              r"        \bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def noise_floor() -> str:
    _, main, _, fl, nul = judged("noise_floor")
    loc = rp.location_table(main)
    c = cells("noise_floor").iloc[0]
    fs = rp.floor_summary(fl, nul)
    lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"        \toprule",
             r"         &  &  & \multicolumn{3}{c}{share of the $n$ flips that are (\%)} \\",
             r"        \cmidrule(lr){4-6}",
             r"        layer & $n$ & \shortstack[c]{median\\$\log_{10}$ KLD} & above the floor & catastrophic & quiet \\",
             r"        \midrule"]
    for r in loc.itertuples():
        lines.append(row(tt(r.location), int(r.n), log10(r.median_log10kld), pct(r.p_above), pct(r.p_cata), pct(r.p_quiet)))
    lines += [r"        \midrule",
              rf"        \multicolumn{{6}}{{@{{}}L{{0.62\textwidth}}@{{}}}}{{All {int(c.n)} flips ({tt(c.field)}, bit {int(c.bit)}): "
              rf"median KLD {kld(c.median_kld)}, 95\,\% CI of the median $\log_{{10}}$ KLD {ci(c.ci_lo_log10, c.ci_hi_log10, log10)}; "
              rf"above the floor {pct(c.p_above_floor)}\,\%, catastrophic {pct(c.p_catastrophic)}\,\% (Wilson 95\,\% interval "
              rf"{ci(c.p_cata_lo, c.p_cata_hi, pct)}\,\%), quiet {pct(c.p_quiet)}\,\%.}} \\",
              rf"        \multicolumn{{6}}{{@{{}}L{{0.62\textwidth}}@{{}}}}{{Null floor (KLD): early {kld(fs['floor_early'])}, "
              rf"late {kld(fs['floor_late_median'])}, last layer {kld(fs['floor_last_layer'])}; {fs['n_null']} null samples, "
              rf"the largest {kld(fs['max_null'])}.}} \\",
              r"        \bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def determinism() -> str:
    t = by_condition("determinism", ["mean_kld", "same_top_p", "ppl_q", "gibberish", "catastrophic"])
    rows = rp.load_rows(run_dir("determinism"))
    c = rows[(rows.status == "ok") & (rows.n_flips == 0)]        # section_clean
    same = (c.mean_kld.abs() <= rp.ZERO_KLD) & (c.same_top_p == 100) & (c.kld_status == "ok")
    if "diverges" in c:
        same &= ~c.diverges
    if "n_same_as_clean" in c:
        same &= c.n_same_as_clean == c.n_total
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"        \toprule",
             r"        condition & $n$ & mean KLD & \shortstack[c]{same top\\token (\%)} & perplexity"
             r" & \shortstack[c]{gibberish\\(\%)} & \shortstack[c]{catastrophic\\(\%)} \\",
             r"        \midrule"]
    for cond, r in t.iterrows():
        lines.append(row(tt(cond), int(r.n), kld(r.mean_kld), pct(r.same_top_p / 100), g4(r.ppl_q), pct(r.gibberish),
                         pct(r.catastrophic)))
    lines += [r"        \midrule",
              rf"        \multicolumn{{7}}{{@{{}}L{{0.78\textwidth}}@{{}}}}{{Conditions with no flips: {int(same.sum())} of {len(c)} "
              r"identical to the clean reference ($|$mean KLD$| \le 10^{-5}$ and top-1 100\,\%, the same text, the same "
              r"answers, where measured).} \\",
              r"        \bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def hellaswag() -> str:
    """section_hellaswag's table."""
    d = run_dir("hellaswag")
    rows = rp.load_rows(d)
    ok = rows[(rows.status == "ok") & rows.hellaswag_status.notna()]
    clean = rp.reference(d)["hellaswag_acc"]
    lines = [r"\begin{tabular}{@{}llllrrrc@{}}", r"        \toprule",
             r"        flip & location & role & \shortstack[c]{mean\\KLD} & \shortstack[c]{accuracy\\(\%)} & $n$"
             r" & \shortstack[c]{$\Delta$ accuracy\\(points)} & \shortstack[c]{Wilson 95\,\%\\interval (\%)} \\",
             r"        \midrule"]
    for r in ok.itertuples():
        lo, hi = rp.wilson(round(r.hellaswag_acc * r.hellaswag_n), r.hellaswag_n)
        lines.append(row(tt(r.sample_key), tt(r.location), tt(r.role), kld(r.mean_kld), pct(r.hellaswag_acc),
                         int(r.hellaswag_n), pct(r.hellaswag_acc - clean), ci(lo, hi, pct)))
    lines += [r"        \midrule",
              rf"        \multicolumn{{8}}{{@{{}}l@{{}}}}{{Clean model: accuracy {pct(clean)}\,\%; chance: 25\,\%.}} \\",
              r"        \bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def runtime() -> str:
    phases = ("before", "after", "restored")
    cols = [f"{p}_{c}" for c in ("n_correct", "n_same_as_clean", "tokens_per_s") for p in phases]
    t = by_condition("runtime", cols)
    lines = [r"\begin{tabular}{@{}lrrrrrrrrrr@{}}", r"        \toprule",
             r"         &  & \multicolumn{3}{c}{correct answers (of 5)} & \multicolumn{3}{c}{same as clean (of 5)}"
             r" & \multicolumn{3}{c}{tokens/s} \\",
             r"        \cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
             r"        condition & $n$ & before & after & restored & before & after & restored & before & after & restored \\",
             r"        \midrule"]
    for cond, r in t.iterrows():
        lines.append(row(tt(cond), int(r.n), *(g4(r[c]) for c in cols)))
    return "\n".join([*lines, r"        \bottomrule", r"\end{tabular}"])


def encryption() -> str:
    """Both modes of encrypted_flip_compare, per flip count; the answer counts list the seeds in order."""
    rows = rp.load_rows(run_dir("encryption"))
    ok = rows[rows.status == "ok"].sort_values(["attack.num_flips", "seed"])
    lines = [r"\begin{tabular}{@{}rrrrrr@{}}", r"        \toprule",
             r"         &  & GCM & \multicolumn{3}{c}{CTR} \\",
             r"        \cmidrule(lr){3-3}\cmidrule(lr){4-6}",
             r"        flips & $n$ & \shortstack[c]{failed\\authentication} & \shortstack[c]{decrypted\\and ran}"
             r" & \shortstack[c]{correct answers\\(of 5), per seed} & \shortstack[c]{same as clean\\(of 5), per seed} \\",
             r"        \midrule"]
    for n, g in ok.groupby("attack.num_flips"):
        ran = (g.ctr_decrypt_status == "ok") & (g.ctr_measure_status == "completed") & (g.ctr_n_errors == 0)
        lines.append(row(int(n), len(g), int((g.gcm_decrypt_status == "auth_failed").sum()), int(ran.sum()),
                         ", ".join(str(int(x)) for x in g.ctr_n_correct),
                         ", ".join(str(int(x)) for x in g.ctr_n_same_as_clean)))
    return "\n".join([*lines, r"        \bottomrule", r"\end{tabular}"])


TABLES = {
    "res_q4k_field": q4k_field,
    "res_q4k_headline": q4k_headline,
    "res_dmin_role": dmin_role,
    "res_rand_targeted": rand_targeted,
    "res_noise_floor": noise_floor,
    "res_determinism": determinism,
    "res_hellaswag": hellaswag,
    "res_runtime": runtime,
    "res_encryption": encryption,
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in TABLES.items():
        path = OUT / f"{name}.tex"
        text = (f"% Generated by report/scripts/results_tables.py from sim/results/{RUNS[name.removeprefix('res_')]}; "
                "do not edit by hand.\n" + build() + "\n")
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
