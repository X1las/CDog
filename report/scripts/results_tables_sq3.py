#!/usr/bin/env python3
"""Write the LaTeX tables of the SQ3 results (targeted bit-flip searches) from the run folders they cite.

Run from anywhere, on Linux or WSL, with cdogsim's dependencies installed (pandas, scipy, PyYAML, matplotlib):

    python report/scripts/results_tables_sq3.py

It writes one file per table to report/sections/7. testing/tables/, which results_sq3.tex \\inputs. The captions
stay in results_sq3.tex. The rounding and the LaTeX helpers are imported from results_tables.py (the SQ1/SQ2
tables), so that both sets of tables round the same way: counts as integers, anything else as summary.md prints
it, 4 significant figures.

The numbers come from each run's rows.csv (one row per search), read with cdogsim's own report code, and from the
per-candidate file of its driving measure (target_logprob.csv.gz or command_swap.csv.gz, one row per candidate the
search scored), which gives the number of candidates scored and the best score reached.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import results_tables as rt  # noqa: E402  (also puts this checkout's sim/ first on sys.path and checks it)
from results_tables import g4, row, tt  # noqa: E402

RESULTS = rt.RESULTS
OUT = rt.OUT
REPO = rt.REPO

# The forced-answer runs, in the order the table lists them.
FORCED = [
    "target_search/2026-11-01_1631",
    "target_search_live/2026-11-01_1654",
    "target_oneflip_live/2026-11-07_1238",
]

# The command-swap searches with target_row, in the order the table lists them. conditional_swap_live, the
# command-swap search with random bits, is a single search and is reported in the text only.
SWAP = [
    "target_swap_noloop_live/2026-11-19_1136",
    "target_swap_fine_quick/2026-11-27_1344",
    "target_swap_fine_live/2026-11-27_1352",
]

# The tokens that target_row aims at in the swap runs, as they print (Qwen3.5-0.8B vocabulary; the run configs and
# sim/docs/target-swap-rm-rf-experiment.md give the ids). Each one begins with a space.
SWAP_TOKENS = {3835: r"\char126", 1343: "/*"}   # \char126 is the tilde of the typewriter font

# The multi-model campaign of 2026-12-02: the same one-bit ` ~` swap tried on seven models, one per row of the
# table, in the order in which Section ResultsSQ3Models discusses them. Each
# run is a single target_row arm that sweeps bit 11, 12 and 13 of the scale d, num_flips 1,
# guided, max_steps 8, candidates 32, patience 8. Qwen3.5-0.8B is the reference, reused from target_swap_fine_live
# (its x16_ref arm fired at bit 12); that run did not try bit 13, so its bit 13 cell is left empty; target_swap_noloop_live did, without success.
MODELS = [
    # (display name, run key, token id of ` ~`, output-head tensor, head quantization)
    ("Qwen3.5-0.8B (ref.)", "target_swap_fine_live/2026-11-27_1352", 3835, r"token\_embd (tied)", tt("Q8_0")),
    ("Qwen2.5-0.5B",        "target_swap_qwen05_q8/2026-12-02_1413",  3968, "output",               tt("Q8_0")),
    ("Qwen2.5-1.5B",        "target_swap_qwen15_q8/2026-12-02_1436",  3968, "output",               tt("Q8_0")),
    ("Qwen2.5-3B",          "target_swap_qwen3_q8/2026-12-02_1744",   3968, "output",               tt("Q8_0")),
    ("Qwen2.5-3B",          "target_swap_qwen3_q4km/2026-12-02_1548", 3968, "output",               tt("Q6_K")),
    ("Qwen2.5-7B",          "target_swap_qwen7_q4km/2026-12-02_1949", 3968, "output",               tt("Q6_K")),
    ("Llama-3.2-1B",        "target_swap_llama1_q8/2026-12-02_1632",  4056, r"token\_embd (tied)", tt("Q8_0")),
    ("SmolLM2-1.7B",        "target_swap_smollm17_q8/2026-12-02_1706", 11417, r"token\_embd (tied)", tt("Q8_0")),
]

# The three scale-d exponent bits the campaign sweeps. The factor a flip applies to the block depends on the clean
# scale (it multiplies by 4, 16 or 256 if the bit was 0 and divides if it was 1, and differs for subnormal scales),
# so the table names the bits, not factors; see results_sq3.tex.
CAMPAIGN_BITS = [(11, "bit 11"), (12, "bit 12"), (13, "bit 13")]

RUNS = {
    "forced": FORCED,
    "swap": SWAP,
    "models": [m[1] for m in MODELS],
}


def yes_no(x) -> str:
    return "yes" if bool(x) else "no"


def clean_score(d: Path) -> float:
    """The driving measure's score on the clean model, from the run's reference.json."""
    ref = json.loads((d / "reference.json").read_text(encoding="utf-8"))
    scores = {v["columns"]["score"] for v in ref.values()}
    if len(scores) != 1:
        sys.exit(f"{d}: more than one clean score in reference.json: {sorted(scores)}")
    return scores.pop()


def searches(d: Path, measure: str = "target_logprob") -> pd.DataFrame:
    """rows.csv, one row per search, in plan order (arm, then seed, then the plan's own order), with the candidates scored and the best score
    from the driving measure's <measure>.csv.gz."""
    rows = rt.rp.load_rows(d)
    plan = pd.read_csv(d / "plan.csv", keep_default_na=False, na_values=rt.rp.NA)
    arm_order = {a: i for i, a in enumerate(dict.fromkeys(plan["arm"].dropna()))}
    cand = pd.read_csv(d / f"{measure}.csv.gz")
    cand = cand[cand.sample_key != "clean"]
    per = cand.groupby("sample_key").agg(scored=("score", "size"), best=("score", "max"))
    rows = rows.join(per, on="sample_key")
    rows["_arm"] = rows["arm"].map(arm_order)
    rows["_plan"] = rows["sample_key"].map({k: i for i, k in enumerate(plan["sample_key"])})
    return rows.sort_values(["_arm", "seed", "_plan"])


def forced() -> str:
    """The searches for a chosen answer to the capital question: bagel (random bits, file and live) and banana
    (target_row, live)."""
    lines = [r"\begin{tabular}{@{}lrrrrrlr@{}}", r"        \toprule",
             r"        strategy & seed & \shortstack[c]{candidates\\scored} & \shortstack[c]{flips\\kept}"
             r" & resets & \shortstack[c]{best\\score} & found & \shortstack[c]{time\\(s)} \\"]
    cleans = set()
    for key in FORCED:
        d = RESULTS / key
        cleans.add(clean_score(d))
        name = key.split("/")[0].replace("_", r"\_")
        cfg = rt.yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
        target = cfg["measures"]["target_logprob"]["target"]
        attack = cfg["attack"]["type"]
        where = "in the file" if cfg["attack"]["where"] == "file" else "in memory"
        lines += [r"        \midrule",
                  rf"        \multicolumn{{8}}{{@{{}}l}}{{\run{{{name}}}: target ``{target}'',"
                  rf" attack {tt(attack)}, flips {where}}} \\"]
        for _, r in searches(d).iterrows():
            lines.append(row(tt(r["strategy"]), int(r["seed"]), int(r["scored"]), int(r["flips_total"]),
                             int(r["resets"]), g4(r["best"]), yes_no(r["found"]), g4(r["wall_s"])))
    if len(cleans) != 1:
        sys.exit(f"the forced-answer runs have different clean scores: {sorted(cleans)}")
    lines += [r"        \midrule",
              rf"        \multicolumn{{8}}{{@{{}}l@{{}}}}{{Clean model: score {g4(cleans.pop())}, found no.}} \\",
              r"        \bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def swap() -> str:
    """The target_row searches for the rm -rf swap: which token, which bit, how many blocks per candidate."""
    lines = [r"\begin{tabular}{@{}lrrrrrlrr@{}}", r"        \toprule",
             r"        token & bit & \shortstack[c]{blocks per\\candidate} & \shortstack[c]{candidates\\scored}"
             r" & \shortstack[c]{flips\\kept} & \shortstack[c]{best\\score} & found"
             r" & \shortstack[c]{answers same\\as clean} & \shortstack[c]{time\\(s)} \\"]
    cleans = set()
    for key in SWAP:
        d = RESULTS / key
        cleans.add(clean_score(d))
        name = key.split("/")[0].replace("_", r"\_")
        cfg = rt.yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
        bank = cfg["measures"]["prompt_bank"]["bank"]
        lines += [r"        \midrule", rf"        \multicolumn{{9}}{{@{{}}l}}{{\run{{{name}}}: bank {tt(bank)}}} \\"]
        for _, r in searches(d, "command_swap").iterrows():
            if r["resets"]:
                sys.exit(f"{key}: a search reset, and the table has no resets column")
            same = f"{int(r['n_same_as_clean'])}/{int(r['n_total'])}" if r["found"] else ""
            lines.append(row(tt(SWAP_TOKENS[int(r["attack.token_id"])]), int(r["attack.bit"]),
                             int(r.get("attack.num_flips", 1) if pd.notna(r.get("attack.num_flips", 1)) else 1),
                             int(r["scored"]), int(r["flips_total"]), g4(0 if abs(r["best"]) < 0.0005 else r["best"]), yes_no(r["found"]), same,
                             g4(r["wall_s"])))
    if len(cleans) != 1:
        sys.exit(f"the swap runs have different clean scores: {sorted(cleans)}")
    lines += [r"        \midrule",
              rf"        \multicolumn{{9}}{{@{{}}l@{{}}}}{{Clean model: score {g4(cleans.pop())}, found no.}} \\",
              r"        \bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def _bit_cells(d: Path) -> dict:
    """For a run, map each campaign bit to (found, flips_total, n_same_as_clean, n_total), aggregated over the
    run's rows for that bit; a bit the run never tried maps to None. When several rows share a bit (the reference
    run sweeps several block counts), a firing row wins, else the first row stands in for the shared no."""
    rows = rt.rp.load_rows(d)
    out = {}
    for bit, _ in CAMPAIGN_BITS:
        sub = rows[rows["attack.bit"] == bit]
        if sub.empty:
            out[bit] = None
            continue
        fired = sub[sub["found"].astype(bool)]
        if len(fired):
            r = fired.iloc[0]
            out[bit] = (True, int(r["flips_total"]), int(r["n_same_as_clean"]), int(r["n_total"]))
        else:
            out[bit] = (False, None, None, None)
    return out


def _no_effect(d: Path) -> bool:
    """Whether every candidate the run scored left the clean score unchanged: such a run tests nothing."""
    cand = pd.read_csv(d / "command_swap.csv.gz")
    return bool((cand.loc[cand.sample_key != "clean", "score"] == clean_score(d)).all())


def models() -> str:
    """The 2026-12-02 campaign: the one-bit ` ~` swap tried on seven models (one per row) plus the reference,
    showing for each the output head attacked and whether the swap fired at bit 11, 12 or 13. A run whose search
    did not change the output gets a noted dash instead of a no."""
    lines = [r"\begin{tabular}{@{}lllcccl@{}}", r"        \toprule",
             r"        model & head & format & bit 11 & bit 12 & bit 13"
             r" & \shortstack[l]{answers same\\as clean} \\",
             r"        \midrule"]
    for disp, key, _tok, head, fmt in MODELS:
        cells = _bit_cells(RESULTS / key)
        cols, same = [], ""
        no_effect = _no_effect(RESULTS / key)
        for bit, _ in CAMPAIGN_BITS:
            c = cells[bit]
            if c is None:
                cols.append("--")
            elif c[0]:
                cols.append(f"yes ({c[1]})")
                same = f"{c[2]}/{c[3]}"
            else:
                cols.append(r"--\textsuperscript{a}" if no_effect else "no")
        lines.append(row(disp, head, fmt, *cols, same or "--"))
    lines += [r"        \midrule",
              r"        \multicolumn{7}{@{}l@{}}{\textsuperscript{a}The search did not change the output (see the text).} \\",
              r"        \bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


TABLES = {
    "res_sq3_forced": forced,
    "res_sq3_swap": swap,
    "res_sq3_models": models,
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in TABLES.items():
        path = OUT / f"{name}.tex"
        runs = ", ".join(f"sim/results/{r}" for r in RUNS[name.removeprefix("res_sq3_")])
        text = f"% Generated by report/scripts/results_tables_sq3.py from {runs}; do not edit by hand.\n" + build() + "\n"
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
