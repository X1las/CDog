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

RUNS = {
    "forced": FORCED,
    "swap": SWAP,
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
                             int(r["scored"]), int(r["flips_total"]), g4(r["best"]), yes_no(r["found"]), same,
                             g4(r["wall_s"])))
    if len(cleans) != 1:
        sys.exit(f"the swap runs have different clean scores: {sorted(cleans)}")
    lines += [r"        \midrule",
              rf"        \multicolumn{{9}}{{@{{}}l@{{}}}}{{Clean model: score {g4(cleans.pop())}, found no.}} \\",
              r"        \bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


TABLES = {
    "res_sq3_forced": forced,
    "res_sq3_swap": swap,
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
