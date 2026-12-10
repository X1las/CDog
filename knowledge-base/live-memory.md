# Live-memory mutation tests

[Index](README.md) | [Evidence and metrics](interpretation.md)

## Current before / after / restored

The [2026-10-22_1714 raw run](../sim/results/runtime_before_after/2026-10-22_1714/rows.csv) and [2026-10-22_1744 summary](../sim/results/runtime_before_after/2026-10-22_1744/summary.md) use Qwen3.5-0.8B and llama.cpp and each contain 25/25 conditions, five seeds per flip count plus five baselines. Both record the same per-seed correctness outcomes, so do not treat them as ten independent seeds. No crashes were recorded.

For both runs, mean correct out of five **after** the flip was 5.0 at 1 and 8 flips, 2.6 at 64 and 2.2 at 512; before and restored were 5.0 for every group. The live method measures before, after application, and after undo on the same process, rather than the old harness's racing `during` phase ([method](../sim/cdogsim/methods/live_before_after.py)). These results support recovery of **canary correctness** after undo for the recorded conditions, not recovery of all logits or exact answers.

**Data-quality warning:** both historical `answers.csv.gz` files contain 26 answers marked `correct=False` and `same_as_clean=True`, despite the clean reference passing all five questions. The phase-prefixed rows likewise report `after_n_same_as_clean=5` even when `after_n_correct<5`. The saved answers also lack a phase column. Do not use these equality fields or the report's baseline-identical statement to establish exact text restoration. The current [prompt-bank implementation](../sim/cdogsim/measures/prompt_bank.py) describes intended equality semantics; it does not retroactively fix historical records.

## Archived Ollama runtime

[Runtime, 2026-10-15](../archive/code-v1/results/runtime-2026-10-15/analysis/summary.txt): ten rounds on Qwen3.5-0.8B, 64 flips each. Nine `during` and `after` phases scored 5/5; round 3 had five errors in both.

The archived `during` races requests against mutation, and `after` is after attack completion, **not** a same-process undo/restored phase. Do not cite this as evidence of restoration.
