Per-experiment results live next to their code (`exp*/results/`). Key entry points:
- `exp0_harness/results/acceptance.md` — EXP-0 gate (8 criteria)
- `exp1_sensitivity/results/analysis_standard/summary.md` and `analysis_headline/summary.md` — every cell with CIs
- `exp1_sensitivity/results/samples_*.csv` — raw rows, one per flip (never hand-edited)
- `exp1_sensitivity/results/repro_check_standard.json` — 12/12 flips re-run under a different thread layout and reproduced exactly
Cross-experiment aggregates will be added here after EXP-2/3.
