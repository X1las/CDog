# HellaSwag accuracy panels

[Index](README.md) | [Evidence and metrics](interpretation.md) | [Q4_K sensitivity](q4k-sensitivity.md)

## Current framework

[hellaswag_panel, 2026-10-21_1700](../sim/results/hellaswag_panel/2026-10-21_1700/summary.md): Qwen2.5-1.5B Q4_K_M, six selected bit-14 flips, 100 tasks each; clean accuracy 62%. Two above-floor but non-catastrophic examples scored 62%; four catastrophic examples scored 17%, 29%, 28%, and 23%. Some severe examples are near or even below nominal 25% chance on this finite sample. The experiment supports coarse separation for these selected flips, not that all bit-14 flips collapse to chance.

## Archived Q4_K harness

[Archived accuracy panel](../archive/sim-v1/exp1_sensitivity/results/acc_panel_standard.csv): clean 63/100; one selected `d` bit-14 flip scored 28/100, one `dmin` bit-14 scored 23/100, and a `d` bit-13 flip scored 57/100. The panel was reconstructed from its log after a malformed CSV; provenance and limitations are documented in the [EXP-1 README](../archive/sim-v1/exp1_sensitivity/README.md). These are separate runs and must not be conflated with the current panel.
