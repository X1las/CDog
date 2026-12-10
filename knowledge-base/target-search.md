# Targeted-answer search

[Index](README.md) | [Evidence and metrics](interpretation.md)

All current searches use Qwen3.5-0.8B and ask for the target word `bagel` in the France-capital answer. Failure means only that the specified budget and seeds did not find it.

| Run | Design | Recorded outcome |
|---|---|---|
| [file 2026-10-22_1712](../sim/results/target_search/2026-10-22_1712/rows.csv) and [file 2026-10-22_1744](../sim/results/target_search/2026-10-22_1744/summary.md) | Two guided seeds: 10 steps, 3 candidates/step, patience 5; two random seeds: 30 steps. | 0/4 found in each run. These share the specified seeds and budget; do not pool as independent searches. |
| [live 2026-10-22_1723](../sim/results/target_search_live/2026-10-22_1723/summary.md) and [live 2026-10-29_1442](../sim/results/target_search_live/2026-10-29_1442/summary.md) | Two guided seeds: 40 steps, 6 candidates/step, patience 8; two random seeds: 120 steps. | 0/4 found in each; reported outcomes match. These are completed runs at the recorded budget, not evidence that a larger search was completed. |

The search score is a heuristic, not evidence that the actual target was produced; check `found` and candidate outputs. See the [score definition](../sim/cdogsim/measures/target_logprob.py).
