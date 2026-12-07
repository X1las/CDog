# Behavioural sweeps and deep probes

[Index](README.md) | [Evidence and metrics](interpretation.md)

## Current random versus targeted sweep

[random_vs_targeted, 2026-10-21_1222](../sim/results/random_vs_targeted/2026-10-21_1222/summary.md): Qwen3.5-0.8B with llama.cpp; 120/120 conditions including 10 baselines; 10 seeds per non-baseline cell and five questions per seed. The targeted arm flips Q8_0 `d` bit 14; the separate `float_exponent` arm selects floating-point exponent fields.

| Arm and flips | Correct answers / 50 | Mean correct / 5 per seed | Gibberish conditions / 10 |
|---|---:|---:|---:|
| clean baseline | 50 | 5.0 | 0 |
| random 8 | 50 | 5.0 | 0 |
| random 64 | 35 | 3.5 | 3 |
| random 512 | 3 | 0.3 | 10 |
| random 4,096 / 32,768 | 0 / 0 | 0 / 0 | 10 / 10 |
| Q8_0 scale bit 14: 1 / 3 / 8 | 22 / 2 / 0 | 2.2 / 0.2 / 0 | 5 / 9 / 10 |
| float exponent: 1 / 3 / 8 | 50 / 50 / 50 | 5 / 5 / 5 | 0 / 0 / 0 |

For these draws, scale-targeted flips damage the five-question canary more efficiently than random flips. This does not imply that every random flip or every Q8_0 scale flip has the same effect. The performance prompt ran at roughly 13.5-15.7 tokens/s across condition means, so throughput alone did not reliably signal the large accuracy differences here. Exact answers changed in some conditions even when all checks passed.

## Original Ollama sweeps

[2026-10-11 sweep](../archive/code-v1/results/2026-10-11/conditions.csv) and [2026-10-15 sweep](../archive/code-v1/results/2026-10-15/analysis/summary.txt): each records 10 seeds per arm on Qwen3.5-0.8B. Baseline 50/50 correct; random 8, 64, 512, 4,096, 32,768 flips yield 50, 46, 19, 0, 0 correct out of 50. The 512-flip arm has 26 answer errors; 4,096 and 32,768 have 50 errors each. Old targeted exponent 1/3/8 and sign 8 yield 50/50.

The two directories have identical condition-level correctness/error totals; do not count them as independent replications without establishing provenance. Missing throughput (`NaN`) at high counts accompanies failures, not zero speed. Different attack semantics and backend prevent direct numerical comparison with the current Q8_0 targeted arm.

## Deep probe

[Archived deep probe, 2026-10-15](../archive/code-v1/results/deep-probe-2026-10-15/analysis/summary.txt): baseline and five one-random-bit seeds each pass 24/27 questions, no errors. Five examples show no accuracy change on this bank; 24/27 is the clean baseline, not 100%.

No current-framework `deep_probe` run is present, although its [simulation](../sim/simulations/deep_probe.yaml) is defined. The archived long-bank probe used a different attack design from this targeted-Q8_0 simulation.
