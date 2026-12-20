# Baselines, determinism and smoke tests

[Index](README.md) | [Evidence and metrics](interpretation.md)

The current Q4_K calibration entries use `qwen2.5-1.5b-q4km` and the named run's llama.cpp backend, except the 0.5B smoke test.

| Run | Observed | Interpretation |
|---|---|---|
| [determinism, 2026-10-20_1830](../sim/results/determinism/2026-10-20_1830/summary.md) | 15/15 clean conditions matched the reference under the reported criteria, with five each at 1, 2 and 4 threads. Mean KLD was treated as 0, top-1 agreement was 100%, and PPL was about 7.045. | Repeatable within these measured criteria, not proof of exactly equal full distributions or a guarantee for other machines or builds. |
| [noise_floor, 2026-10-20_1840](../sim/results/noise_floor/2026-10-20_1840/summary.md) | 45 minimal `d` bit-0 flips plus 3 unseen-embedding controls; estimated floor early 0.00487, late 0.00149, last layer 0; controls KLD 0. | Clean comparisons matched under the measured criteria, but minimal exercised perturbations produce a depth-dependent KLD floor. A floor-level shift is not evidence of no change. |
| [v1_smoke_flip, 2026-10-20_1839](../sim/results/v1_smoke_flip/2026-10-20_1839/summary.md) | Three repeats of the selected one-bit flip: mean KLD 14.96, top-1 0%, gibberish and catastrophic in all three. | A reproducibility/pipeline check for a deliberately severe flip, not a random-flip failure rate. |
| [smoke, 2026-10-20_1754](../sim/results/smoke/2026-10-20_1754/summary.md) | Four conditions on **Qwen2.5-0.5B**, including two baselines. | End-to-end pipeline check only; not a Q4_K sensitivity result. |

The [report's validation criteria](../report/sections/7.%20testing/experimental_framework.tex) treat a mean KLD with absolute value at most `1e-5` as zero. Matching the top token and the recorded text does not establish exact equality of the full probability distributions. The determinism run's [environment record](../sim/results/determinism/2026-10-20_1830/environment.json) marks its code as dirty, so the recorded commit alone does not capture the exact code used.

## Archived harness validation

[EXP-0 acceptance](../archive/sim-v1/exp0_harness/results/acceptance.md): 8/8 recorded checks passed, including five clean repeats, thread counts 1/4/6/12, 4,608 offset checks, and control flips. Header-only hashing covered 2.8% of Q4_K bytes but was only 3.8x faster in this self-test; bytes selected are not equivalent to memory traffic. See also [watchdog and detector status](watchdog-detectors.md).
