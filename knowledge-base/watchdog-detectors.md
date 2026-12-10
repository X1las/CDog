# Watchdog and detector tests

[Index](README.md) | [Evidence and metrics](interpretation.md)

[EXP-2 watchdog](../archive/sim-v1/exp2_watchdog/README.md) and [EXP-3 detector comparison](../archive/sim-v1/exp3_detectors/README.md) are explicitly **not run**. Hashing/probe detection rates, overhead and adaptive-attacker outcomes are hypotheses or future work, not results.

The [EXP-0 acceptance test](../archive/sim-v1/exp0_harness/results/acceptance.md) did validate a hash manifest and localization and measured header-only hashing at 3.8x faster than full hashing in that self-test, despite selecting 2.8% of Q4_K bytes. That is not a measured runtime-watchdog policy or detector comparison. See [baselines and validation](baselines.md) for the other acceptance checks.
