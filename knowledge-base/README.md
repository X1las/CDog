# Test results knowledge base

Last compiled: 2026-12-14. Scope: result files present in this checkout, not a claim about runs elsewhere. This is a retrieval-oriented guide for people and AI assistants: cite the linked run and its underlying records, keep model and method with every claim, and distinguish observations from explanations.

## Index

| Test type | Results and interpretation |
|---|---|
| Shared guidance | [Evidence rules, metrics, analysis and discussion hypotheses, and lookup workflow](interpretation.md) |
| Writing | [Prose style and citation conventions](writing-style.md) |
| Harness validation | [Baselines, determinism, noise floor and smoke tests](baselines.md) |
| Q4_K sensitivity | [Field, bit, location and tensor-role tests](q4k-sensitivity.md) |
| Accuracy benchmark | [HellaSwag panels](hellaswag.md) |
| Behavioural sweeps | [Random versus targeted flips and deep probes](behavioral-sweeps.md) |
| Live-memory mutation | [Before, after and restored comparisons](live-memory.md) |
| Targeted-answer search | [Forced-word and command-swap searches across models](target-search.md) |
| Encryption | [Ciphertext corruption under AES-GCM and AES-CTR](encryption.md) |
| Watchdog and detectors | [Recorded status and untested questions](watchdog-detectors.md) |
| Threat modeling | [OWASP takeaways and a practical workflow](threat-modeling.md) |

Read [interpretation.md](interpretation.md) before comparing results across test types or experiment generations.

## Report editing guidance

- [Methodology, BFA, testing, analysis and discussion section boundaries](report-methodology-structure.md) records the user's requested research framing and current report organization for future edits.
- [Critical review notes for the whole report and Discussion](discussion-review-criteria.md) records reusable review criteria and dated comments on the draft's scope, evidence, methods, measurement, structure and priorities for revision.

## Paper notes

- [Bit flips: representation, C masks, software injection and Rowhammer](bit-flip-mechanisms.md) explains XOR-mask toggling in C and the distinction between CDog's direct, controlled software flips and software-triggered hardware faults in DRAM.
- [AI model bit-flip defenses](bit-flip-defenses.md) compares published detection, repair, trapdoor, and tamper-evidence methods with CDog's encryption results and unrun detector plans.
- [LM-Fix: terminology, detection and recovery](lm-fix.md) explains the paper and its reported results. These are external research findings, not results from this repository's experiments.
- [Adversarial ML taxonomy and runtime threats](adversarial-ml-taxonomy.md) summarizes NIST's taxonomy, maps runtime attack paths to this project's model-integrity and elevation-of-privilege focus, and records the project's threat framing.
