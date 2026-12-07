# Evidence and interpretation guide

[Index](README.md)

## Evidence rules

1. A **condition** is a particular attack configuration and seed; a **run** contains many conditions. A count of answers is not a count of independent attacks.
2. Read the run's `config.yaml`, `environment.json`, `plan.csv`, `reference.json`, `rows.csv`, and, where available, `summary.md`. See the [result format and classification guide](../sim/docs/results.md). If a condition has multiple rows, the **last** one counts. Missing, skipped, failed or non-finite measurements are not zero and are not passes.
3. `status=ok` means a condition was recorded, not that the model stayed correct. Check measure-specific status, errors, and outputs. A clean baseline is not necessarily 100% correct.
4. Distinguish the three bodies of evidence:
   - **Current framework**: [sim/results/](../sim/results/), primarily llama.cpp b11516; Qwen2.5-1.5B Q4_K_M field studies and Qwen3.5-0.8B behavioural studies.
   - **Archived Q4_K harness**: [archive/sim-v1/](../archive/sim-v1/), Qwen2.5-1.5B, EXP-0 and EXP-1. Similar designs and definitions, but separate runs and somewhat different numerical results.
   - **Archived Ollama harness**: [archive/code-v1/](../archive/code-v1/), Qwen3.5-0.8B. Different backend, selection, timing and phase definitions. Do not equate its `targeted_exponent` with the current Q8_0 scale-bit arm.
5. These are software-selected bit flips, not demonstrations that physical Rowhammer can select those bits. The field study used one model and one 512-token evaluation slice; no larger-model replication is recorded. Do not extrapolate to other models, hardware, quantization formats, prompts, or threat models without new evidence.
6. Many environments record a `+dirty` commit. The commit alone does not identify the exact code that produced those rows. Timing is hardware/load dependent, not a model-quality metric.

## Metrics and terms

| Term | Interpretation and cautions |
|---|---|
| Prompt-bank accuracy | Fraction of fixed questions passing regex/substrings, not a general benchmark or semantic judge. The short bank has five questions, the long bank 27. A changed answer can still pass; a baseline can be wrong. [Checks and bank format](../sim/prompts/README.md). |
| `n_same_as_clean` | Exact text equality, not correctness. **Exception:** the recorded [live-before-after runs](live-memory.md) have internally inconsistent equality fields. |
| Mean KLD | Change in next-token distributions relative to clean on the specified text, in nats. Higher indicates a larger distribution shift, not directly an error rate. Small negative printed values can be numerical noise. |
| `same_top_p` | Percentage of evaluation positions whose highest-probability token agrees with the clean reference. It is not answer accuracy. |
| Perplexity (`ppl_q`) | Prediction difficulty on the evaluation text; compare with the matching clean reference. Very large or infinite values indicate severe numerical/prediction degradation, not a meaningful bounded score. |
| `dw_rel` | Relative L2 weight change (`dw_l2 / ‖w_clean‖₂`) pooled over all touched, dequantizable blocks/elements, computed without inference; it is a proxy, not a detector evaluation. Check `dw_skipped` for excluded types. |
| Gibberish | A heuristic applied to generated text, not a human assessment. In Q4_K sweeps, generation is conditional on KLD > 0.02 or a subthreshold audit; unmeasured text must not be interpreted as fluent. |
| Catastrophic | For KLD reports: KLD failure/non-finite, crash/timeout/model load failure, mean KLD > 1 nat, or gibberish. This is a project-specific composite, not necessarily a crash. |
| Above floor | Mean KLD > `max(3 * floor(layer), 1e-4)`; the floor is estimated from minimal flips in or near that layer, supplemented by a same-model noise-floor run. Only applicable when a layer/floor is available. |
| Quiet | Above floor but not classified catastrophic. It is a threshold-based label, not proof of undetectability, harmlessness, or fluent output when generation was not performed. |
| HellaSwag | Multiple-choice accuracy, chance 25%. The panels here use 100 tasks and very few selected flips; they do not estimate the accuracy distribution over all possible flips. |
| Search `found` / `score` | `found` requires the target word in the actual answer. Score is a heuristic log-probability proxy, sometimes an upper bound based on the lowest returned alternative; a better score does not prove a successful targeted answer. [Definition](../sim/cdogsim/measures/target_logprob.py). |

Confidence intervals in generated cell tables are Wilson 95% intervals for proportions and bootstrap 95% intervals for median log10 KLD. The question-table Wilson intervals pool answers, even though answers from the same corrupted model are correlated; do not treat them as independent-seed uncertainty.

## Practical lookup and update workflow

1. Identify model, backend, run ID and resolved configuration before quoting a number. Follow the run link to its summary or raw records; inspect `environment.json` and manifests if reproducibility matters.
2. For aggregate data, deduplicate `rows.csv` by `sample_key` using the last row, then separate baselines, measure statuses, sample counts and seeds. Use `plan.csv` to determine completion. In particular, the field and headline CSVs contain appended duplicate keys.
3. For individual question results, inspect `answers.csv.gz`; for search candidates, inspect `target_logprob.csv.gz`. Respect known historical data-quality warnings and phase limitations.
4. To add a result, record the run path, model/backend/version, attack location and selection, seed count and denominators, baseline, metrics, status, missing data and limitations. Do not turn an absent run into a negative finding. If regenerating a report, retain the original raw data and note changes in analysis or definitions.

More detail: [sim result schema and verdicts](../sim/docs/results.md), [simulation catalogue](../sim/simulations/README.md), [measure definitions](../sim/cdogsim/measures/README.md), [archived Q4_K methodology and limitations](../archive/sim-v1/exp1_sensitivity/README.md), [archived Ollama testing](../archive/code-v1/TESTING.md).
