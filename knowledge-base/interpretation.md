# Evidence and interpretation guide

[Index](README.md)

Last verified: 2026-12-20.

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
| Prompt-bank check pass rate (sometimes labelled accuracy) | Fraction of fixed questions passing regex/substrings, not semantic correctness or a general benchmark. Use "check pass" or "criterion pass" unless answers have been independently assessed. Some open-question checks accept broad keywords. A changed answer can still pass, and a baseline can be wrong. [Checks and bank format](../sim/prompts/README.md). |
| `n_same_as_clean` | Exact text equality, not correctness. The two October [live-before-after runs](live-memory.md) have inconsistent equality fields. The reported December run was checked separately. |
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

## Analysis findings and hypotheses

Keep the following distinctions when summarizing the current analysis:

- **Gradient-guided search is white-box.** The reviewed gradient-guided methods use model parameters and gradient information. The project's guided target search is not a gradient implementation. It ranks candidate flips using model-provided token log probabilities, and the targeted-row method also assumes knowledge of the token row and quantized field. See the [target-search notes](target-search.md) and [BFA selection methods](../report/sections/2.%20bit_flip_attack/bfa_methods.tex).
- **Random selection is not evidence of a black-box attack.** The random arm does not use target-probability rankings to select bits, but the software test still directly writes the selected bits and evaluates the model. This is black-box-like only with respect to selection. It neither demonstrates a real-world random fault distribution nor how often such faults occur.
- **Offline model analysis is a separate hypothesis.** An attacker could inspect a copy of the same or a similar model, select candidate fields or locations, then attempt to transfer that choice to a deployment. The transfer assumption and the write/fault path remain untested.
- **Localized effects are prompt-bank-specific.** The Qwen3.5-0.8B forced-word result changed four of five short-bank answers and produced repetitive text. A separate command-swap search on the same model left all five short-bank answers identical. In the cross-model campaign, one Qwen2.5-3B Q4_K_M configuration produced a targeted command change while its 35 wide-bank answers remained textually identical to clean. These results do not establish unchanged behaviour on general conversations. See [targeted-search results and caveats](target-search.md).
- **Quantization and collateral effects are an open question.** The Qwen2.5-3B Q4_K_M run succeeded where its Q8_0 counterpart did not, but the output-head representation also differed and the comparison is one model pair in one search campaign. Quantization reduces representational resolution, not necessarily total numeric range. A shared scale can affect multiple packed weights. The evidence does not establish that compressed models are generally more visible, that exponent flips always cause broad changes, or that non-exponent flips are generally more subtle.

The report's [Analysis](../report/sections/8.%20analysis/_header.tex) separates these measured observations from threat-model assumptions and hypotheses. Do not extrapolate the results, which cover models up to 7B parameters and no matched full-precision control at larger scale, to industrial-scale models.

## Discussion guidance and open questions

These points record the scope of the [Discussion](../report/sections/9.%20discussion/_header.tex), not new experimental results:

- **Source validity and age:** An older result can remain valid for the conditions it studied without applying to present-day models or hardware. A newer source is not automatically more reliable. Assess methods, access assumptions, publication status and independent corroboration. The narrative review's finding that the public sources reviewed did not establish a confirmed malicious BFA in operation is time-bound and is not proof that no incident occurred. See [source validity](../report/sections/9.%20discussion/source_validity.tex) and [Finding Sources](../report/sections/6.%20research_methodology/finding_sources.tex).
- **Fitness of the tests:** Controlled flips are suitable for measuring sensitivity at selected locations, not for establishing real-world access or physical fault delivery. Targeted search can find examples under its specified objective, access and budget, not an attack likelihood or general success rate. A failed search is limited to its budget. Search scores and actual generated answers are distinct, and small prompt banks do not cover ordinary conversations generally. Broader held-out prompts, repeated searches and matched comparisons across selection methods would strengthen evaluation. See [testing approach](../report/sections/9.%20discussion/testing_approach.tex) and [target-search notes](target-search.md).
- **Attacker access:** Black-box and white-box scenarios are both possible assumptions. A public copy, insider access or prior compromise may provide model information, but a copy may not match the deployment and knowledge alone does not grant a write path. Transfer from a copy and access to a deployment remain untested. See [attacker knowledge](../report/sections/9.%20discussion/attacker_knowledge.tex).
- **AI-assisted selection:** An AI might use patterns from known models to propose candidates for evaluation on another model, but the project's tests do not demonstrate this capability. Unknown-target evaluation would require held-out models, explicit information and query budgets, simpler baselines, target success and collateral-effect measurements, and a separate account of fault delivery. See [AI-assisted selection](../report/sections/9.%20discussion/ai_assisted_selection.tex).
- **Model size and compression:** Larger models may increase both the number of potential locations and search cost. Size and quantization are separate variables. Neither establishes that targeted attacks become easier or more subtle, and the existing model comparisons do not isolate either factor. Compare matched checkpoints and formats with consistent objectives, budgets and control prompts before attributing an effect. See [targeted behavior](../report/sections/9.%20discussion/targeted_behavior.tex) and [target-search notes](target-search.md).
- **Attacker value and spillover:** A misleading answer might matter if it influences a user or downstream action, but the tests do not measure exposure, user action, actual harm or attacker benefit. Collateral repetition or errors might expose a targeted attack or undermine trust, while broad disruption could itself be an objective. The observed prompt-bank changes do not quantify detection in deployment. See [attacker value](../report/sections/9.%20discussion/attacker_value.tex) and the [forced-word and command-swap results](target-search.md).
- **Prevention and response:** File verification, runtime access restrictions, hardware protection, detection and restoration address different boundaries and fault assumptions. A load-time check does not continuously verify memory, and undoing a known injected change does not demonstrate recovery from an unknown fault. No runtime watchdog or detector comparison was evaluated by the project. See [detection and mitigation](../report/sections/9.%20discussion/detection_and_mitigation.tex) and [watchdog and detector status](watchdog-detectors.md).

## Practical lookup and update workflow

1. Identify model, backend, run ID and resolved configuration before quoting a number. Follow the run link to its summary or raw records; inspect `environment.json` and manifests if reproducibility matters.
2. For aggregate data, deduplicate `rows.csv` by `sample_key` using the last row, then separate baselines, measure statuses, sample counts and seeds. Use `plan.csv` to determine completion. In particular, the field and headline CSVs contain appended duplicate keys.
3. For individual question results, inspect `answers.csv.gz`; for search candidates, inspect `target_logprob.csv.gz`. Respect known historical data-quality warnings and phase limitations.
4. To add a result, record the run path, model/backend/version, attack location and selection, seed count and denominators, baseline, metrics, status, missing data and limitations. Do not turn an absent run into a negative finding. If regenerating a report, retain the original raw data and note changes in analysis or definitions.

More detail: [sim result schema and verdicts](../sim/docs/results.md), [simulation catalogue](../sim/simulations/README.md), [measure definitions](../sim/cdogsim/measures/README.md), [archived Q4_K methodology and limitations](../archive/sim-v1/exp1_sensitivity/README.md), [archived Ollama testing](../archive/code-v1/TESTING.md).
