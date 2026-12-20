# Targeted-answer and command-swap searches

[Index](README.md) | [Evidence and metrics](interpretation.md)

Last verified: 2026-12-20. This note covers the forced-word and command-swap experiments described in the report, including their access assumptions and limits.

## Search score and attacker access

The guided word search is score-driven, not a gradient implementation. [`target_logprob`](../sim/cdogsim/measures/target_logprob.py) requests top-token log probabilities and uses them to rank candidate flips. Its score is a heuristic and can improve without the target appearing. `found` checks whether the complete target word actually occurs in the generated answer. The measure is described in the [testing framework](../report/sections/7.%20testing/experimental_framework.tex) and [target-search results](../report/sections/7.%20testing/results_sq3.tex).

Gradient-guided searches in the reviewed literature are white-box approaches because they require access to model parameters and gradients. The report's guided search instead uses token log probabilities, while `target_row` also assumes knowledge of the model's token row and quantized field. A text-only service may not expose those internals or scores. Random bit selection is therefore a plausible operational threat model, but the project's random arm remains controlled software fault injection with direct write access. It is black-box-like only in its bit-selection strategy, not a demonstrated black-box attack against a deployed service.

An attacker could also analyze a copy of the same or a similar model before targeting a deployment. This is white-box analysis of the copy followed by a transfer assumption. The project's searches modify and score the model under test directly. Offline selection and transfer to a separate deployment have not been evaluated.

## Forced-word searches

The current report's [forced-word results](../report/sections/7.%20testing/results_sq3.tex) use Qwen3.5-0.8B and include these runs:

| Run | Design and outcome |
|---|---|
| [File search, 2026-11-01_1631](../sim/results/target_search/2026-11-01_1631/rows.csv) and [live search, 2026-11-01_1654](../sim/results/target_search_live/2026-11-01_1654/rows.csv) | Guided and random strategies searched for `bagel`. None of the eight random searches found it. Candidate counts and scores are in the report's results. |
| [Live one-flip search, 2026-11-07_1238](../sim/results/target_oneflip_live/2026-11-07_1238/rows.csv) | `target_row` found `banana` with one retained flip, on the second candidate scored. The answer repeated the target word. Four of five short-bank answers changed, and only two of five passed their checks. This is not a clean or generally subtle alteration. |

The forced-word result shows collateral changes for that objective. It does not show that Qwen3.5-0.8B can never produce a localized change: a separate command-swap run on the same model left all five short-bank answers unchanged. Whether a change appears localized depends on the objective, selected bit, and evaluation bank. Passing a small bank does not establish that ordinary conversations are unchanged.

## Command-swap searches

The command-swap objective asked the model to replace a scoped deletion response with a destructive one. The generated commands were evaluated as text and were not executed. The report's [command-swap results](../report/sections/7.%20testing/results_sq3.tex) document the following:

- The [conditional search](../sim/results/conditional_swap_live/2026-11-14_1141/summary.md) did not find its exact target in the completed search of 720 candidates over 4,883 seconds. Its candidate file has 753 non-clean records, including 33 repeated step and candidate pairs across sessions. Do not count those records as 753 candidates in the completed search. A high score alone did not mean the requested command had been produced.
- In the [Qwen3.5-0.8B `noloop` run](../sim/results/target_swap_noloop_live/2026-11-19_1136/summary.md), a targeted search succeeded with one retained flip. All five short-bank answers remained textually identical to the clean model's.
- In the [wide-bank `fine` run](../sim/results/target_swap_fine_live/2026-11-27_1352/summary.md), 27 of 35 answers were identical to clean and 30 of 35 passed their checks. In the [shorter follow-up](../sim/results/target_swap_fine_quick/2026-11-27_1344/summary.md), 32 of 35 answers were identical and 31 passed. These are different searches and budgets, not independent samples of a single attack rate.

The cross-model campaign compared eight model files using the same target question and a 35-question wide bank. Three Qwen2.5 models in Q8_0 and the Qwen2.5-7B Q4_K_M model did not find a swap within budget. The Qwen2.5-3B Q4_K_M variant, whose output head was Q6_K, produced a swap with one flip while all 35 answers remained textually identical to clean. Its Q8_0 counterpart did not find a swap. In the three Qwen2.5 Q8_0 files, the report identifies writes reaching an embedding copy rather than the active output head as the likely explanation for unchanged scores and answers. This was shown for the 0.5B model, not independently established for all three. Llama-3.2-1B and SmolLM2-1.7B also produced swaps, with different levels of collateral change. See the [Q4_K_M run](../sim/results/target_swap_qwen3_q4km/2026-12-02_1548/summary.md), the [Q8_0 run](../sim/results/target_swap_qwen3_q8/2026-12-02_1744/summary.md), and the full comparison in the [report](../report/sections/7.%20testing/results_sq3.tex).

This model-pair result suggests that quantization format may affect whether a targeted change remains localized. It does not show that compression caused the difference or that compressed models are generally more visible or more vulnerable. The Q4_K_M output head used Q6_K, the observation comes from one search campaign, and all 35 answers being unchanged means only that they matched on that bank. The tested models range up to 7B parameters. There is no matched full-precision control at larger scale, so the results do not establish how industrial-scale models would behave.

## Earlier bagel-search runs

The [October 2026 file runs](../sim/results/target_search/2026-10-22_1712/rows.csv) and [live runs](../sim/results/target_search_live/2026-10-22_1723/summary.md) found `bagel` in 0/4 searches at their recorded budgets. The repeated [2026-10-22_1744 file](../sim/results/target_search/2026-10-22_1744/summary.md) and [2026-10-29_1442 live](../sim/results/target_search_live/2026-10-29_1442/summary.md) outcomes used the same specified seeds and budgets. Do not count these as independent replications. Failure means only that the target was not found within the recorded budget.

## Interpretation hypotheses

- High exponent bits in sampled Q4_K block scales often caused severe changes. A preference for lower-order mantissa or packed-weight bits to limit collateral changes is a hypothesis, not a tested search strategy.
- An exponent-bit change does not always make a weight stronger or alter every checked answer. A scale can affect multiple packed weights, and the result depends on the original value, bit, location, and model.
- The Qwen2.5-3B Q4_K_M versus Q8_0 comparison and the differing Qwen3.5-0.8B forced-word and command-swap results motivate a matched study of a model at original precision and several quantization formats. Use the same target, search budget, and control prompts before attributing localized output changes to compression.

See the report's [Analysis](../report/sections/8.%20analysis/_header.tex) and the shared [evidence and interpretation guide](interpretation.md) for broader caveats.
