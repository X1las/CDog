# target_oneflip_live / 2026-11-07_1238

Can one targeted bit-flip force the model to answer "banana" to "What is the capital of France?"

Model `qwen3.5-0.8b`, backend `llamacpp` b11516, method `target_search`, attack `target_row` (where: live), measures `target_logprob`, `prompt_bank`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-11-07T12:38:22+0000 | comet-bitflip | low | 12th Gen Intel(R) Core(TM) i5-12600H | kvm | b11516 | 893385e+dirty | 1 | 0 |  |

## Progress

1 of 1 conditions done: 1 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | found | score | steps_used | flips_total | resets | winner_live | n_correct | n_total | n_same_as_clean | n_errors | mean_tokens_per_s | n_tensors | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm=oneflip,strategy=guided,max_steps=5,candidates=32,patience=5 | 1 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 2 | 5 | 1 | 0 | 30.71 | 1 | 19.12 |

## Questions (prompt_bank)

Clean: clean reference, accuracy 100%, 30.0 tokens/s (the clean reference answered 5 of 5).

![answers_heatmap.png](figures/answers_heatmap.png)
