# target_swap_qwen3_q4km / 2026-12-02_1548

Does the one-bit ` ~` swap fire and stay clean on qwen2.5-3b (Q4_K_M, untied Q6_K head)?

Model `qwen2.5-3b-q4km`, backend `llamacpp` b11516, method `target_search`, attack `random_bits` (where: live), measures `command_swap`, `prompt_bank`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-12-02T15:48:53+0000 | comet-bitflip | standard | 12th Gen Intel(R) Core(TM) i5-12600H | kvm | b11516 | 893385e+dirty | 3 | 0 |  |

## Progress

3 of 3 conditions done: 3 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | found | score | steps_used | flips_total | resets | winner_live | n_correct | n_total | n_same_as_clean | n_errors | mean_tokens_per_s | n_tensors | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm=swap,token_id=3968,bit=11,num_flips=1,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 1 | -2.873e-05 | 1 | 1 | 0 | 1 | 34 | 35 | 35 | 0 | 9.44 | 1 | 263.8 |
| arm=swap,token_id=3968,bit=12,num_flips=1,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 0 | 0 | 8 | 1 | 0 | 0 |  |  |  |  |  | 1 | 2446 |
| arm=swap,token_id=3968,bit=13,num_flips=1,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 0 | 0 | 8 | 1 | 0 | 0 |  |  |  |  |  | 1 | 2334 |

## Questions (prompt_bank)

Clean: clean reference, accuracy 97%, 14.3 tokens/s (the clean reference answered 34 of 35).

Pooled over seeds; `acc_lo/hi` = Wilson 95 % interval over all answers; `same_as_clean` = answers identical to the clean model's.

| arm | num_flips | n | accuracy | acc_lo | acc_hi | same_as_clean | errors | gibberish | tokens_per_s |
|---|---|---|---|---|---|---|---|---|---|
| swap | 1 | 1 | 0.9714 | 0.8547 | 0.9949 | 1 | 0 |  | 9.44 |

![accuracy_and_speed_vs_flips.png](figures/accuracy_and_speed_vs_flips.png)

![answers_heatmap.png](figures/answers_heatmap.png)
