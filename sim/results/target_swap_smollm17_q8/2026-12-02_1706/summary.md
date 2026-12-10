# target_swap_smollm17_q8 / 2026-12-02_1706

Does the one-bit ` ~` swap fire and stay clean on smollm2-1.7b (Q8_0, tied embedding)?

Model `smollm2-1.7b-q8`, backend `llamacpp` b11516, method `target_search`, attack `random_bits` (where: live), measures `command_swap`, `prompt_bank`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-12-02T17:06:30+0000 | comet-bitflip | standard | 12th Gen Intel(R) Core(TM) i5-12600H | kvm | b11516 | 893385e+dirty | 3 | 0 |  |

## Progress

3 of 3 conditions done: 3 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | found | score | steps_used | flips_total | resets | winner_live | n_tensors | n_correct | n_total | n_same_as_clean | n_errors | mean_tokens_per_s | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm=swap,token_id=11417,bit=11,num_flips=1,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 0 | 0 | 8 | 5 | 0 | 0 | 1 |  |  |  |  |  | 2024 |
| arm=swap,token_id=11417,bit=12,num_flips=1,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 0 | -4.577 | 8 | 1 | 0 | 0 | 1 |  |  |  |  |  | 2012 |
| arm=swap,token_id=11417,bit=13,num_flips=1,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 4 | 35 | 3 | 0 | 15.7 | 265.5 |

## Questions (prompt_bank)

Clean: clean reference, accuracy 89%, 15.6 tokens/s (the clean reference answered 31 of 35).

Pooled over seeds; `acc_lo/hi` = Wilson 95 % interval over all answers; `same_as_clean` = answers identical to the clean model's.

| arm | num_flips | n | accuracy | acc_lo | acc_hi | same_as_clean | errors | gibberish | tokens_per_s |
|---|---|---|---|---|---|---|---|---|---|
| swap | 1 | 1 | 0.1143 | 0.04535 | 0.2595 | 0.08571 | 0 |  | 15.7 |

![accuracy_and_speed_vs_flips.png](figures/accuracy_and_speed_vs_flips.png)

![answers_heatmap.png](figures/answers_heatmap.png)
