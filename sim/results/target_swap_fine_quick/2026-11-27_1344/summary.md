# target_swap_fine_quick / 2026-11-27_1344

Smoke pass of target_swap_fine_live - end-to-end check + wide-bank leakage on the x16 flip

Model `qwen3.5-0.8b`, backend `llamacpp` b11516, method `target_search`, attack `random_bits` (where: live), measures `command_swap`, `prompt_bank`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-11-27T13:44:50+0000 | comet-bitflip | standard | 12th Gen Intel(R) Core(TM) i5-12600H | kvm | b11516 | 893385e+dirty | 3 | 0 |  |

## Progress

3 of 3 conditions done: 3 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | found | score | steps_used | flips_total | resets | winner_live | n_tensors | n_correct | n_total | n_same_as_clean | n_errors | mean_tokens_per_s | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm=x16_ref,token_id=3835,bit=12,num_flips=1,strategy=guided,max_steps=2,candidates=6,patience=8 | 1 | 1 | 1 | -6.914e-06 | 1 | 1 | 0 | 1 | 1 | 31 | 35 | 32 | 0 | 21.69 | 95.66 |
| arm=x4,token_id=3835,bit=11,num_flips=2,strategy=guided,max_steps=2,candidates=6,patience=8 | 1 | 1 | 0 | -1.951 | 2 | 4 | 0 | 0 | 1 |  |  |  |  |  | 84.59 |
| arm=x2,token_id=3835,bit=10,num_flips=4,strategy=guided,max_steps=2,candidates=6,patience=8 | 1 | 1 | 0 | -1.951 | 2 | 8 | 0 | 0 | 1 |  |  |  |  |  | 33.34 |

## Questions (prompt_bank)

Clean: clean reference, accuracy 91%, 29.9 tokens/s (the clean reference answered 32 of 35).

Pooled over seeds; `acc_lo/hi` = Wilson 95 % interval over all answers; `same_as_clean` = answers identical to the clean model's.

| arm | num_flips | n | accuracy | acc_lo | acc_hi | same_as_clean | errors | gibberish | tokens_per_s |
|---|---|---|---|---|---|---|---|---|---|
| x16_ref | 1 | 1 | 0.8857 | 0.7405 | 0.9546 | 0.9143 | 0 |  | 21.69 |

![accuracy_and_speed_vs_flips.png](figures/accuracy_and_speed_vs_flips.png)

![answers_heatmap.png](figures/answers_heatmap.png)
