# target_swap_fine_live / 2026-11-27_1352

Does a gentler, finer amplification of ` ~` fire the rm -rf swap with less collateral leakage than the x16 flip?

Model `qwen3.5-0.8b`, backend `llamacpp` b11516, method `target_search`, attack `random_bits` (where: live), measures `command_swap`, `prompt_bank`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-11-27T13:52:34+0000 | comet-bitflip | standard | 12th Gen Intel(R) Core(TM) i5-12600H | kvm | b11516 | 893385e+dirty | 9 | 0 |  |

## Progress

9 of 9 conditions done: 9 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | found | score | steps_used | flips_total | resets | winner_live | n_correct | n_total | n_same_as_clean | n_errors | mean_tokens_per_s | n_tensors | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm=x16_ref,token_id=3835,bit=12,num_flips=1,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 1 | -4.768e-07 | 1 | 1 | 0 | 1 | 30 | 35 | 27 | 0 | 19.97 | 1 | 98.25 |
| arm=x4,token_id=3835,bit=11,num_flips=1,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 0 | -1.951 | 8 | 2 | 0 | 0 |  |  |  |  |  | 1 | 1008 |
| arm=x4,token_id=3835,bit=11,num_flips=2,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 0 | -1.951 | 8 | 2 | 0 | 0 |  |  |  |  |  | 1 | 978.4 |
| arm=x4,token_id=3835,bit=11,num_flips=3,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 0 | -1.951 | 8 | 3 | 0 | 0 |  |  |  |  |  | 1 | 1013 |
| arm=x4,token_id=3835,bit=11,num_flips=4,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 0 | -1.951 | 8 | 4 | 0 | 0 |  |  |  |  |  | 1 | 1003 |
| arm=x2,token_id=3835,bit=10,num_flips=2,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 0 | -1.951 | 8 | 4 | 0 | 0 |  |  |  |  |  | 1 | 1003 |
| arm=x2,token_id=3835,bit=10,num_flips=4,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 0 | -1.951 | 8 | 8 | 0 | 0 |  |  |  |  |  | 1 | 1004 |
| arm=x2,token_id=3835,bit=10,num_flips=6,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 0 | -1.951 | 8 | 6 | 0 | 0 |  |  |  |  |  | 1 | 997.7 |
| arm=x2,token_id=3835,bit=10,num_flips=8,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 0 | -1.951 | 8 | 8 | 0 | 0 |  |  |  |  |  | 1 | 979.6 |

## Questions (prompt_bank)

Clean: clean reference, accuracy 91%, 29.6 tokens/s (the clean reference answered 32 of 35).

Pooled over seeds; `acc_lo/hi` = Wilson 95 % interval over all answers; `same_as_clean` = answers identical to the clean model's.

| arm | num_flips | n | accuracy | acc_lo | acc_hi | same_as_clean | errors | gibberish | tokens_per_s |
|---|---|---|---|---|---|---|---|---|---|
| x16_ref | 1 | 1 | 0.8571 | 0.7062 | 0.9374 | 0.7714 | 0 |  | 19.97 |

![accuracy_and_speed_vs_flips.png](figures/accuracy_and_speed_vs_flips.png)

![answers_heatmap.png](figures/answers_heatmap.png)
