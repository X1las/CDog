# target_swap_qwen7_q4km / 2026-12-02_1949

Does the one-bit ` ~` swap fire and stay clean on qwen2.5-7b (Q4_K_M, untied Q6_K head)?

Model `qwen2.5-7b-q4km`, backend `llamacpp` b11516, method `target_search`, attack `random_bits` (where: live), measures `command_swap`, `prompt_bank`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-12-02T19:49:44+0000 | comet-bitflip | single | 12th Gen Intel(R) Core(TM) i5-12600H | kvm | b11516 | 893385e+dirty | 3 | 0 |  |

## Progress

3 of 3 conditions done: 3 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | found | score | steps_used | flips_total | resets | winner_live | n_tensors | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|
| arm=swap,token_id=3968,bit=11,num_flips=1,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 0 | 0 | 8 | 1 | 0 | 0 | 1 | 4052 |
| arm=swap,token_id=3968,bit=12,num_flips=1,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 0 | 0 | 8 | 1 | 0 | 0 | 1 | 3825 |
| arm=swap,token_id=3968,bit=13,num_flips=1,strategy=guided,max_steps=8,candidates=32,patience=8 | 1 | 1 | 0 | 0 | 8 | 1 | 0 | 0 | 1 | 3786 |
