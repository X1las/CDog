# target_search_live / 2026-11-01_1654

Can live-memory bit-flips force the model to answer "bagel" to "What is the capital of France?"

Model `qwen3.5-0.8b`, backend `llamacpp` b11516, method `target_search`, attack `random_bits` (where: live), measures `target_logprob`, `prompt_bank`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-11-01T16:54:37+0000 | comet-bitflip | low | 12th Gen Intel(R) Core(TM) i5-12600H | kvm | b11516 | 893385e+dirty | 4 | 0 |  |

## Progress

4 of 4 conditions done: 4 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | found | score | steps_used | flips_total | resets | winner_live | n_tensors | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|
| arm=guided,strategy=guided,max_steps=40,candidates=6,patience=8 | 2 | 2 | 0 | -7.31 | 40 | 3 | 2 | 0 | 3 | 203.2 |
| arm=random,strategy=random,max_steps=120 | 2 | 2 | 0 | -7.285 | 120 | 120 | 0 | 0 | 65.5 | 123.2 |
