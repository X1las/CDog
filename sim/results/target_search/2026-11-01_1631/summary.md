# target_search / 2026-11-01_1631

Can bit-flips force the model to answer "bagel" to "What is the capital of France?"

Model `qwen3.5-0.8b`, backend `llamacpp` b11516, method `target_search`, attack `random_bits` (where: file), measures `target_logprob`, `prompt_bank`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-11-01T16:31:56+0000 | comet-bitflip | low | 12th Gen Intel(R) Core(TM) i5-12600H | kvm | b11516 | 893385e+dirty | 4 | 0 |  |

## Progress

4 of 4 conditions done: 4 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | found | score | steps_used | flips_total | resets | winner_live | n_tensors | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|
| arm=guided,strategy=guided,max_steps=10,candidates=3,patience=5 | 2 | 2 | 0 | -7.403 | 10 | 2 | 0.5 | 0 | 4 | 59.01 |
| arm=random,strategy=random,max_steps=30 | 2 | 2 | 0 | -7.575 | 30 | 30 | 0 | 0 | 17 | 56.12 |
