# v1_smoke_flip / 2026-10-20_1839

Does sim v1's smoke flip still break the model, at the same address, every time?

Model `qwen2.5-1.5b-q4km`, backend `llamacpp` b11516, method `flip_measure_restore`, attack `block_field` (where: file), measures `weight_delta`, `kld`, `fluency`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-10-20T18:39:19+0000 | cdog-standard | standard | Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz | oracle | b11516 | f6a223b+dirty | 3 | 0 |  |

## Progress

3 of 3 conditions done: 3 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | n_flips | n_exercised | n_tensors | dw_rel | mean_kld | same_top_p | ppl_q | gibberish | distinct_word_ratio | catastrophic | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 3 | 3 | 1 | 1 | 1 | 1.403e+05 | 14.96 | 0 | 2.096e+07 | 1 | 1 | 1 | 36.82 |
