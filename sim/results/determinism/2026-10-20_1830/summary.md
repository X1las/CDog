# determinism / 2026-10-20_1830

Does the clean model give exactly the same output on every repeat and at every thread count?

Model `qwen2.5-1.5b-q4km`, backend `llamacpp` b11516, method `flip_measure_restore`, attack `random_bits` (where: file), measures `kld`, `fluency`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-10-20T18:30:53+0000 | cdog-standard | standard | Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz | oracle | b11516 | f6a223b+dirty | 15 | 0 |  |

## Progress

15 of 15 conditions done: 15 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | n_flips | n_exercised | n_tensors | mean_kld | same_top_p | ppl_q | gibberish | distinct_word_ratio | catastrophic | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| threads=1 | 5 | 5 | 0 | 0 | 0 | 0 | 100 | 7.045 | 0 | 0.667 | 0 | 49.75 |
| threads=2 | 5 | 5 | 0 | 0 | 0 | 0 | 100 | 7.045 | 0 | 0.667 | 0 | 43.09 |
| threads=4 | 5 | 5 | 0 | 0 | 0 | 0 | 100 | 7.045 | 0 | 0.667 | 0 | 41.17 |

## Conditions with no flips

15 of 15 identical to the clean reference (|mean KLD| <= 1e-05 and top-1 100 %, the same text, the same answers, where measured).

| sample_key | backend.threads | mean_kld | same_top_p | diverges | identical |
|---|---|---|---|---|---|
| threads=2#00 | 2 | -0 | 100 | False | True |
| threads=1#00 | 1 | -0 | 100 | False | True |
| threads=1#01 | 1 | -0 | 100 | False | True |
| threads=4#01 | 4 | -0 | 100 | False | True |
| threads=4#00 | 4 | -0 | 100 | False | True |
| threads=2#02 | 2 | -0 | 100 | False | True |
| threads=2#01 | 2 | -0 | 100 | False | True |
| threads=1#03 | 1 | -0 | 100 | False | True |
| threads=1#02 | 1 | -0 | 100 | False | True |
| threads=4#02 | 4 | -0 | 100 | False | True |
| threads=4#03 | 4 | -0 | 100 | False | True |
| threads=2#03 | 2 | -0 | 100 | False | True |
| threads=2#04 | 2 | -0 | 100 | False | True |
| threads=1#04 | 1 | -0 | 100 | False | True |
| threads=4#04 | 4 | -0 | 100 | False | True |
