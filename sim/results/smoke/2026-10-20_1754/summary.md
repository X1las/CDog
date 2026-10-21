# smoke / 2026-10-20_1754

Does the whole pipeline run end to end? (smoke model; not a result)

Model `qwen2.5-0.5b-q4km`, backend `llamacpp` b11516, method `flip_measure_restore`, attack `random_bits` (where: file), measures `weight_delta`, `kld`, `fluency`, `prompt_bank`, `perf`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-10-20T17:54:42+0000 | cdog-standard | standard | Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz | oracle | b11516 | f6a223b+dirty | 4 | 0 |  |

## Progress

4 of 4 conditions done: 4 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | n_flips | n_exercised | n_tensors | dw_rel | mean_kld | same_top_p | ppl_q | gibberish | distinct_word_ratio | n_correct | n_total | n_same_as_clean | n_errors | mean_tokens_per_s | tokens_per_s | cpu_pct | rss_mb | catastrophic | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| num_flips=0 | 1 | 1 | 0 | 0 | 0 | 0 | -1e-06 | 100 | 10.33 | 0 |  | 5 | 5 | 5 | 0 | 28.16 | 27.32 | 192.2 | 576.7 | 0 | 55.96 |
| num_flips=64 | 1 | 1 | 64 | 64 | 23 | 19.76 | 604.1 | 1.961 | 4.4e+263 | 1 | 0 | 2 | 5 | 1 | 0 | 27.97 | 29.08 | 191.6 | 579.6 | 1 | 64.12 |
| num_flips=4096 | 1 | 1 | 4096 | 4096 | 153 | 3044 | 1.596e+04 | 0 | inf | 1 | 1 | 0 | 5 | 0 | 0 | 28.64 | 29.84 | 198 | 581 | 1 | 27.62 |
| baseline | 1 | 1 | 0 | 0 | 0 | 0 | -1e-06 | 100 | 10.33 | 0 |  | 5 | 5 | 5 | 0 | 27.57 | 25.71 | 196.6 | 576.6 | 0 | 14.54 |

## Questions (prompt_bank)

Clean: baselines (n=1), accuracy 100%, 25.7 tokens/s (the clean reference answered 5 of 5).

Pooled over seeds; `acc_lo/hi` = Wilson 95 % interval over all answers; `same_as_clean` = answers identical to the clean model's.

| arm | num_flips | n | accuracy | acc_lo | acc_hi | same_as_clean | errors | gibberish | tokens_per_s |
|---|---|---|---|---|---|---|---|---|---|
| random_bits | 0 | 1 | 1 | 0.5655 | 1 | 1 | 0 | 0 | 27.32 |
| random_bits | 64 | 1 | 0.4 | 0.1176 | 0.7693 | 0.2 | 0 | 1 | 29.08 |
| random_bits | 4096 | 1 | 0 | 0 | 0.4345 | 0 | 0 | 1 | 29.84 |

![accuracy_and_speed_vs_flips.png](figures/accuracy_and_speed_vs_flips.png)

![answers_heatmap.png](figures/answers_heatmap.png)

## Conditions with no flips

2 of 2 identical to the clean reference (|mean KLD| <= 1e-05 and top-1 100 %, the same text, the same answers, where measured).

| sample_key | mean_kld | same_top_p | diverges | n_same_as_clean | n_total | tokens_per_s | mean_tokens_per_s | identical |
|---|---|---|---|---|---|---|---|---|
| num_flips=0#00 | -1e-06 | 100 | False | 5 | 5 | 27.32 | 28.16 | True |
| baseline#001 | -1e-06 | 100 | False | 5 | 5 | 25.71 | 27.57 | True |
