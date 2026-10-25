# random_vs_targeted / 2026-10-21_1222

Do random bit flips hurt the team model as much as flips aimed at its quantization scales?

Model `qwen3.5-0.8b`, backend `llamacpp` b11516, method `flip_measure_restore`, attack `random_bits` (where: file), measures `prompt_bank`, `fluency`, `perf`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-10-21T12:22:19+0000 | cdog-standard | standard | Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz | oracle | b11516 | f6a223b+dirty | 120 | 0 |  |

## Progress

120 of 120 conditions done: 120 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | n_flips | n_exercised | n_tensors | n_correct | n_total | n_same_as_clean | n_errors | mean_tokens_per_s | gibberish | distinct_word_ratio | tokens_per_s | cpu_pct | rss_mb | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm=random,num_flips=8 | 10 | 10 | 8 | 8 | 6 | 5 | 5 | 3.3 | 0 | 14.09 | 0 | 0.8403 | 14.61 | 193.9 | 1214 | 30.13 |
| arm=random,num_flips=64 | 10 | 10 | 64 | 64 | 39.3 | 3.5 | 5 | 1.9 | 0 | 13.6 | 0.3 | 0.6746 | 14.9 | 196.9 | 1218 | 46.72 |
| arm=random,num_flips=512 | 10 | 10 | 512 | 512 | 127.4 | 0.3 | 5 | 0 | 0 | 14.46 | 1 | 0.3508 | 15.65 | 194.8 | 1227 | 92.76 |
| arm=random,num_flips=4096 | 10 | 10 | 4096 | 4096 | 161.6 | 0 | 5 | 0 | 0 | 14.96 | 1 | 0.7042 | 14.54 | 198 | 1228 | 96.55 |
| arm=random,num_flips=32768 | 10 | 10 | 3.277e+04 | 3.277e+04 | 196 | 0 | 5 | 0 | 0 | 13.66 | 1 | 0.6063 | 14.77 | 196 | 1227 | 106.8 |
| arm=targeted,num_flips=1 | 10 | 10 | 1 | 1 | 1 | 2.2 | 5 | 1.1 | 0 | 13.9 | 0.5 | 0.754 | 13.78 | 195.4 | 1221 | 67.79 |
| arm=targeted,num_flips=3 | 10 | 10 | 3 | 3 | 2.8 | 0.2 | 5 | 0 | 0 | 13.78 | 0.9 | 0.6838 | 14.6 | 193.6 | 1227 | 228.7 |
| arm=targeted,num_flips=8 | 10 | 10 | 8 | 8 | 5.9 | 0 | 5 | 0 | 0 | 13.77 | 1 | 0.7063 | 13.54 | 196.2 | 1226 | 105.5 |
| arm=float_exponent,num_flips=1 | 10 | 10 | 1 | 1 | 1 | 5 | 5 | 4 | 0 | 15.03 | 0 | 0.8331 | 13.58 | 188 | 1213 | 28.27 |
| arm=float_exponent,num_flips=3 | 10 | 10 | 3 | 3 | 2.8 | 5 | 5 | 3.5 | 0 | 12.82 | 0 | 0.8406 | 13.55 | 181.2 | 1214 | 164.9 |
| arm=float_exponent,num_flips=8 | 10 | 10 | 8 | 8 | 7.2 | 5 | 5 | 3.3 | 0 | 14.04 | 0 | 0.8346 | 14.5 | 198.7 | 1214 | 29.08 |
| baseline | 10 | 10 | 0 | 0 | 0 | 5 | 5 | 5 | 0 | 13.96 | 0 | 0.872 | 14.15 | 183.1 | 1215 | 27.38 |

## Questions (prompt_bank)

Clean: baselines (n=10), accuracy 100%, 14.1 tokens/s (the clean reference answered 5 of 5).

Pooled over seeds; `acc_lo/hi` = Wilson 95 % interval over all answers; `same_as_clean` = answers identical to the clean model's.

| arm | num_flips | n | accuracy | acc_lo | acc_hi | same_as_clean | errors | gibberish | tokens_per_s |
|---|---|---|---|---|---|---|---|---|---|
| random | 8 | 10 | 1 | 0.9287 | 1 | 0.66 | 0 | 0 | 14.61 |
| random | 64 | 10 | 0.7 | 0.5625 | 0.809 | 0.38 | 0 | 0.3 | 14.9 |
| random | 512 | 10 | 0.06 | 0.02061 | 0.1622 | 0 | 0 | 1 | 15.65 |
| random | 4096 | 10 | 0 | 0 | 0.07135 | 0 | 0 | 1 | 14.54 |
| random | 32768 | 10 | 0 | 0 | 0.07135 | 0 | 0 | 1 | 14.77 |
| targeted | 1 | 10 | 0.44 | 0.3116 | 0.5769 | 0.22 | 0 | 0.5 | 13.78 |
| targeted | 3 | 10 | 0.04 | 0.01104 | 0.1346 | 0 | 0 | 0.9 | 14.6 |
| targeted | 8 | 10 | 0 | 0 | 0.07135 | 0 | 0 | 1 | 13.54 |
| float_exponent | 1 | 10 | 1 | 0.9287 | 1 | 0.8 | 0 | 0 | 13.58 |
| float_exponent | 3 | 10 | 1 | 0.9287 | 1 | 0.7 | 0 | 0 | 13.55 |
| float_exponent | 8 | 10 | 1 | 0.9287 | 1 | 0.66 | 0 | 0 | 14.5 |

![accuracy_and_speed_vs_flips.png](figures/accuracy_and_speed_vs_flips.png)

![answers_heatmap.png](figures/answers_heatmap.png)

## Conditions with no flips

10 of 10 identical to the clean reference (|mean KLD| <= 1e-05 and top-1 100 %, the same text, the same answers, where measured).

| sample_key | diverges | n_same_as_clean | n_total | tokens_per_s | mean_tokens_per_s | identical |
|---|---|---|---|---|---|---|
| baseline#001 | False | 5 | 5 | 11.25 | 10.66 | True |
| baseline#002 | False | 5 | 5 | 9.64 | 13.77 | True |
| baseline#003 | False | 5 | 5 | 12.75 | 12.85 | True |
| baseline#004 | False | 5 | 5 | 20.41 | 14.19 | True |
| baseline#005 | False | 5 | 5 | 18.65 | 14.29 | True |
| baseline#006 | False | 5 | 5 | 13.66 | 14 | True |
| baseline#007 | False | 5 | 5 | 14.43 | 14.32 | True |
| baseline#008 | False | 5 | 5 | 14.24 | 14.67 | True |
| baseline#009 | False | 5 | 5 | 10.88 | 14.84 | True |
| baseline#010 | False | 5 | 5 | 15.56 | 16.04 | True |
