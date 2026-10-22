# runtime_before_after / 2026-10-22_1744

Does a live bit-flip change the model's answers, and does undoing it really bring them back - without a reload?

Model `qwen3.5-0.8b`, backend `llamacpp` b11516, method `live_before_after`, attack `random_bits` (where: live), measures `prompt_bank`, `perf`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-10-22T17:44:26+0200 | Serratos | standard | AMD Ryzen 5 7600X 6-Core Processor | none | b11516 | 8b9b569+dirty | 25 | 0 |  |

## Progress

25 of 25 conditions done: 25 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | crashed | n_flips | n_exercised | n_tensors | before_n_correct | before_n_total | before_n_same_as_clean | before_n_errors | before_mean_tokens_per_s | before_tokens_per_s | before_perf_tokens | before_load_s | before_cpu_pct | before_rss_mb | before_sys_mem_used_mb | after_n_correct | after_n_total | after_n_same_as_clean | after_n_errors | after_mean_tokens_per_s | after_tokens_per_s | after_perf_tokens | after_load_s | after_cpu_pct | after_rss_mb | after_sys_mem_used_mb | restored_n_correct | restored_n_total | restored_n_same_as_clean | restored_n_errors | restored_mean_tokens_per_s | restored_tokens_per_s | restored_perf_tokens | restored_load_s | restored_cpu_pct | restored_rss_mb | restored_sys_mem_used_mb | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| num_flips=1 | 5 | 5 | 0 | 1 | 1 | 1 | 5 | 5 | 5 | 0 | 20.35 | 19.08 | 128 | 1.837 | 199 | 1156 | 2.332e+04 | 5 | 5 | 5 | 0 | 20.91 | 20.6 | 128 | 1.837 | 198.8 | 1212 | 2.346e+04 | 5 | 5 | 5 | 0 | 20.28 | 19.66 | 128 | 1.837 | 198.7 | 1247 | 2.348e+04 | 39.73 |
| num_flips=8 | 5 | 5 | 0 | 8 | 8 | 6.4 | 5 | 5 | 5 | 0 | 19.96 | 19.96 | 128 | 1.986 | 198 | 1156 | 2.351e+04 | 5 | 5 | 5 | 0 | 20.46 | 20.69 | 128 | 1.986 | 198.8 | 1236 | 2.348e+04 | 5 | 5 | 5 | 0 | 21.39 | 21.53 | 128 | 1.986 | 199.1 | 1279 | 2.366e+04 | 38.92 |
| num_flips=64 | 5 | 5 | 0 | 64 | 64 | 37.2 | 5 | 5 | 5 | 0 | 21.08 | 21.67 | 128 | 1.894 | 197.8 | 1156 | 2.354e+04 | 2.6 | 5 | 5 | 0 | 21.7 | 20.05 | 128 | 1.894 | 198.7 | 1242 | 2.32e+04 | 5 | 5 | 5 | 0 | 20.84 | 20.8 | 128 | 1.894 | 198.5 | 1371 | 2.322e+04 | 69.46 |
| num_flips=512 | 5 | 5 | 0 | 512 | 512 | 129.8 | 5 | 5 | 5 | 0 | 20.96 | 22.52 | 128 | 1.861 | 198.6 | 1156 | 2.373e+04 | 2.2 | 5 | 5 | 0 | 21.24 | 22.78 | 128 | 1.861 | 199.3 | 1243 | 2.349e+04 | 5 | 5 | 5 | 0 | 21.62 | 21.74 | 128 | 1.861 | 199.2 | 1384 | 2.357e+04 | 86.72 |
| baseline | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 5 | 5 | 0 | 19.54 | 20.85 | 128 | 2.268 | 200 | 1156 | 2.329e+04 | 5 | 5 | 5 | 0 | 22.74 | 20.96 | 128 | 2.268 | 198.7 | 1196 | 2.32e+04 | 5 | 5 | 5 | 0 | 21.93 | 21.78 | 128 | 2.268 | 199.2 | 1215 | 2.33e+04 | 36.64 |

## Conditions with no flips

5 of 5 identical to the clean reference (|mean KLD| <= 1e-05 and top-1 100 %, the same text, the same answers, where measured).

| sample_key | identical |
|---|---|
| baseline#001 | True |
| baseline#002 | True |
| baseline#003 | True |
| baseline#004 | True |
| baseline#005 | True |
