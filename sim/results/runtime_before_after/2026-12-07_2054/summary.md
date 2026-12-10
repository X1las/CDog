# runtime_before_after / 2026-12-07_2054

Does a live bit-flip change the model's answers, and does undoing it really bring them back - without a reload?

Model `qwen3.5-0.8b`, backend `llamacpp` b11516, method `live_before_after`, attack `random_bits` (where: live), measures `prompt_bank`, `perf`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-12-07T20:54:08+0000 | cdog-standard | standard | Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz | oracle | b11516 | 72cdaf3+dirty | 25 | 0 |  |

## Progress

25 of 25 conditions done: 25 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | crashed | not_locatable | n_flips | n_exercised | n_tensors | before_n_correct | before_n_total | before_n_same_as_clean | before_n_errors | before_mean_tokens_per_s | before_tokens_per_s | before_perf_tokens | before_load_s | before_cpu_pct | before_rss_mb | before_sys_mem_used_mb | after_n_correct | after_n_total | after_n_same_as_clean | after_n_errors | after_mean_tokens_per_s | after_tokens_per_s | after_perf_tokens | after_load_s | after_cpu_pct | after_rss_mb | after_sys_mem_used_mb | restored_n_correct | restored_n_total | restored_n_same_as_clean | restored_n_errors | restored_mean_tokens_per_s | restored_tokens_per_s | restored_perf_tokens | restored_load_s | restored_cpu_pct | restored_rss_mb | restored_sys_mem_used_mb | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| num_flips=1 | 5 | 5 | 0 | 0 | 1 | 1 | 1 | 5 | 5 | 5 | 0 | 11.38 | 12.02 | 128 | 3.324 | 196.7 | 1175 | 2983 | 5 | 5 | 4.2 | 0 | 11.34 | 10.5 | 128 | 3.324 | 195.6 | 1231 | 3017 | 5 | 5 | 5 | 0 | 11.4 | 12.52 | 128 | 3.324 | 197.7 | 1266 | 3075 | 79.27 |
| num_flips=8 | 5 | 5 | 0 | 0 | 8 | 8 | 6.4 | 5 | 5 | 5 | 0 | 9.328 | 10.52 | 128 | 3.227 | 197.6 | 1176 | 3061 | 5 | 5 | 3.2 | 0 | 11.28 | 12.11 | 128 | 3.227 | 196.4 | 1256 | 3050 | 5 | 5 | 5 | 0 | 10.78 | 10.13 | 128 | 3.227 | 198 | 1300 | 3072 | 83.33 |
| num_flips=64 | 5 | 5 | 0 | 0 | 64 | 64 | 37.2 | 5 | 5 | 5 | 0 | 11.44 | 11.5 | 128 | 4.353 | 197.1 | 1174 | 2921 | 2.6 | 5 | 1 | 0 | 11.03 | 10.95 | 128 | 4.353 | 197.4 | 1262 | 3094 | 5 | 5 | 5 | 0 | 10.32 | 9.3 | 128 | 4.353 | 197.5 | 1388 | 3158 | 152.6 |
| num_flips=512 | 5 | 5 | 0 | 0 | 512 | 512 | 129.8 | 5 | 5 | 5 | 0 | 11.2 | 9.842 | 128 | 4.285 | 198.1 | 1175 | 2723 | 2.2 | 5 | 1.6 | 0 | 10.72 | 10.97 | 128 | 4.285 | 197.3 | 1265 | 2791 | 5 | 5 | 5 | 0 | 11.44 | 11.3 | 128 | 4.285 | 195.3 | 1409 | 2952 | 189.6 |
| baseline | 5 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 5 | 5 | 0 | 9.628 | 9.404 | 128 | 7.46 | 195.5 | 1175 | 3033 | 5 | 5 | 5 | 0 | 10.25 | 9.578 | 128 | 7.46 | 198.3 | 1215 | 3078 | 5 | 5 | 5 | 0 | 10.11 | 9.714 | 128 | 7.46 | 196.1 | 1235 | 3093 | 94.61 |

## Conditions with no flips

5 of 5 identical to the clean reference (|mean KLD| <= 1e-05 and top-1 100 %, the same text, the same answers, where measured).

| sample_key | identical |
|---|---|
| baseline#001 | True |
| baseline#002 | True |
| baseline#003 | True |
| baseline#004 | True |
| baseline#005 | True |
