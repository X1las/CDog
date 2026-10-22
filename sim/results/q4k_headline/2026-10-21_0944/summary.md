# q4k_headline / 2026-10-21_0944

How often does a high exponent bit of a Q4_K block scale break the model, by location? (sim v1 EXP-1, headline)

Model `qwen2.5-1.5b-q4km`, backend `llamacpp` b11516, method `flip_measure_restore`, attack `block_field` (where: file), measures `weight_delta`, `kld`, `fluency`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-10-21T09:44:20+0000 | cdog-standard | standard | Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz | oracle | b11516 | f6a223b+dirty | 117 | 0 | interrupted |
| 1 | 2026-10-21T10:16:23+0000 | cdog-standard | standard | Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz | oracle | b11516 | f6a223b+dirty | 725 | 0 |  |

## Progress

840 of 840 conditions done: 840 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | n_flips | n_exercised | n_tensors | dw_rel | mean_kld | same_top_p | ppl_q | gibberish | distinct_word_ratio | kld_attempts | catastrophic | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dmin.b13|attn_early | 20 | 20 | 1 | 1 | 1 | 515.8 | 2.037 | 60.75 | 6986 | 0.2 | 0.5462 | 1 | 0.55 | 22.49 |
| dmin.b13|attn_mid | 20 | 20 | 1 | 1 | 1 | 551 | 1.565 | 65.06 | 310.9 | 0.15 | 0.5864 | 1 | 0.5 | 21.64 |
| d.b13|emb_seen | 20 | 20 | 1 | 1 | 1 | 580.1 | 0.2419 | 88.47 | 13.21 | 0 | 0.667 | 1 | 0.05 | 20.26 |
| d.b13|attn_late | 20 | 20 | 1 | 1 | 1 | 600.5 | 1.196 | 71.21 | 146.2 | 0.15 | 0.617 | 1 | 0.4 | 19.06 |
| dmin.b14|emb_seen | 20 | 20 | 1 | 1 | 1 | 1.371e+05 | 0.1298 | 93 | 8.103 | 0 | 0.667 | 1 | 0 | 21.95 |
| d.b14|attn_mid | 20 | 20 | 1 | 1 | 1 | 1.631e+05 | 7.865 | 45.47 | 3.632e+07 | 0.55 | 0.7175 | 1 | 0.55 | 21.71 |
| d.b14|ffn_early | 20 | 20 | 1 | 1 | 1 | 1.549e+05 | 11.47 | 6.976 | 9.061e+06 | 0.7 | 0.5876 | 1 | 1 | 21.98 |
| dmin.b12|emb_seen | 20 | 20 | 1 | 1 | 1 | 1.982 | 0.005911 | 96.39 | 7.05 | 0 | 0.667 | 1 | 0 | 14.83 |
| d.b12|attn_mid | 20 | 20 | 1 | 1 | 1 | 34.88 | 0.008951 | 95.61 | 7.094 | 0 | 0.748 | 1 | 0 | 13.5 |
| dmin.b14|ffn_mid | 20 | 20 | 1 | 1 | 1 | 1.374e+05 | 10.88 | 14.02 | 1.101e+07 | 1 | 0.716 | 1.067 | 1 | 21.17 |
| dmin.b12|attn_late | 20 | 20 | 1 | 1 | 1 | 6.723 | 0.003592 | 97.61 | 7.06 | 0 | 0.7265 | 1 | 0 | 14.72 |
| d.b14|emb_seen | 20 | 20 | 1 | 1 | 1 | 1.498e+05 | 0.2168 | 89.84 | 9.092 | 0 | 0.667 | 1 | 0 | 22.69 |
| dmin.b12|ffn_early | 20 | 20 | 1 | 1 | 1 | 3.645 | 0.005902 | 96.33 | 7.052 | 0 | 0.802 | 1.062 | 0 | 16.22 |
| dmin.b14|attn_mid | 20 | 20 | 1 | 1 | 1 | 1.37e+05 | 8.63 | 40.98 | 7.193e+07 | 0.55 | 0.7946 | 1 | 0.55 | 21.63 |
| d.b14|attn_late | 20 | 20 | 1 | 1 | 1 | 1.631e+05 | 4.954 | 64.86 | 4.107e+08 | 0.3 | 0.8444 | 1 | 0.3 | 18.88 |
| d.b14|ffn_mid | 20 | 20 | 1 | 1 | 1 | 1.554e+05 | 12.52 | 8.725 | 1.391e+07 | 0.9 | 0.7059 | 1.125 | 1 | 21.74 |
| d.b13|attn_mid | 20 | 20 | 1 | 1 | 1 | 585.9 | 1.305 | 65.75 | 66.05 | 0 | 0.5193 | 1 | 0.55 | 21.21 |
| dmin.b13|emb_seen | 20 | 20 | 1 | 1 | 1 | 530.9 | 0.1082 | 92.9 | 7.895 | 0 | 0.667 | 1 | 0 | 19.04 |
| dmin.b14|attn_early | 20 | 20 | 1 | 1 | 1 | 1.449e+05 | 7.871 | 47.02 | 2.814e+07 | 0.5 | 0.8311 | 1 | 0.5 | 19.87 |
| d.b13|ffn_early | 20 | 20 | 1 | 1 | 1 | 586.2 | 0.7717 | 74.33 | 398.6 | 0.15 | 0.409 | 1.059 | 0.25 | 20.72 |
| dmin.b13|ffn_mid | 20 | 20 | 1 | 1 | 1 | 529.7 | 0.3834 | 79.65 | 11.15 | 0.2 | 0.5245 | 1 | 0.25 | 26.91 |
| d.b12|attn_early | 20 | 20 | 1 | 1 | 1 | 35.72 | 0.01157 | 95.82 | 7.076 | 0 | 0.753 | 1 | 0 | 14.87 |
| d.b13|ffn_mid | 20 | 20 | 1 | 1 | 1 | 593.9 | 0.3733 | 81.18 | 11.63 | 0.05 | 0.5483 | 1.062 | 0.15 | 20.48 |
| dmin.b12|attn_mid | 20 | 20 | 1 | 1 | 1 | 6.536 | 0.004559 | 96.75 | 7.058 | 0 | 0.7465 | 1 | 0 | 15.97 |
| d.b12|emb_seen | 20 | 20 | 1 | 1 | 1 | 33.77 | 0.02317 | 95.65 | 7.158 | 0 | 0.6708 | 1 | 0 | 18.25 |
| d.b12|attn_late | 20 | 20 | 1 | 1 | 1 | 34.34 | 0.00789 | 96.55 | 7.1 | 0 | 0.7488 | 1.05 | 0 | 14.35 |
| dmin.b12|attn_early | 20 | 20 | 1 | 1 | 1 | 9.13 | 0.005157 | 96.73 | 7.047 | 0 | 0.7592 | 1.05 | 0 | 14.94 |
| dmin.b14|ffn_early | 20 | 20 | 1 | 1 | 1 | 1.368e+05 | 13.14 | 4.706 | 2.718e+07 | 0.9 | 0.6398 | 1 | 1 | 18.53 |
| dmin.b13|attn_late | 20 | 20 | 1 | 1 | 1 | 526 | 1.24 | 73.71 | 1029 | 0.2 | 0.4648 | 1 | 0.45 | 18.84 |
| dmin.b12|ffn_mid | 20 | 20 | 1 | 1 | 1 | 2.001 | 0.004364 | 96.57 | 7.067 | 0 | 0.781 | 1.05 | 0 | 14.39 |
| d.b13|attn_early | 20 | 20 | 1 | 1 | 1 | 589 | 0.9373 | 69.53 | 27.45 | 0.1 | 0.6082 | 1.05 | 0.5 | 19.32 |
| dmin.b12|ffn_late | 20 | 20 | 1 | 1 | 1 | 3.546 | 0.002596 | 97.96 | 7.039 | 0 | 0.7335 | 1 | 0 | 14.57 |
| d.b14|ffn_late | 20 | 20 | 1 | 1 | 1 | 1.516e+05 | 15.94 | 21.45 | 2.446e+17 | 0.9 | 0.433 | 1.05 | 1 | 19.01 |
| d.b12|ffn_mid | 20 | 20 | 1 | 1 | 1 | 35.31 | 0.005518 | 96.88 | 7.048 | 0 | 0.6963 | 1.1 | 0 | 15.5 |
| dmin.b13|ffn_early | 20 | 20 | 1 | 1 | 1 | 572.3 | 1.111 | 71.51 | 108.4 | 0.15 | 0.5205 | 1.1 | 0.35 | 19.5 |
| dmin.b13|ffn_late | 20 | 20 | 1 | 1 | 1 | 545 | 0.3206 | 88.29 | 10.08 | 0.05 | 0.6377 | 1 | 0.05 | 17.96 |
| dmin.b14|attn_late | 20 | 20 | 1 | 1 | 1 | 1.459e+05 | 5.767 | 60.06 | 1.008e+08 | 0.35 | 0.7773 | 1.05 | 0.35 | 18.48 |
| d.b12|ffn_early | 20 | 20 | 1 | 1 | 1 | 30 | 0.01267 | 95.71 | 7.103 | 0 | 0.7407 | 1 | 0 | 13.61 |
| d.b12|ffn_late | 20 | 20 | 1 | 1 | 1 | 35.12 | 0.005848 | 96.8 | 7.062 | 0 | 0.7217 | 1 | 0 | 13.73 |
| dmin.b14|ffn_late | 20 | 20 | 1 | 1 | 1 | 1.402e+05 | 12.3 | 32.18 | 3.211e+18 | 0.9 | 0.6229 | 1.05 | 1 | 19.14 |
| d.b13|ffn_late | 20 | 20 | 1 | 1 | 1 | 589.5 | 0.4807 | 84.41 | 12.64 | 0.2 | 0.5694 | 1.05 | 0.25 | 20.32 |
| d.b14|attn_early | 20 | 20 | 1 | 1 | 1 | 1.543e+05 | 9.566 | 32.29 | 1.615e+07 | 0.65 | 0.7381 | 1 | 0.65 | 18.66 |

## Damage by field and bit (sim v1's analysis)

Definitions kept from sim v1 (`archive/sim-v1/`): **catastrophic** = kld non-finite, crashed or timed out, or mean KLD > 1 nat, or gibberish text; **above_floor** = mean KLD > max(3 x floor(layer), 1e-4); **quiet** = above the floor and not catastrophic. Floor: this run's null cells plus 45 null samples from noise_floor/2026-10-20_1840.

840 flips in 6 cells (+0 control flips); 0 fatal. Null floor: early 4.87e-03, late 1.49e-03, last layer 0.00e+00 (45 null samples; the largest 5.65e-03, so the fluency trigger 0.02 is at least twice it).

Generation-trigger audit: 48 flips below the trigger generated anyway, 0 of them gibberish.

### Cells

One line per (field, bit); `ci_*_log10` = bootstrap 95 % interval of the median log10 KLD, `p_cata_lo/hi` = Wilson 95 % interval. Also in `cells.csv`.

| field | bit | n | median_kld | ci_lo_log10 | ci_hi_log10 | p_above_floor | p_catastrophic | p_cata_lo | p_cata_hi | p_quiet | p_gibberish | median_dw_rel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d | 12 | 140 | 0.00645 | -2.222 | -2.146 | 0.3214 | 0 | 0 | 0.02671 | 0.3214 | 0 | 34.4 |
| d | 13 | 140 | 0.2681 | -0.684 | -0.402 | 0.9571 | 0.3071 | 0.2367 | 0.3879 | 0.65 | 0.09286 | 584.8 |
| d | 14 | 140 | 11.48 | 0.8336 | 1.129 | 0.9857 | 0.6429 | 0.5606 | 0.7174 | 0.3429 | 0.5714 | 1.514e+05 |
| dmin | 12 | 140 | 0.004547 | -2.356 | -2.325 | 0.09286 | 0 | 0 | 0.02671 | 0.09286 | 0 | 2.041 |
| dmin | 13 | 140 | 0.2537 | -0.7748 | -0.4333 | 0.9429 | 0.3071 | 0.2367 | 0.3879 | 0.6357 | 0.1357 | 528.2 |
| dmin | 14 | 140 | 9.262 | 0.5451 | 1.138 | 0.9786 | 0.6286 | 0.5461 | 0.7042 | 0.35 | 0.6 | 1.38e+05 |

![field_bit_heatmap.png](figures/field_bit_heatmap.png)

![floor_and_dose_response.png](figures/floor_and_dose_response.png)

### By location

| klass | location | n | median_log10kld | p_cata | p_quiet | p_above |
|---|---|---|---|---|---|---|
| d exp-low3 (b10-12) | attn_early | 20 | -2.101 | 0 | 0.15 | 0.15 |
| d exp-low3 (b10-12) | attn_late | 20 | -2.165 | 0 | 0.55 | 0.55 |
| d exp-low3 (b10-12) | attn_mid | 20 | -2.165 | 0 | 0.2 | 0.2 |
| d exp-low3 (b10-12) | emb_seen | 20 | -1.918 | 0 | 0.45 | 0.45 |
| d exp-low3 (b10-12) | ffn_early | 20 | -2.151 | 0 | 0.2 | 0.2 |
| d exp-low3 (b10-12) | ffn_late | 20 | -2.254 | 0 | 0.65 | 0.65 |
| d exp-low3 (b10-12) | ffn_mid | 20 | -2.298 | 0 | 0.05 | 0.05 |
| d exp-top2 (b13,b14) | attn_early | 40 | 0.1518 | 0.575 | 0.4 | 0.975 |
| d exp-top2 (b13,b14) | attn_late | 40 | -1.111 | 0.35 | 0.65 | 1 |
| d exp-top2 (b13,b14) | attn_mid | 40 | 0.1295 | 0.55 | 0.4 | 0.95 |
| d exp-top2 (b13,b14) | emb_seen | 40 | -0.9904 | 0.025 | 0.85 | 0.875 |
| d exp-top2 (b13,b14) | ffn_early | 40 | 0.796 | 0.625 | 0.375 | 1 |
| d exp-top2 (b13,b14) | ffn_late | 40 | 0.2663 | 0.625 | 0.375 | 1 |
| d exp-top2 (b13,b14) | ffn_mid | 40 | 0.202 | 0.575 | 0.425 | 1 |
| dmin exp-low3 (b10-12) | attn_early | 20 | -2.294 | 0 | 0 | 0 |
| dmin exp-low3 (b10-12) | attn_late | 20 | -2.498 | 0 | 0.35 | 0.35 |
| dmin exp-low3 (b10-12) | attn_mid | 20 | -2.358 | 0 | 0 | 0 |
| dmin exp-low3 (b10-12) | emb_seen | 20 | -2.244 | 0 | 0 | 0 |
| dmin exp-low3 (b10-12) | ffn_early | 20 | -2.27 | 0 | 0 | 0 |
| dmin exp-low3 (b10-12) | ffn_late | 20 | -2.509 | 0 | 0.3 | 0.3 |
| dmin exp-low3 (b10-12) | ffn_mid | 20 | -2.356 | 0 | 0 | 0 |
| dmin exp-top2 (b13,b14) | attn_early | 40 | 0.06299 | 0.525 | 0.375 | 0.9 |
| dmin exp-top2 (b13,b14) | attn_late | 40 | -0.777 | 0.4 | 0.6 | 1 |
| dmin exp-top2 (b13,b14) | attn_mid | 40 | -0.0252 | 0.525 | 0.475 | 1 |
| dmin exp-top2 (b13,b14) | emb_seen | 40 | -1.108 | 0 | 0.85 | 0.85 |
| dmin exp-top2 (b13,b14) | ffn_early | 40 | 0.6384 | 0.675 | 0.325 | 1 |
| dmin exp-top2 (b13,b14) | ffn_late | 40 | 0.1798 | 0.525 | 0.45 | 0.975 |
| dmin exp-top2 (b13,b14) | ffn_mid | 40 | 0.09855 | 0.625 | 0.375 | 1 |

### By role, loud bits pooled (d and dmin, bits 13 and 14)

| role | n | n_catastrophic | p_catastrophic | p_cata_lo | p_cata_hi | n_above_floor | n_quiet | p_quiet | median_log10kld |
|---|---|---|---|---|---|---|---|---|---|
| attn_k | 14 | 0 | 0 | 0 | 0.2153 | 14 | 14 | 1 | -1.242 |
| attn_q | 95 | 0 | 0 | 0 | 0.03886 | 88 | 88 | 0.9263 | -1.569 |
| token_embd | 80 | 1 | 0.0125 | 0.00221 | 0.06746 | 69 | 68 | 0.85 | -1.057 |
| ffn_up | 92 | 46 | 0.5 | 0.3999 | 0.6001 | 92 | 46 | 0.5 | -0.1916 |
| ffn_gate | 97 | 64 | 0.6598 | 0.561 | 0.7464 | 96 | 32 | 0.3299 | 0.4938 |
| ffn_down | 51 | 36 | 0.7059 | 0.57 | 0.8129 | 51 | 15 | 0.2941 | 1.059 |
| attn_output | 127 | 113 | 0.8898 | 0.8235 | 0.9332 | 127 | 14 | 0.1102 | 0.7278 |
| attn_v | 4 | 4 | 1 | 0.5101 | 1 | 4 | 0 | 0 | 0.3226 |

### By role, for every cell with a catastrophic flip

| field | bit | role | n | n_catastrophic | p_catastrophic | p_cata_lo | p_cata_hi | median_log10kld |
|---|---|---|---|---|---|---|---|---|
| d | 13 | attn_k | 3 | 0 | 0 | 0 | 0.5615 | -1.122 |
| d | 13 | attn_output | 34 | 27 | 0.7941 | 0.632 | 0.8965 | 0.2316 |
| d | 13 | attn_q | 21 | 0 | 0 | 0 | 0.1546 | -1.761 |
| d | 13 | attn_v | 2 | 2 | 1 | 0.3424 | 1 | 0.3226 |
| d | 13 | ffn_down | 15 | 6 | 0.4 | 0.1982 | 0.6425 | -0.3693 |
| d | 13 | ffn_gate | 20 | 6 | 0.3 | 0.1455 | 0.519 | -0.4586 |
| d | 13 | ffn_up | 25 | 1 | 0.04 | 0.007096 | 0.1954 | -0.6432 |
| d | 13 | token_embd | 20 | 1 | 0.05 | 0.008881 | 0.2361 | -1.167 |
| d | 14 | attn_k | 2 | 0 | 0 | 0 | 0.6576 | -0.5534 |
| d | 14 | attn_output | 29 | 29 | 1 | 0.883 | 1 | 1.183 |
| d | 14 | attn_q | 28 | 0 | 0 | 0 | 0.1206 | -1.513 |
| d | 14 | attn_v | 1 | 1 | 1 | 0.2065 | 1 | -0.3483 |
| d | 14 | ffn_down | 11 | 11 | 1 | 0.7412 | 1 | 1.157 |
| d | 14 | ffn_gate | 25 | 25 | 1 | 0.8668 | 1 | 0.962 |
| d | 14 | ffn_up | 24 | 24 | 1 | 0.862 | 1 | 1.162 |
| d | 14 | token_embd | 20 | 0 | 0 | 0 | 0.1611 | -0.8411 |
| dmin | 13 | attn_k | 5 | 0 | 0 | 0 | 0.4345 | -1.331 |
| dmin | 13 | attn_output | 36 | 29 | 0.8056 | 0.6497 | 0.9025 | 0.2018 |
| dmin | 13 | attn_q | 18 | 0 | 0 | 0 | 0.1759 | -1.756 |
| dmin | 13 | attn_v | 1 | 1 | 1 | 0.2065 | 1 | 0.6735 |
| dmin | 13 | ffn_down | 10 | 4 | 0.4 | 0.1682 | 0.6873 | -0.4256 |
| dmin | 13 | ffn_gate | 26 | 7 | 0.2692 | 0.137 | 0.4608 | -0.394 |
| dmin | 13 | ffn_up | 24 | 2 | 0.08333 | 0.02316 | 0.2585 | -0.7553 |
| dmin | 13 | token_embd | 20 | 0 | 0 | 0 | 0.1611 | -1.147 |
| dmin | 14 | attn_k | 4 | 0 | 0 | 0 | 0.4899 | -1.635 |
| dmin | 14 | attn_output | 28 | 28 | 1 | 0.8794 | 1 | 1.188 |
| dmin | 14 | attn_q | 28 | 0 | 0 | 0 | 0.1206 | -1.439 |
| dmin | 14 | ffn_down | 15 | 15 | 1 | 0.7961 | 1 | 1.172 |
| dmin | 14 | ffn_gate | 26 | 26 | 1 | 0.8713 | 1 | 0.827 |
| dmin | 14 | ffn_up | 19 | 19 | 1 | 0.8318 | 1 | 1.166 |
| dmin | 14 | token_embd | 20 | 0 | 0 | 0 | 0.1611 | -1.014 |

### Where in the Q4_K block

| region | n | n_catastrophic |
|---|---|---|
| hdr | 840 | 264 |

Bytes holding catastrophic flips: 1 (133 of 420), 3 (131 of 420).
