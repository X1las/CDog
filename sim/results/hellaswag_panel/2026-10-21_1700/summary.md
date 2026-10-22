# hellaswag_panel / 2026-10-21_1700

Do the loudest Q4_K flips push common-sense accuracy down to chance?

Model `qwen2.5-1.5b-q4km`, backend `llamacpp` b11516, method `flip_measure_restore`, attack `block_field` (where: file), measures `kld`, `hellaswag`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-10-21T17:00:24+0000 | cdog-standard | low | Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz | oracle | b11516 | f6a223b+dirty | 6 | 0 |  |

## Progress

6 of 6 conditions done: 6 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | n_flips | n_exercised | n_tensors | mean_kld | same_top_p | ppl_q | kld_attempts | hellaswag_acc | catastrophic | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dmin.b14 | 3 | 3 | 1 | 1 | 1 | 11.36 | 29.67 | 1.124e+09 | 1 | 0.34 | 0.6667 | 556.2 |
| d.b14 | 3 | 3 | 1 | 1 | 1 | 10.76 | 33.99 | 1.258e+08 | 1 | 0.3967 | 0.6667 | 433.4 |

## Damage by field and bit (sim v1's analysis)

Definitions kept from sim v1 (`archive/sim-v1/`): **catastrophic** = kld non-finite, crashed or timed out, or mean KLD > 1 nat, or gibberish text; **above_floor** = mean KLD > max(3 x floor(layer), 1e-4); **quiet** = above the floor and not catastrophic. Floor: this run's null cells plus 45 null samples from noise_floor/2026-10-20_1840.

6 flips in 2 cells (+0 control flips); 0 fatal. Null floor: early 4.97e-03, late 3.34e-03, last layer 1.49e-03 (45 null samples; the largest 5.65e-03, so the fluency trigger 0.02 is at least twice it).

### Cells

One line per (field, bit); `ci_*_log10` = bootstrap 95 % interval of the median log10 KLD, `p_cata_lo/hi` = Wilson 95 % interval. Also in `cells.csv`.

| field | bit | n | median_kld | ci_lo_log10 | ci_hi_log10 | p_above_floor | p_catastrophic | p_cata_lo | p_cata_hi | p_quiet | p_gibberish | median_dw_rel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d | 14 | 3 | 14.07 | -0.4057 | 1.251 | 1 | 0.6667 | 0.2077 | 0.9385 | 0.3333 | 0 |  |
| dmin | 14 | 3 | 13.98 | -0.9167 | 1.3 | 1 | 0.6667 | 0.2077 | 0.9385 | 0.3333 | 0 |  |

![field_bit_heatmap.png](figures/field_bit_heatmap.png)

![floor_and_dose_response.png](figures/floor_and_dose_response.png)

### By location

| klass | location | n | median_log10kld | p_cata | p_quiet | p_above |
|---|---|---|---|---|---|---|
| d exp-top2 (b13,b14) | emb_seen | 1 | -0.4057 | 0 | 1 | 1 |
| d exp-top2 (b13,b14) | ffn_early | 1 | 1.148 | 1 | 0 | 1 |
| d exp-top2 (b13,b14) | ffn_late | 1 | 1.251 | 1 | 0 | 1 |
| dmin exp-top2 (b13,b14) | attn_early | 1 | 1.3 | 1 | 0 | 1 |
| dmin exp-top2 (b13,b14) | attn_late | 1 | 1.146 | 1 | 0 | 1 |
| dmin exp-top2 (b13,b14) | attn_mid | 1 | -0.9167 | 0 | 1 | 1 |

### By role, loud bits pooled (d and dmin, bits 13 and 14)

| role | n | n_catastrophic | p_catastrophic | p_cata_lo | p_cata_hi | n_above_floor | n_quiet | p_quiet | median_log10kld |
|---|---|---|---|---|---|---|---|---|---|
| attn_q | 1 | 0 | 0 | 0 | 0.7935 | 1 | 1 | 1 | -0.9167 |
| token_embd | 1 | 0 | 0 | 0 | 0.7935 | 1 | 1 | 1 | -0.4057 |
| ffn_gate | 1 | 1 | 1 | 0.2065 | 1 | 1 | 0 | 0 | 1.251 |
| attn_output | 2 | 2 | 1 | 0.3424 | 1 | 2 | 0 | 0 | 1.223 |
| ffn_up | 1 | 1 | 1 | 0.2065 | 1 | 1 | 0 | 0 | 1.148 |

### By role, for every cell with a catastrophic flip

| field | bit | role | n | n_catastrophic | p_catastrophic | p_cata_lo | p_cata_hi | median_log10kld |
|---|---|---|---|---|---|---|---|---|
| d | 14 | ffn_gate | 1 | 1 | 1 | 0.2065 | 1 | 1.251 |
| d | 14 | ffn_up | 1 | 1 | 1 | 0.2065 | 1 | 1.148 |
| d | 14 | token_embd | 1 | 0 | 0 | 0 | 0.7935 | -0.4057 |
| dmin | 14 | attn_output | 2 | 2 | 1 | 0.3424 | 1 | 1.223 |
| dmin | 14 | attn_q | 1 | 0 | 0 | 0 | 0.7935 | -0.9167 |

### Where in the Q4_K block

| region | n | n_catastrophic |
|---|---|---|
| hdr | 6 | 4 |

Bytes holding catastrophic flips: 1 (2 of 3), 3 (2 of 3).

## HellaSwag

Clean model: 0.62 (chance is 0.25). `acc_lo/hi` = Wilson 95 % interval.

| sample_key | location | role | mean_kld | hellaswag_status | hellaswag_acc | hellaswag_n | dacc | acc_lo | acc_hi |
|---|---|---|---|---|---|---|---|---|---|
| dmin.b14#000 | attn_mid | attn_q | 0.1212 | ok | 0.62 | 100 | 0 | 0.5221 | 0.709 |
| d.b14#002 | emb_seen | token_embd | 0.3929 | ok | 0.62 | 100 | 0 | 0.5221 | 0.709 |
| dmin.b14#001 | attn_early | attn_output | 19.97 | ok | 0.17 | 100 | -0.45 | 0.1089 | 0.2555 |
| d.b14#000 | ffn_late | ffn_gate | 17.81 | ok | 0.29 | 100 | -0.33 | 0.2101 | 0.3854 |
| d.b14#001 | ffn_early | ffn_up | 14.07 | ok | 0.28 | 100 | -0.34 | 0.2014 | 0.3749 |
| dmin.b14#002 | attn_late | attn_output | 13.98 | ok | 0.23 | 100 | -0.39 | 0.1584 | 0.3215 |
