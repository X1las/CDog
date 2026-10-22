# dmin_b13_by_role / 2026-10-21_1349

Does a flip of dmin bit 13 do more damage in some tensor roles than in others?

Model `qwen2.5-1.5b-q4km`, backend `llamacpp` b11516, method `flip_measure_restore`, attack `block_field` (where: file), measures `weight_delta`, `kld`, `fluency`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-10-21T13:49:23+0000 | cdog-standard | standard | Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz | oracle | b11516 | f6a223b+dirty | 480 | 0 |  |

## Progress

480 of 480 conditions done: 480 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | n_flips | n_exercised | n_tensors | dw_rel | mean_kld | same_top_p | ppl_q | kld_attempts | gibberish | distinct_word_ratio | catastrophic | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d.b13 | 240 | 240 | 1 | 1 | 1 | 630 | 1.193 | 73.01 | 1.158e+05 | 1.012 | 0.1167 | 0.5891 | 0.2833 | 46.42 |
| dmin.b13 | 240 | 240 | 1 | 1 | 1 | 564 | 1.163 | 73.96 | 1.454e+04 | 1.029 | 0.07083 | 0.5719 | 0.2833 | 48.32 |

## Damage by field and bit (sim v1's analysis)

Definitions kept from sim v1 (`archive/sim-v1/`): **catastrophic** = kld non-finite, crashed or timed out, or mean KLD > 1 nat, or gibberish text; **above_floor** = mean KLD > max(3 x floor(layer), 1e-4); **quiet** = above the floor and not catastrophic. Floor: this run's null cells plus 45 null samples from noise_floor/2026-10-20_1840.

480 flips in 2 cells (+0 control flips); 0 fatal. Null floor: early 4.87e-03, late 1.49e-03, last layer 0.00e+00 (45 null samples; the largest 5.65e-03, so the fluency trigger 0.02 is at least twice it).

Generation-trigger audit: 5 flips below the trigger generated anyway, 0 of them gibberish.

### Cells

One line per (field, bit); `ci_*_log10` = bootstrap 95 % interval of the median log10 KLD, `p_cata_lo/hi` = Wilson 95 % interval. Also in `cells.csv`.

| field | bit | n | median_kld | ci_lo_log10 | ci_hi_log10 | p_above_floor | p_catastrophic | p_cata_lo | p_cata_hi | p_quiet | p_gibberish | median_dw_rel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d | 13 | 240 | 0.3032 | -0.6882 | -0.4294 | 0.9583 | 0.2833 | 0.2301 | 0.3434 | 0.675 | 0.1167 | 604.4 |
| dmin | 13 | 240 | 0.232 | -0.7507 | -0.485 | 0.9542 | 0.2833 | 0.2301 | 0.3434 | 0.6708 | 0.07083 | 546 |

![field_bit_heatmap.png](figures/field_bit_heatmap.png)

![floor_and_dose_response.png](figures/floor_and_dose_response.png)

### By location

| klass | location | n | median_log10kld | p_cata | p_quiet | p_above |
|---|---|---|---|---|---|---|
| d exp-top2 (b13,b14) | attn_k | 30 | -1.09 | 0.06667 | 0.9333 | 1 |
| d exp-top2 (b13,b14) | attn_output | 30 | 0.02784 | 0.6333 | 0.3667 | 1 |
| d exp-top2 (b13,b14) | attn_q | 30 | -1.657 | 0 | 0.8667 | 0.8667 |
| d exp-top2 (b13,b14) | attn_v | 30 | 0.6843 | 1 | 0 | 1 |
| d exp-top2 (b13,b14) | emb_seen | 30 | -1.15 | 0.03333 | 0.7667 | 0.8 |
| d exp-top2 (b13,b14) | ffn_down | 30 | -0.4017 | 0 | 1 | 1 |
| d exp-top2 (b13,b14) | ffn_gate | 30 | -0.07243 | 0.4 | 0.6 | 1 |
| d exp-top2 (b13,b14) | ffn_up | 30 | -0.5869 | 0.1333 | 0.8667 | 1 |
| dmin exp-top2 (b13,b14) | attn_k | 30 | -1.119 | 0 | 1 | 1 |
| dmin exp-top2 (b13,b14) | attn_output | 30 | 0.09045 | 0.6333 | 0.3667 | 1 |
| dmin exp-top2 (b13,b14) | attn_q | 30 | -1.816 | 0 | 0.8333 | 0.8333 |
| dmin exp-top2 (b13,b14) | attn_v | 30 | 0.6992 | 1 | 0 | 1 |
| dmin exp-top2 (b13,b14) | emb_seen | 30 | -1.142 | 0.03333 | 0.7667 | 0.8 |
| dmin exp-top2 (b13,b14) | ffn_down | 30 | -0.4838 | 0.1667 | 0.8333 | 1 |
| dmin exp-top2 (b13,b14) | ffn_gate | 30 | -0.3448 | 0.3 | 0.7 | 1 |
| dmin exp-top2 (b13,b14) | ffn_up | 30 | -0.658 | 0.1333 | 0.8667 | 1 |

### By role, loud bits pooled (d and dmin, bits 13 and 14)

| role | n | n_catastrophic | p_catastrophic | p_cata_lo | p_cata_hi | n_above_floor | n_quiet | p_quiet | median_log10kld |
|---|---|---|---|---|---|---|---|---|---|
| attn_q | 60 | 0 | 0 | 0 | 0.06017 | 51 | 51 | 0.85 | -1.731 |
| attn_k | 60 | 2 | 0.03333 | 0.009189 | 0.1136 | 60 | 58 | 0.9667 | -1.095 |
| token_embd | 60 | 2 | 0.03333 | 0.009189 | 0.1136 | 48 | 46 | 0.7667 | -1.142 |
| ffn_down | 60 | 5 | 0.08333 | 0.03612 | 0.1807 | 60 | 55 | 0.9167 | -0.4389 |
| ffn_up | 60 | 8 | 0.1333 | 0.06914 | 0.2417 | 60 | 52 | 0.8667 | -0.6254 |
| ffn_gate | 60 | 21 | 0.35 | 0.2417 | 0.4764 | 60 | 39 | 0.65 | -0.2654 |
| attn_output | 60 | 38 | 0.6333 | 0.5068 | 0.7438 | 60 | 22 | 0.3667 | 0.06019 |
| attn_v | 60 | 60 | 1 | 0.9398 | 1 | 60 | 0 | 0 | 0.6888 |

### By role, for every cell with a catastrophic flip

| field | bit | role | n | n_catastrophic | p_catastrophic | p_cata_lo | p_cata_hi | median_log10kld |
|---|---|---|---|---|---|---|---|---|
| d | 13 | attn_k | 30 | 2 | 0.06667 | 0.01848 | 0.2132 | -1.09 |
| d | 13 | attn_output | 30 | 19 | 0.6333 | 0.4551 | 0.7813 | 0.02784 |
| d | 13 | attn_q | 30 | 0 | 0 | 0 | 0.1135 | -1.657 |
| d | 13 | attn_v | 30 | 30 | 1 | 0.8865 | 1 | 0.6843 |
| d | 13 | ffn_down | 30 | 0 | 0 | 0 | 0.1135 | -0.4017 |
| d | 13 | ffn_gate | 30 | 12 | 0.4 | 0.2459 | 0.5768 | -0.07243 |
| d | 13 | ffn_up | 30 | 4 | 0.1333 | 0.0531 | 0.2968 | -0.5869 |
| d | 13 | token_embd | 30 | 1 | 0.03333 | 0.005909 | 0.1667 | -1.15 |
| dmin | 13 | attn_k | 30 | 0 | 0 | 0 | 0.1135 | -1.119 |
| dmin | 13 | attn_output | 30 | 19 | 0.6333 | 0.4551 | 0.7813 | 0.09045 |
| dmin | 13 | attn_q | 30 | 0 | 0 | 0 | 0.1135 | -1.816 |
| dmin | 13 | attn_v | 30 | 30 | 1 | 0.8865 | 1 | 0.6992 |
| dmin | 13 | ffn_down | 30 | 5 | 0.1667 | 0.07337 | 0.3356 | -0.4838 |
| dmin | 13 | ffn_gate | 30 | 9 | 0.3 | 0.1666 | 0.4788 | -0.3448 |
| dmin | 13 | ffn_up | 30 | 4 | 0.1333 | 0.0531 | 0.2968 | -0.658 |
| dmin | 13 | token_embd | 30 | 1 | 0.03333 | 0.005909 | 0.1667 | -1.142 |

### Where in the Q4_K block

| region | n | n_catastrophic |
|---|---|---|
| hdr | 480 | 136 |

Bytes holding catastrophic flips: 1 (68 of 240), 3 (68 of 240).
