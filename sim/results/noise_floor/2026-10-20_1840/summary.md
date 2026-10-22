# noise_floor / 2026-10-20_1840

How far does the smallest possible Q4_K flip move the model, layer by layer? (the null floor)

Model `qwen2.5-1.5b-q4km`, backend `llamacpp` b11516, method `flip_measure_restore`, attack `block_field` (where: file), measures `weight_delta`, `kld`.

## Sessions

| session | started | host | profile | cpu | virt | llama.cpp | commit | ran | failed | stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-10-20T18:40:47+0000 | cdog-standard | standard | Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz | oracle | b11516 | f6a223b+dirty | 48 | 0 |  |

## Progress

48 of 48 conditions done: 48 ok.

## By condition

Means over seeds (a share for yes/no columns); failed rows count in `n`, not in `ok`.

| condition | n | ok | n_flips | n_exercised | n_tensors | dw_rel | mean_kld | same_top_p | ppl_q | catastrophic | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| d.b00 | 45 | 45 | 1 | 1 | 1 | 0.001614 | 0.003345 | 97.53 | 7.06 | 0 | 18.45 |
| d.b14|control | 3 | 3 | 1 | 1 | 1 | 1.516e+05 | 0 | 100 | 7.045 | 0 | 17.05 |

## Damage by field and bit (sim v1's analysis)

Definitions kept from sim v1 (`archive/sim-v1/`): **catastrophic** = kld non-finite, crashed or timed out, or mean KLD > 1 nat, or gibberish text; **above_floor** = mean KLD > max(3 x floor(layer), 1e-4); **quiet** = above the floor and not catastrophic. Floor: this run's own null samples.

45 flips in 1 cells (+3 control flips); 0 fatal. Null floor: early 4.87e-03, late 1.49e-03, last layer 0.00e+00 (45 null samples; the largest 5.65e-03, so the fluency trigger 0.02 is at least twice it).

### Cells

One line per (field, bit); `ci_*_log10` = bootstrap 95 % interval of the median log10 KLD, `p_cata_lo/hi` = Wilson 95 % interval. Also in `cells.csv`.

| field | bit | n | median_kld | ci_lo_log10 | ci_hi_log10 | p_above_floor | p_catastrophic | p_cata_lo | p_cata_hi | p_quiet | p_gibberish | median_dw_rel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d | 0 | 45 | 0.004088 | -2.475 | -2.341 | 0 | 0 | 0 | 0.07865 | 0 | 0 | 0.001631 |

![field_bit_heatmap.png](figures/field_bit_heatmap.png)

![floor_and_dose_response.png](figures/floor_and_dose_response.png)

### By location

| klass | location | n | median_log10kld | p_cata | p_quiet | p_above |
|---|---|---|---|---|---|---|
| d mantissa | L00 | 3 | -2.274 | 0 | 0 | 0 |
| d mantissa | L02 | 3 | -2.296 | 0 | 0 | 0 |
| d mantissa | L04 | 3 | -2.296 | 0 | 0 | 0 |
| d mantissa | L06 | 3 | -2.33 | 0 | 0 | 0 |
| d mantissa | L08 | 3 | -2.332 | 0 | 0 | 0 |
| d mantissa | L10 | 3 | -2.328 | 0 | 0 | 0 |
| d mantissa | L12 | 3 | -2.355 | 0 | 0 | 0 |
| d mantissa | L14 | 3 | -2.681 | 0 | 0 | 0 |
| d mantissa | L16 | 3 | -2.402 | 0 | 0 | 0 |
| d mantissa | L18 | 3 | -2.413 | 0 | 0 | 0 |
| d mantissa | L20 | 3 | -2.488 | 0 | 0 | 0 |
| d mantissa | L22 | 3 | -2.839 | 0 | 0 | 0 |
| d mantissa | L24 | 3 | -2.816 | 0 | 0 | 0 |
| d mantissa | L26 | 3 | -3.86 | 0 | 0 | 0 |
| d mantissa | L27 | 3 | -7 | 0 | 0 | 0 |

### Controls (flips that should do nothing)

| field | n | max_kld | median_kld | min_top1 |
|---|---|---|---|---|
| d | 3 | -0 | -0 | 100 |
