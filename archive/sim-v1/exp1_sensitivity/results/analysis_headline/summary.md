# EXP-1 summary (headline)

840 flips in 6 (field,bit) cells (+0 control flips); min n/cell = 140; non-finite/crash = 0.

Null floor (mean KLD of the smallest perturbations): early 5.15e-03, late 2.24e-03, last layer 7.60e-05.

Generation-trigger audit: 48 sub-threshold samples generated, 0 gibberish.

## Regions

| region | bytes | share_of_block_bytes | p_cata_per_byte | p_above_floor_per_byte | share_of_catastrophic_flips |
|---|---|---|---|---|---|
| hdr | 2.0 | 0.014 | 0.314 | 0.700 | 1.000 |
| scales | nan | nan | nan | nan | nan |
| qs | nan | nan | nan | nan | nan |

## Cells

| field | bit | n | median_kld | ci_lo_log10 | ci_hi_log10 | p_above_floor | p_catastrophic | p_quiet | p_gibberish |
|---|---|---|---|---|---|---|---|---|---|
| d | 12 | 140 | 7.01e-03 | -2.19 | -2.11 | 0.30 | 0.00 | 0.30 | 0.00 |
| d | 13 | 140 | 2.71e-01 | -0.68 | -0.41 | 0.94 | 0.31 | 0.63 | 0.11 |
| d | 14 | 140 | 1.15e+01 | 0.87 | 1.13 | 0.98 | 0.64 | 0.34 | 0.58 |
| dmin | 12 | 140 | 4.85e-03 | -2.32 | -2.29 | 0.09 | 0.00 | 0.09 | 0.00 |
| dmin | 13 | 140 | 2.54e-01 | -0.79 | -0.43 | 0.94 | 0.30 | 0.64 | 0.14 |
| dmin | 14 | 140 | 9.28e+00 | 0.58 | 1.13 | 0.96 | 0.63 | 0.33 | 0.60 |
