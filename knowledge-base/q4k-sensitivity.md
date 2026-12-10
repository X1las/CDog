# Q4_K field, bit and role sensitivity

[Index](README.md) | [Evidence and metrics](interpretation.md) | [Calibration](baselines.md) | [Accuracy panels](hellaswag.md)

The current-framework experiments use `qwen2.5-1.5b-q4km` and the named run's llama.cpp backend. Conditions are file-copy flips. The Q4_K block contains fp16 super-block fields `d` and `dmin`, six-bit scales/minima and four-bit quants. Bit and byte rankings below are specific to this format and sampling design.

## Current framework

The [balanced run](../sim/results/q4k_field_sensitivity/2026-10-20_1848/summary.md) has 1,440 one-bit samples, 30 per each of 48 field/bit cells, plus 25 controls; all 1,465 distinct conditions recorded. The [headline run](../sim/results/q4k_headline/2026-10-21_0944/summary.md) has 840 one-bit samples: six cells, seven location buckets, 20 per cell/location. The designs deliberately balance cells/locations; their percentages are **conditional on the sampling design**, not probabilities for a uniformly random model-wide flip.

| Cell | Balanced catastrophic | Headline catastrophic | Interpretation |
|---|---:|---:|---|
| `d` bit 14 | 20/30 (66.7%) | 90/140 (64.3%) | High exponent bit often produces severe effects. |
| `dmin` bit 14 | 19/30 (63.3%) | 88/140 (62.9%) | Same broad pattern. |
| `d` bit 13 | 10/30 (33.3%) | 43/140 (30.7%) | Lower rate than bit 14. |
| `dmin` bit 13 | 2/30 (6.7%) | 43/140 (30.7%) | Substantial sample/design discrepancy; stratify by role rather than claiming a universal rate. |
| `d` bit 12 | 0/30 | 0/140 | Above-floor shifts still occurred: 5/30 and 45/140 respectively. |
| `dmin` bit 12 | 0/30 | 0/140 | Above-floor shifts occurred: 1/30 and 13/140 respectively. |

In the balanced run, all 480 sampled scale/min/quant flips remained at or below the defined floor, as did all 600 mantissa-cell samples. This does **not** establish zero effect or safety; the measurement cannot resolve finer damage there. The run's 25 unseen-embedding controls all had KLD 0 on the evaluation text. All catastrophic flips in these two studies were in bytes 1 or 3 of the 144-byte Q4_K block; that is a finding about the tested cells, not every possible fault.

Role is important. In the headline run, pooled `d`/`dmin` bits 13 and 14: `attn_q` 0/95 catastrophic, `attn_output` 113/127, `ffn_up` 46/92, `ffn_down` 36/51, `ffn_gate` 64/97, seen embeddings 1/80, and `attn_v` 4/4. The small `attn_v` sample is particularly uncertain. Many `attn_q` samples were above floor without being catastrophic; this motivates detector testing, but is not itself a detector result.

The independent role-balanced follow-up [dmin_b13_by_role, 2026-10-21_1349](../sim/results/dmin_b13_by_role/2026-10-21_1349/summary.md) actually tests **both** `d` and `dmin` bit 13, 30 flips for each of eight roles per field (480 total). Each field has 68/240 catastrophic under this design. Pooled across fields: `attn_v` 60/60, `attn_output` 38/60, `attn_q` 0/60, `attn_k` 2/60, `ffn_down` 5/60, `ffn_up` 8/60, `ffn_gate` 21/60, and seen embeddings 2/60. These equally weighted role rates are not a model-wide prevalence estimate.

## Archived Q4_K harness

- [EXP-1 standard](../archive/sim-v1/exp1_sensitivity/results/analysis_standard/summary.md): 1,440 balanced flips plus 25 controls. The `d`/`dmin` bit-14 catastrophic rates were 20/30 and 19/30; bit-13 rates were 10/30 and 2/30.
- [EXP-1 headline](../archive/sim-v1/exp1_sensitivity/results/analysis_headline/summary.md): 840 flips across six cells and seven locations. The archived `dmin` bit-13 rate is 42/140, versus 2/30 in its balanced run. The [archived interpretation](../archive/sim-v1/exp1_sensitivity/README.md) suggests role mix as a possible explanation, explicitly not a tested cause. Do not substitute current-framework counts into archived statistics.
