# EXP-0 acceptance

| criterion | result | detail |
|---|---|---|
| Clean runs reproducible (5 repeats: PPL, KL, top-1, generation bit-identical) | **PASS** | PPL spread 0.0, max KLD 0.0, generation identical: True |
| Results independent of thread count (1/4/6/12) | **PASS** | PPL per thread count: [7.041442, 7.041442, 7.041442, 7.041442] |
| Sub-threshold controls give exactly 0 (unseen embedding row x65536; 1-ULP F32 norm weight) | **PASS** | unseen_embedding_row d.b14 (x65536): KLD 0.0e+00; unseen_embedding_row d.b14 (x65536): KLD 0.0e+00; unseen_embedding_row d.b14 (x65536): KLD 0.0e+00; F32 norm weight 1-ULP (L2): KLD 0.0e+00; F32 norm weight 1-ULP (L14): KLD 0.0e+00; F32 norm weight 1-ULP (L27): KLD 0.0e+00 |
| Noise floor recorded (null-perturbation floor vs depth) | **PASS** | early 5.29e-03, mid 4.63e-03, late 1.85e-03, last layer 0.00e+00, max 6.79e-03 |
| Generation trigger (mean KLD 0.02) is >= 2x the largest null floor | **PASS** | largest null-floor sample 6.79e-03 |
| Offset math verified against gguf-py dequantiser (every field/bit/coordinate) | **PASS** | 4608 flips, 0 failures |
| Smoke flip (d bit 14, mid-network): exactly one bit changed, repeatable, large effect | **PASS** | PPL 7.04 -> 1.69e+07, mean KLD 14.83, top-1 0.39%, gibberish=1.0 |
| Baseline hash manifest built and localises one flip per field class | **PASS** | 339 tensors, chunk=1024 blocks; hdr-only hash = 2.8% of Q4_K bytes but only 3.8x faster |

**EXP-0 PASSED**
