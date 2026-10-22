# Q4_K runtime weight-tampering watchdog — simulation harness & results

Executes `protocol.md` (a copy of `../simulation-protocol.md`). One folder per experiment, each with its own `README.md` (how to run, what it shows),
`run.sh`, and `results/` (raw CSVs → tables → figures). Everything downloaded is pinned in `pins.json`; the exact environment is in `ENVIRONMENT.md`.

| | status | where |
|---|---|---|
| **EXP-0** harness & baseline | **done — 8/8 acceptance criteria pass** | [exp0_harness](exp0_harness/README.md) |
| **EXP-1** Q4_K field/bit sensitivity (RQ1) | **done** on Qwen2.5-1.5B: 1,440 balanced flips (K=30 × 48 cells) + 840 headline factorial flips + 25 controls | [exp1_sensitivity](exp1_sensitivity/README.md) |
| EXP-2 watchdog (RQ2) | **not run — waiting for your review of EXP-1 (protocol §7)** | [exp2_watchdog](exp2_watchdog/README.md) |
| EXP-3 detectors (RQ3) | not run (needs EXP-2) | [exp3_detectors](exp3_detectors/README.md) |
| Larger model re-run | not run: no larger model chosen yet | — |

## Reproduce (Windows: Git Bash; Linux/macOS: bash)
```bash
bash exp0_harness/run.sh                    # ~30 min first time: pinned llama.cpp build, models, validation (acceptance.md must say PASSED)
bash exp1_sensitivity/run.sh smoke          # ~3 min pipeline check
bash exp1_sensitivity/run.sh standard 30    # ~2.5 h  (K=10: ~45 min)   -> results/analysis_standard/
bash exp1_sensitivity/run.sh headline 20    # ~2.5 h on a busy machine  -> results/analysis_headline/
```
Needs Python ≥3.10, git, CMake, a C++ toolchain, ~2.5 GB disk (+1.1 GB per parallel worker for flip copies), internet once. The venv is created automatically (`env.sh`). Re-running skips finished work.
Keep the project path short on Windows (llama.cpp has deep paths; `setup.py` sets `core.longpaths` but MSVC can still hit 260 chars).

## What EXP-1 found (Qwen2.5-1.5B-Instruct Q4_K_M, one 512-token WikiText eval slice; **this model only**)
1. **Almost nothing is dangerous; one thing is very dangerous.** Of 48 (field, bit) cells, only the top exponent bits of the two fp16 super-block scales are catastrophic:
   `d` bit 14 **67 %** (CI 49–81), `dmin` bit 14 **63 %** (46–78), `d` bit 13 33 % (19–51), `dmin` bit 13 7 % in the balanced sample but 30 % in the larger headline run (pooled 26 %, n=170); a ×65 536 or ×256 error on one 256-weight block.
   All 480 flips of the 6-bit scales, 6-bit mins and 4-bit quants (16 cells × 30) stayed at the null floor; so did every mantissa bit of `d`/`dmin` (0/30 in each of 20 cells) and the sign bit
   (`d` 1/30, `dmin` 0/30). The only other cells above the floor are the next exponent bits: `d` bit 12 (17 %, never catastrophic), `dmin` bit 11 (7 %), `dmin` bit 12 (1/30).
2. **Within the 144-byte block, all catastrophic flips are in bytes 1 and 3** (the high bytes of `d` and `dmin`): 1.4 % of the bytes. Bytes 0 and 2 never mattered.
3. **Tensor role matters far more than depth.** For the loud bits (headline run, 840 flips; the independent balanced sample agrees):
   `attn_q` 0/95 catastrophic (but 90 % above the floor, never gibberish), `attn_k` 0/14, embedding rows seen in the text 2/80, `ffn_up` 52 %, `ffn_down` 63 %, `ffn_gate` 67 %, `attn_output` **89 %**.
4. **Unexercised weights are invisible.** A ×65 536 flip in an embedding row whose token is absent from the text changed nothing at all (25/25 controls: KLD exactly 0).
5. **Accuracy** (HellaSwag, 100 tasks, clean 63 %): the two loud cells collapse to chance (28 % / 23 %); one `d` bit-13 flip (KLD 0.39) reads 57 % (inside the ±5-point noise); every floor-level flip keeps 62-63 %.
6. **The measurement floor is not zero** (see below), which reshapes how every later "did it change?" claim must be made.

### Surprises you should know about
- **Null-perturbation floor.** Clean-vs-clean is bit-exactly 0 (the CPU backend is deterministic, even across 1/4/6/12 threads), but *any* non-trivial weight change — even flipping the lowest mantissa bit of `d` — re-rolls int8 activation rounding downstream and lands at mean KLD ≈ 5·10⁻³ (early layers) falling to 0 at the last layer. 78 % of audited floor-level flips even changed the generated text (while never producing gibberish).
  Implication for EXP-3: a *bit-exact* logit probe is near-perfectly sensitive to any flip in an exercised dense layer; the "behavioural probes miss quiet flips" premise only holds for a *thresholded* probe and for unexercised weights.
- **"Hash 2.8 % of the bytes" ≠ 2.8 % of the memory traffic** (cache lines; header scan only 3.9× faster than full hash). Matters for EXP-2's tiered policy.
- **The official Qwen2.5-0.5B "Q4_K_M" is 94 % *not* Q4_K** (hidden size 896 isn't a multiple of 256) — unusable for this study; the 1.5B is.

## Checks that back the numbers
offset math vs gguf-py on 4,608 flips (and shown to fail when deliberately broken) · smoke flip = exactly one bit at the predicted address · 5 clean repeats bit-identical ·
12/12 re-run flips identical under a different thread layout (`exp1_sensitivity/results/repro_check_standard.json`) · independent from-scratch build in an empty directory gives identical PPL/KLD ·
generation-trigger audit: 237 sub-threshold models generated, 0 gibberish · 0 NaN/crash/timeouts in 2,305 flips · model/dataset sha256 verified.

## Deviations from the protocol (also listed in each experiment README)
Model (1.5B instead of a small+large pair; large pending) · `-lm none` = `--no-mmap` at this commit · `--no-repack` everywhere · noise floor redefined (above) ·
`standard` uses a *balanced* design (K per field/bit cell, locations dealt round-robin) and the literal location factorial only for the 6 headline cells ·
generation/fluency runs only when KLD > 0.02 (plus a 1-in-6 audit) · accuracy is a small panel, not per flip · `runbook.md` → `README.md`.

## Decisions for you (protocol §7 checkpoint)
1. **Is the ranking acceptable as the basis for EXP-2?** It suggests a tier-1 region of just bytes 1 and 3 of each block, and weakly bit 12/11.
2. **Which larger model?** (e.g. Qwen2.5-3B-Instruct Q4_K_M, 2.1 GB, same family; or another.) Only the headline cells need re-running there (~hours).
3. **EXP-2 design questions** in `exp2_watchdog/README.md` (shadow header table to beat the cache-line cost; C++ tool linking libllama for live flips).
4. **EXP-3**: include both a thresholded and a bit-exact probe, or the conclusion hinges on the threshold.

## Layout
`lib/` shared code (paths, GGUF map, flipper, metrics, manifest) · `exp0_harness/` · `exp1_sensitivity/` · `exp2_watchdog/` · `exp3_detectors/` ·
`pins.json` `requirements*.txt` `env.sh` · `ENVIRONMENT.md` · `ai_usage.md` (GenAI log for the RUC declaration) ·
regenerable, git-ignored: `third_party/` (llama.cpp + build, 0.5 GB), `models/` (1.5 GB), `data/` (14 MB), `scratch/` (one 1.1 GB flip copy per worker; safe to delete), `.venv/` (0.35 GB).
