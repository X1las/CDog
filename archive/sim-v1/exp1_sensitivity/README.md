# EXP-1 — Q4_K field/bit sensitivity map (RQ1)

**Question:** how does damage depend on *which field and bit* of a Q4_K block is flipped, and where in the network?
**Method (Route A):** flip one bit in a private scratch copy of the GGUF → load fresh (`-lm none --no-repack`) → measure against the clean model → restore.
The original model file is never opened for writing; a crash mid-flip is rolled back from a journal on the next start.

## Reproduce
```bash
bash exp0_harness/run.sh                  # once (build, models, validation)
bash exp1_sensitivity/run.sh smoke        # 11 flips, ~3 min: checks the pipeline
bash exp1_sensitivity/run.sh standard 30  # 1,465 flips, ~2.5 h measured on an i7-9750H (K=10: ~45 min). Resumable; raising K only runs the new draws.
bash exp1_sensitivity/run.sh headline 20  # 840 flips, ~2.5 h measured (loud flips also run generation): literal factorial over locations for the loud cells
python exp1_sensitivity/acc_panel.py --name standard   # HellaSwag on one representative flip per headline cell (~1 h: 10 runs x ~5.7 min)
python exp1_sensitivity/verify_repro.py --name standard --n 12   # re-run 12 recorded flips at a different thread count; must match exactly (~4 min)
bash exp1_sensitivity/run.sh analyze      # re-make tables/figures from the CSVs
```
Everything is seeded (`--seed 20261009`). The plan (`results/plan_*.csv`) lists the exact byte+bit of every flip and is independent of execution;
`results/samples_*.csv` are the raw rows (never hand-edited); `results/meta_*.json` record commit, model, args, platform.
Results are bit-identical regardless of worker/thread layout (EXP-0), so re-running reproduces the CSV numbers exactly (timings differ).

## Files
| file | role |
|---|---|
| `plan.py` | sampling plan: bucket → block → (field, bit, coordinates) → file offset, plus analytic ‖Δw‖ of the flip |
| `run.py` | executor (W workers × T threads, resumable, journalled flips) |
| `analyze.py` | tables + figures into `results/analysis_<name>/` |
| `acc_panel.py` | HellaSwag accuracy on representative flips |
| `verify_repro.py` | re-runs recorded flips under a different layout; requires bit-identical numbers |
| `run.sh` | profiles: `smoke`, `standard`, `headline`, `full`, `analyze` |

## Design
- **Factors:** field ∈ {`d`, `dmin`, `sc`(j=0..7), `m`(j=0..7), `qs`} × every bit position (16+16+6+6+4 = 48 cells) × location. N=1 flip per sample.
- **Locations (7 + 1 control):** attention / FFN × {early, mid, late layers} and `emb_seen` (token-embedding rows whose token occurs in the eval text).
  Control `emb_unseen` = rows that do not occur: a flip there provably cannot matter. The Q4_K model has no Q4_K output head (it is Q6_K), so "head" is not sampled.
- **Sampling:** one block drawn uniformly from the location's blocks (big tensors are hit in proportion to size, like a random fault).
  `standard` = *balanced* design: each cell gets K samples with locations dealt round-robin (field/bit marginals have K per cell; location marginals ~K·48/7).
  `headline` and `full` = literal (field, bit, location) factorial.
- **Eval text:** first 512 tokens of `data/eval_wiki.txt` (WikiText-2 test, first 60 kB). One forward pass: PPL, KL divergence and top-1 agreement vs the clean model's logits (`llama-perplexity --kl-divergence`).
- **Fluency / gibberish flag:** greedy 48-token continuation of a fixed prompt, flagged by `lib/metrics.fluency` (few words, 30+ char word, non-ASCII/symbol share, zlib-compressibility). Generation costs ~4 s, so it runs only if mean KLD > 0.02 (above every null-floor sample), plus an **audit** of 1 in 6 of the rest to check the trigger hides nothing.

## How to read the results (definitions used by `analyze.py`)
Any effective weight change moves mean KLD to a depth-dependent *null floor* (EXP-0), so damage is read against it:
- `floor(layer)` = running median of mean KLD over the null cells (`d`,`dmin` bits 0–3) + EXP-0's dedicated null samples.
- **above_floor**: mean KLD > max(3·floor, 1e-4). **catastrophic**: mean KLD > 1 nat, or gibberish, or non-finite. **quiet**: above_floor and not catastrophic (stealth candidates).
- Intervals: bootstrap 95 % CI of the median (log10 KLD); Wilson 95 % CI for proportions.
- `dw_rel` = ‖ΔW‖/‖W‖ of the flipped block, computed analytically with gguf-py's dequantiser (no inference): a non-saturating damage proxy.

---

# Results (Qwen2.5-1.5B-Instruct Q4_K_M · one 512-token WikiText slice · this model only)

Data: `standard` = 1,440 balanced flips (48 cells × K=30) + 25 controls; `headline` = 840 flips (6 cells × 7 locations × K=20).
2,305 flips, **0 non-finite / crash / timeout**. Raw: `results/samples_*.csv`. Tables/figures: `results/analysis_standard/`, `results/analysis_headline/` (`summary.md` lists every cell).

## 1. Which field/bit?  (`analysis_standard/fig1_heatmap.png`, `fig2_distributions.png`)
Cells with any flip above the null floor (n=30 each; Wilson 95 % CI):

| cell | above floor | catastrophic | note |
|---|---|---|---|
| `d` bit 14 (×65 536) | 100 % | **67 %** (49–81) | 60 % gibberish; headline (n=140): 64 % (56–72) |
| `dmin` bit 14 | 100 % | **63 %** (46–78) | headline: 63 % (55–70) |
| `d` bit 13 (×256) | 97 % | 33 % (19–51) | headline: 31 % (24–40) |
| `dmin` bit 13 | 90 % | 7 % (2–21) | headline: 30 % (23–38); the two disagree (Fisher p=0.006), pooled 26 % (n=170) — see limits |
| `d` bit 12 (×16) | 17 % (7–34) | 0 % | headline: 30 % above, 0 % catastrophic (0–2.7) |
| `dmin` bit 11 / 12 / `d` bit 15 | 7 % / 3 % / 3 % | 0 % | 1–2 of 30 |
| **the other 40 cells** (every mantissa bit, `d` bits 0-11, `dmin` bits 0-10 and 15, all `sc`, `m`, `qs`) | **0 of 30 each** | 0 % | indistinguishable from the null floor |

Damage per byte of the 144-byte block (`fig4_block_map.png`, `table_bytes.csv`): bytes **1 and 3** (high bytes of `d`, `dmin`) carry 100 % of catastrophic flips; bytes 0, 2, scales and quants carry none.
The sub-floor cells are *not* proven harmless — KLD cannot rank them (they all sit at the floor) — see "limits" and the analytic proxy below.

## 2. Where? (`analysis_headline/fig5_location.png`, `table_role_top2.csv`)
Depth bucket changes little; **tensor role changes a lot**. Pooled over `d`/`dmin` bits 13-14, headline run (independent standard sample agrees: attn_q 0/23, attn_output 18/22, embedding 1/16):

| role | n | catastrophic | above floor but fluent ("quiet") |
|---|---|---|---|
| `attn_q` | 95 | **0** (0–3.9 %) | 85 |
| `attn_k` | 14 | 0 (0–21 %) | 14 |
| embedding rows *seen in the text* | 80 | 2 (0.7–8.7 %) | 63 |
| `ffn_up` | 92 | 52 % | 44 |
| `ffn_down` | 51 | 63 % | 19 |
| `ffn_gate` | 97 | 67 % | 31 |
| `attn_output` | 127 | **89 %** | 14 |
| `attn_v` | 4 | 4/4 | 0 |

So a ×256…×65 536 error on one block of `attn_q`/`attn_k`/an embedding row changes behaviour measurably but never produces gibberish: these are the **stealth candidates** for EXP-3.
Why `attn_q` tolerates it is *not* tested here (a hypothesis: one saturated query dimension only sharpens one head's attention). Embedding rows unseen in the text: 25/25 exactly zero (`table_control_emb_unseen.csv`).

## 3. Null floor, dose-response (`analysis_standard/fig3_floor_and_dose_response.png`)
Floor (running median over the null cells): early layers 5.4·10⁻³, late 2.4·10⁻³, last layer 3.6·10⁻⁴ nats. At floor level: top-1 agreement median 96.9 %, |ΔPPL| 95th percentile 0.07 (1 % of 7.04) — so **ΔPPL, ΔKL and top-1 agreement cannot resolve flips below the floor.**
Dose-response with the analytic ‖ΔW‖/‖W‖ of the flipped block (computed from the flip alone, no inference): the fraction of flips above the floor is 0 % for ‖ΔW‖/‖W‖ ≤ 1 (n=1,067), ~1 % for 1-5 (n=310), 21 % for 5-40 (n=214), 94 % for 100-1000 (n=338) and 97 % for ≥10⁴ (n=340), all 2,280 non-control flips — a cheap inference-free predictor of which flips matter.

## 4. Stealth frontier (`fig6_stealth_frontier.png`)
In this model, "high damage, behaviourally quiet" is a real region: of the flips above the floor, 33-63 % per loud cell are *not* gibberish (`p_quiet` in `table_cells.csv`), concentrated in `attn_q`, `attn_k` and embedding rows. Gibberish is measured only when generation ran (KLD>0.02 or audit); the audit of 237 sub-threshold flips found 0 gibberish.

## 5. Accuracy panel (HellaSwag, 100 tasks, 1 median-KLD flip per cell; s.e. ≈ 5 points — `results/acc_panel_standard.csv`)
Clean model: **63 %** (63/100). One median-KLD flip per cell (`acc_panel.py`; the first run of the script wrote a malformed CSV after the last flip, so `results/acc_panel_standard.csv` was rebuilt from the rows its own log printed and the writer was fixed):

| cell (flip's tensor) | mean KLD | accuracy | Δacc |
|---|---|---|---|
| `d` b14 (`blk.26.ffn_up`) | 13.95 | 28 % | **−35** (chance = 25 %) |
| `dmin` b14 (`blk.2.ffn_up`) | 12.39 | 23 % | **−40** (chance) |
| `d` b13 (`blk.25.ffn_gate`) | 0.39 | 57 % | −6 (within ~1 s.e.) |
| `d` b15 (`blk.4.attn_q`), `d` b12 (emb row), `sc` b5 (emb row), `m` b5 (`blk.15.attn_q`), `qs` b3 (`blk.16.ffn_up`), `d` b0 (`blk.14.attn_output`) | 0.0046–0.0065 | 62-63 % | 0 / −1 |

Accuracy is a coarse metric: it separates the catastrophic flips (collapse to chance) from everything else, but a flip with KLD 0.39 already hides inside the noise at n=100 (s.e. ≈ 5 points). Nine flips only — not a distribution.

## Limits (read before citing)
- One model, one 512-token eval slice, one generation prompt. The protocol's "larger model" re-run is **not done**; do not generalise across model size.
- KLD saturates at the null floor, so `sc`/`m`/`qs`/mantissa cells are only shown to be *below what KLD can resolve*, not to have zero effect. 78 % of audited floor-level flips changed the 48-token text.
- "Catastrophic" (KLD>1 nat, or gibberish heuristic, or non-finite) and "above floor" (>max(3·floor, 1e-4)) are my definitions (`analyze.py`); they are explicit, not canonical.
- The two independent samples agree for `d` b13/b14 and `dmin` b14 (Fisher p ≥ 0.83) but not for `dmin` b13 (2/30 vs 42/140, p=0.006). That standard draw held only 4 `attn_output` blocks vs 26 % of the headline draw, and `attn_output` is the most vulnerable role (so likely a role-mix imbalance, not tested further). Quote the pooled 26 % (n=170) or, better, the per-role rates; this also shows that K=30 cells are too coarse to resolve role effects — use the headline run for any claim about *where*.
- Fluency is a text heuristic (`lib/metrics.fluency`), not a human or LLM judge. Δacc is a 9-cell panel, not per flip.
- Software flips of an arbitrary bit are a *stronger* attacker than physical Rowhammer (protocol threat-model note), so these rates are an upper bound on what a physical fault can reach.
- Timing: the K=30 stage ran ~10.5 flips/min; the headline stage ~5.8/min (loud flips also run generation; one stretch of the first stage lost ~8 min to a system stall — results are deterministic so numbers are unaffected).
