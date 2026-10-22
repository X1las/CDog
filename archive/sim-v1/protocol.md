# Simulation & Experimentation Protocol — Q4_K Runtime Weight-Tampering Watchdog

**Project:** AI watchdog — runtime integrity of a local LLM against bit-flip / weight-tampering.
**Setup:** llama.cpp, Q4_K_M GGUF, consumer desktop CPU, software-emulated flips, software-only detection.
**Audience:** a team member or an autonomous agent executing the experiments.

---

## 0. How to read this document

Three experiments map 1:1 onto your existing research questions:

| Exp | RQ | One-line goal | Status in the paper |
|---|---|---|---|
| **EXP-1** | RQ1 | Map how damage depends on **which Q4_K field/bit** is flipped | **Core contribution — self-contained, do fully** |
| **EXP-2** | RQ2 | Build the watchdog; measure **detection latency vs throughput cost** | Builds on EXP-1's ranking |
| **EXP-3** | RQ3 | **Hashing vs behavioural probes**, incl. an adaptive attacker | Reuses EXP-1's flip set |

**EXP-0** is prerequisite harness work, not a result.

### Scope recommendation: do all three, staged and gated — not one, not all-at-once

- The **basic study everyone does** is "flip random bits, watch perplexity collapse." That's a Rakin-et-al. replication and an examiner has read it a hundred times.
- **Your differentiator** is that in Q4_K *not all bytes are equal*: a 4-byte region per 144-byte block (the fp16 super-block scales) governs all 256 weights in that block, so a structure-aware watchdog can verify ~3% of the model at high frequency and the rest slowly. EXP-1 establishes whether that asymmetry is real and how strong; EXP-2 exploits it; EXP-3 shows why a hash-based layer is needed on top of behavioural monitoring.
- **Minimum viable paper** if time runs short: EXP-1 complete + the *tiered-vs-uniform* slice of EXP-2. EXP-1 alone is a publishable empirical result ("field-differential bit sensitivity of Q4_K LLM weights under CPU inference").
- Run everything on the **small model first** (full pipeline, fast), then re-run only the headline cells on the **larger model**.

### Provenance of the claims below (you care about this — so do I)

- **Verified from source** (fetched from `ggml/src/ggml-common.h`, llama.cpp master, 2026-10-08): the `block_q4_K` layout, field order, sizes, and that `ggml_half` is a 16-bit (IEEE-754 half) value. See §2.
- **Arithmetic fact**: flipping the top exponent bit of an fp16 changes the exponent by 16, i.e. scales the value by 2¹⁶ = 65 536. (fp16 = 1 sign / 5 exponent / 10 mantissa bits.)
- **Hypotheses to be tested, not foreknown results**: the *size and shape* of the per-field damage distribution (EXP-1), and that a tiered watchdog beats a uniform one at a fixed overhead budget (EXP-2). Do not write these as findings until the data says so.
- **Uncertain / fill in yourself**: the exact model tag/version. Use whatever Qwen Q4_K_M build the team already settled on; this protocol is model-agnostic. Pin it (§0.1) and don't trust a remembered version string.

### 0.1 Non-negotiables before any run

1. **Pin the llama.cpp commit.** Record the full hash in `sim/ENVIRONMENT.md`. Every number in the paper is tied to it. The struct offsets in §2 are from master on 2026-10-08 — re-check them against your pinned commit (the `static_assert` in the header is your check).
2. **Determinism.** Greedy decoding (`temp 0`), fixed seed, thinking/reasoning mode **off**, fixed thread count. CPU reductions are order-sensitive across thread counts, so either use `--threads 1` or fix threads and measure the noise floor (§EXP-0.4).
3. **Hash memory, not the file.** For the watchdog (EXP-2/3) the weights you verify are the in-RAM copy. A flip in RAM is invisible if you hash the on-disk file, and can vanish if an mmap'd page is evicted and reloaded. Decide and record an mmap policy: run `--no-mmap` (weights in writable anonymous memory) **or** mmap + `--mlock`. Recommended: `--no-mmap` for all experiments.
4. **Threat-model statement to keep visible.** You flip an *arbitrary chosen bit* in software. Real Rowhammer cannot target any bit freely, so your attacker is **strictly stronger** than a physical one — your watchdog requirements are therefore conservative (a feature, state it). You are modelling integrity, not availability.

---

## 2. The structure you are attacking (verified)

`QK_K = 256`, `K_SCALE_SIZE = 12`, `ggml_half = uint16_t` (IEEE-754 half).

```c
typedef struct {                    // sizeof == 144 bytes
    ggml_half d;     // offset  0, 2 bytes — super-block scale for the 6-bit scales
    ggml_half dmin;  // offset  2, 2 bytes — super-block scale for the 6-bit mins
    uint8_t scales[12]; // offset  4, 12 bytes — eight 6-bit scales + eight 6-bit mins, bit-packed
    uint8_t qs[128];    // offset 16, 128 bytes — 256 weights, 4 bits each
} block_q4_K;
```

**Dequantisation (per block, 8 sub-blocks of 32 weights):**
```
w = (d · sc_j) · q  −  (dmin · m_j)
```
where `q` is the 4-bit quant (0–15), and `sc_j`, `m_j` are the 6-bit scale/min for sub-block `j` unpacked from `scales[]`.

**Why this makes the project interesting — the blast radius per byte:**

| Flip in… | Bytes/block | Weights affected | Expected effect |
|---|---|---|---|
| `d` exponent (offset 0–1) | 2 | **all 256** | catastrophic, *loud* (gibberish) |
| `dmin` exponent (offset 2–3) | 2 | **all 256** (offsets) | large, loud |
| `d`/`dmin` mantissa LSBs | — | all 256, tiny | small, *quiet* |
| one 6-bit `sc_j`/`m_j` (offset 4–15) | — | 32 | intermediate, localised |
| one `qs` nibble (offset 16–143) | — | **1** | bounded, *quiet* |

The high-value bytes sit at a **regular stride**: bytes `[144·k : 144·k+4]` for every block `k`. That one fact is the EXP-2 tiered policy.

The tension that carries the paper: the *loud* flips are trivial for a behavioural probe to catch but are also where an attacker gains least stealth; the *quiet* flips (single `qs`, mantissa LSB, targeted `sc`) are where behavioural monitoring fails and a hash layer earns its cost. EXP-1 measures this; EXP-3 weaponises it.

---

## 3. Fault-injection strategy (two routes, used for different experiments)

- **RQ1 is about effect, not detection** → flip in a **copy of the GGUF file**, then load fresh and measure. Simple, reproducible, parallelisable. The file-vs-memory subtlety is irrelevant here because you reload.
- **RQ2/RQ3 are about detection** → flip in the **live memory** of the running process, because latency and the memory-vs-file distinction are the whole point.

### Route A — file flip (EXP-1)
Parse the GGUF to get each tensor's data offset, dims, and quant type (use the `gguf` Python package shipped with llama.cpp). For a `Q4_K` tensor, block `b` starts at `tensor_data_offset + 144·b`; apply §2 offsets within the block. Flip, save to a scratch copy, load, measure. Never mutate the original model file.

### Route B — live-memory flip (EXP-2/3)
Pick **one**:
- **B1 (in-process, recommended):** a small C++ tool linking `libllama`, or a minimal patch, that walks ggml tensors, filters `GGML_TYPE_Q4_K`, takes `tensor->data`, and flips the target bit in place between tokens. Most precise; cleanest for controlled latency measurement.
- **B2 (external attacker, for the realism demo):** a separate process that computes the target virtual address in the running `llama-cli`/`llama-server` and flips it with `process_vm_writev` (Linux). More fiddly (locate the mapping, compute addresses) but it makes the PoC a genuine *external-attacker-vs-external-watchdog* artifact rather than an ablation — strong for the "AI attacks AI" framing. Keep B1 as the scientific backbone and use B2 once for a credibility demonstration.

---

## 4. Metrics (shared across experiments)

| Metric | Tool / method | Role |
|---|---|---|
| **Perplexity (ΔPPL)** | `llama-perplexity` on a fixed held-out corpus slice (e.g. a wikitext chunk) | primary continuous damage |
| **Task accuracy (Δacc)** | fixed small MCQ/QA subset (few hundred items), greedy | interpretable, coarse |
| **KL divergence / top-1 agreement** | next-token distribution vs clean model on a fixed probe set, greedy, fixed seed | **most sensitive — drives the stealth frontier** |
| **Fluency / gibberish flag** | score the model's own output under the *clean* model, or a repetition/length heuristic | proxy for "a human would notice" |

ΔKL is the metric that separates *quiet* from *loud* flips when ΔPPL smears them together. Report **distributions with confidence intervals**, never single points — you are sampling blocks.

---

## 5. Directory layout to create

```
sim/
  ENVIRONMENT.md          # commit hash, model tag+sha256, OS, CPU, thread count, mmap policy
  protocol.md             # this file
  lib/
    gguf_map.py           # parse GGUF -> tensor offsets/types; block/field address helpers
    flip.py               # file-flip (Route A); address calc for live flip
    flip_live.{cpp,py}    # Route B
    metrics.py            # PPL / acc / KL / fluency wrappers
    manifest.py           # per-region baseline hashes for the watchdog
  exp0_harness/  runbook.md  run.sh  results/
  exp1_sensitivity/ runbook.md  run.sh  results/
  exp2_watchdog/ runbook.md  watchdog.{cpp,py}  run.sh  results/
  exp3_detectors/ runbook.md  probes.txt  run.sh  results/
  results/  figures/  ai_usage.md   # keep logging GenAI use for the RUC declaration
```

Every `run.sh` writes raw rows to `results/*.csv` plus a `meta.json` (commit, model, seed, timestamp). Analysis reads CSVs; never hand-edit numbers.

---

## EXP-0 — Harness & baseline (prerequisite)

**Goal:** deterministic runner, working flip at a known coordinate, and a noise floor.

1. Build llama.cpp at the pinned commit. Record `ENVIRONMENT.md`.
2. Fetch the chosen Qwen Q4_K_M GGUF (small variant). Record its sha256.
3. **Deterministic runner**: wrap `llama-cli`/`libllama` with `temp 0`, fixed seed, reasoning off, fixed threads. Confirm identical output across two clean runs on the probe set.
4. **Noise floor**: run each metric **clean vs clean** ≥5 times. Record the spread. Any flip effect smaller than this is noise — this threshold gates every later "detected a change" claim.
5. **Baseline manifest**: compute per-tensor (and per-block-chunk) hashes of the loaded weights → `manifest.py`. This is the watchdog's reference.
6. **Smoke test the flipper**: flip the exponent of `d` in one mid-network tensor block (offset 0, bit 14). Expect a large, obvious output change. If nothing changes, your offset math or target region is wrong — **stop and fix before EXP-1.**

**Acceptance:** clean runs reproducible; noise floor recorded; a single known flip produces a measurable, repeatable change.

---

## EXP-1 — Q4_K field sensitivity map (RQ1) — the core

**Question:** How does damage depend on *which field and bit* is flipped, and where in the network?

**Factors (independent variables):**
- **field** ∈ {`d`, `dmin`, 6-bit `sc_j`, 6-bit `m_j`, `qs` nibble}
- **bit position** within the field (fp16: sign / 5 exponent / 10 mantissa; 6-bit: 6 positions; nibble: 4 positions)
- **location**: layer-depth bucket (early / mid / late) × tensor role (attention vs FFN vs embedding vs output head)
- **flip count N** ∈ {1, small} — start with **1**

**Procedure:**
1. For each (field, bit, location) cell, sample **K blocks** (start K≈30; raise if CIs are wide).
2. For each sample: Route-A file flip → load → record ΔPPL, Δacc, ΔKL, fluency flag → one CSV row.
3. Aggregate per cell: median + CI, and the full distribution.

**Outputs:**
- **Damage-per-field/bit table + plots.**
- **Damage-per-byte ranking** → this is the input to EXP-2's tiered policy. (Expect `d`/`dmin` exponent bytes to dominate per-byte; confirm, don't assume.)
- **Stealth frontier**: scatter ΔKL (or ΔPPL) vs fluency-detectability. The interesting region is **high-damage, behaviourally quiet** — flips that only a hash layer catches. Mark it.

**Acceptance:** every cell has ≥K samples with CIs tighter than the EXP-0 noise floor; the ranking and the stealth frontier are reproducible from the CSVs. Re-run headline cells on the larger model; report both sizes and **do not generalise across model size** beyond what you measured.

---

## EXP-2 — Prioritised watchdog: detection latency vs throughput cost (RQ2)

**Question:** For a fixed throughput budget, can a structure-aware verifier detect high-impact flips faster than naive approaches?

**Build:** an external asynchronous verifier (separate thread or process) that periodically hashes memory regions and compares to the EXP-0 manifest, timestamping any mismatch.

**Verification policies (the independent variable):**
- **A — uniform:** hash the whole model every period `T` (the RADAR-style naive baseline).
- **B — tiered / structure-aware:** hash the high-sensitivity bytes — `[144·k : 144·k+4]` for all blocks `k` (the `d`+`dmin` fp16), optionally `scales[]` too — at high frequency `f_hi`; hash the bulk `qs` at low frequency `f_lo`. Frequencies derived from the EXP-1 ranking.
- **C — random sampling:** hash a random fraction of blocks each cycle (coverage accrues over time) — a cheaper baseline to beat.

**Also vary:** hash **granularity** (whole-tensor vs block-chunk — localisation vs overhead), and cycle period.

**Metrics:**
- **Detection latency** (flip→alarm), broken down by *which field* was hit.
- **Throughput cost**: tokens/sec watchdog-on vs off (on CPU the real cost is memory-bandwidth contention, not just CPU%); record CPU% and bandwidth too.
- **Pareto frontier**: latency vs overhead across policies.

**Headline result:** at a fixed overhead budget, tiered (B) should detect high-impact flips faster than uniform (A) and sampling (C). **Hypothesis — prove it with the frontier, don't assert it.** Use live flips (Route B) spanning EXP-1's field classes as the injection set.

**Acceptance:** latency distributions per policy and per field; a Pareto plot; the budget at which tiered wins (or the honest finding that it doesn't).

---

## EXP-3 — Hashing vs behavioural probes + adaptive attacker (RQ3)

**Question:** What does each detector family catch, what does it miss, and does an attacker who knows the probes defeat them?

**Two detectors on EXP-1's flip set (spanning the stealth frontier):**
- **Hash-based** (from EXP-2): catches *any* byte change; impact-agnostic; cost = memory bandwidth.
- **Behavioural canary probes:** a fixed set of `k` probe prompts (`probes.txt`); each cycle, compare greedy output / logits / KL to baseline. Catches *functional* deviation; cost = inference compute; blind to flips that don't move probe outputs.

Plot **detection rate vs flip-impact** for each. Expected story: hashing catches everything incl. quiet/targeted flips at constant cost but has no notion of "did it matter"; probes catch loud flips cheaply but miss stealthy ones and anything in rarely-exercised weights.

**Adaptive attacker (the examiner-proofing step):** choose a flip that is **quiet on the probe set** (ΔKL≈0 on `probes.txt`) but **changes held-out behaviour** (ΔKL>0 on a disjoint held-out set) — e.g. search EXP-1 candidates for exactly this gap, or a single targeted-token flip in the spirit of PrisonBreak. Show the probe misses it and the hash catches it. Even the minimal search version demonstrates the gap and concretely grounds the "AI attacks AI" threat model.

**Conclusion this licenses:** a **layered** watchdog — hashing for integrity (catches stealth/targeted), probes for cheap functional alarms. This is the direct answer to "why not just monitor behaviour?"

**Acceptance:** per-detector detection-vs-impact curves; at least one concrete adaptive flip that probes miss and hashing catches, reproducible from a seed.

---

## 6. Threats to validity — pre-register these now

- **Software flips ≠ Rowhammer.** You flip arbitrary bits → strictly stronger attacker → conservative requirements. State it in the method, not the discussion.
- **CPU threading nondeterminism.** Mitigated by the EXP-0 noise floor and fixed threads.
- **mmap / page-cache.** Hash memory, not file; mmap policy recorded.
- **Model size.** Small vs large may differ in sensitivity; report both, don't extrapolate.
- **Sampling / multiple comparisons.** Distributions + CIs, fixed K per cell, seeds logged.
- **Probe-set coverage (EXP-3).** Behavioural results are only as good as the probe set; the adaptive attacker exists precisely to expose this — say so.

## 7. Execution order for an agent

1. EXP-0 fully (gate: smoke-test flip works, noise floor recorded).
2. EXP-1 on small model → ranking + stealth frontier. **Checkpoint with a human before EXP-2** (the ranking shapes the watchdog design).
3. EXP-2 (tiered vs uniform vs sampling) on small model.
4. EXP-3 incl. one adaptive flip.
5. Re-run EXP-1 headline cells + the EXP-2/3 headline on the larger model.
6. Keep appending to `sim/ai_usage.md` throughout for the RUC GenAI declaration.
