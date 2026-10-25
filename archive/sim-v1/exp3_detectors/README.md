# EXP-3 — Hashing vs behavioural probes + adaptive attacker (RQ3)  ·  **NOT RUN — gated on EXP-1/EXP-2**

Nothing here has been executed; no result in this folder is a finding.

## What EXP-0/1 already tell you about this experiment (hypotheses to test here, not results)
- **Any non-trivial weight change moves the output.** Because Q4_K inference quantises activations to int8 in every matmul, even the
  smallest perturbation (`d` mantissa LSB of one block) re-rolls rounding downstream and gives mean KLD ~6e-3 in early layers
  (`../exp0_harness/results/floor_by_layer.png`). A probe that compares logits *bit-exactly* to a baseline therefore has no false alarms and
  may detect almost every flip in an exercised dense layer. The protocol's premise "probes miss quiet flips" holds for a *thresholded* probe
  (KLD > floor) and for **unexercised weights** (EXP-1 control: a x65536 `d` flip in an embedding row for a token absent from the text gives exactly 0).
  The detector comparison must therefore include **both** a thresholded and a bit-exact probe, or the conclusion will depend on an arbitrary threshold.
- Flips that change behaviour but keep the text fluent exist (EXP-1 smoke: `qs` MSB and `sc` MSB flips changed the answer, no gibberish) —
  candidates for the adaptive attacker's search space.

## Needed first
`probes.txt` (k probe prompts), a disjoint held-out set (not `data/eval_wiki.txt`'s first 512 tokens), EXP-1's flip set.

## Intended layout (per protocol)
`README.md` (this) · `probes.txt` · `run.sh` · `results/`
