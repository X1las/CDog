# LM-Fix: how bit-flip detection works

LM-Fix is a proposed integrity-monitoring and recovery framework for language
models. Its detection check asks whether a fixed input still produces the
expected internal tensor. It does not decide whether a generated answer
“sounds wrong,” and a mismatch flags a changed computation rather than
identifying a particular weight or bit.

## Detection, step by step

1. **Record a healthy reference.** With the model in a known-good state, run a
   fixed test vector through it. A *hook* captures the output tensor from the
   final Transformer layer, before sampling selects the next token. LM-Fix
   stores that tensor as the reference for later audits.
2. **Generate and hold the user response.** The framework generates a response
   to the user’s prompt. The paper describes verification on every prompt
   before the response is delivered; verification can run alongside response
   generation.
3. **Run the audit probe.** Feed the same fixed test vector through the current
   model and capture the tensor at the same point. The paper’s *Test Vector
   Length* (TVL) is the number of input tokens in this probe; the probe is used
   to generate one output token.
4. **Compare with the reference.** Algorithm 1 compares the hooked tensor with
   the stored reference. If they differ, LM-Fix marks the model as faulty and
   withholds the response from normal delivery while recovery is attempted.
   If they match, the response can be delivered.

The tensor acts like a numerical fingerprint of the model’s computation for
that particular probe. A bit flip that changes model weights can alter this
fingerprint even when the user-facing text still appears plausible. But the
probe is not a complete proof that every weight is intact: a fault may not
affect the audited tensor for this input, or may have too little effect to be
detected.

## Sensitivity and cost

TVL controls the size of the probe. Longer test vectors generally improve
detection coverage, especially for single-bit flips, but require more
computation. In the paper’s evaluation, TVL 200 produced over 90% detection
accuracy across the tested models; larger TVLs exceeded 99% in some
configurations. Multiple flips were detected at close to 100% in reported
experiments. At TVL 200, reported runtime overhead ranged from about 1% to
7.7%, depending on model and configuration. These are experimental results,
not a guarantee for other models, hardware, or fault patterns.

## What a mismatch means—and what it does not

- **It means:** this test no longer produces the reference internal result,
  which LM-Fix treats as evidence of parameter or model-state corruption.
- **It does not mean:** the audit has already found the changed parameter or
  bit. Detection and localization are separate stages.
- **A passing audit is not proof of total integrity:** it only establishes
  that the checked result matched for this probe. The paper reports some
  undetected flips, concentrated in less significant parameter bits.
- **It is not a semantic check:** LM-Fix compares tensors rather than scoring
  the quality or truthfulness of the generated response.

## Recovery after a failed audit

The paper’s recovery procedure narrows down the fault before repairing it:

1. Clear the system cache and rerun the check. If the fault came from corrupted
   cached state, this may resolve it without changing weights.
2. If the mismatch remains, compare each layer’s output against stored
   layer-output references to identify suspect layers.
3. Within a suspect layer, use column and row searches over the weight matrix
   to narrow down suspect parameter locations.
4. Use stored redundant reference data and a system of linear equations to
   reconstruct the affected parameter values, rather than reloading the full
   model.
5. Verify the repaired model again and regenerate the user response from the
   restored model. The framework can alert an administrator if it cannot
   restore a healthy state.

These are the method as described in the paper. It does not fully specify
deployment details such as how reference data is protected or how comparisons
should account for nondeterministic hardware.

## Source

“LM-Fix: Lightweight Bit-Flip Detection and Rapid Recovery Framework for
Language Models,” especially the framework overview, Detection Methodology,
Recovery Methodology, and evaluation sections. The scanned copy is
[`references/LM-Fix Lightweight Bit-Flip Detection and Rapid Recovery Framework for Language Models Enhanced Reader.pdf`](../references/LM-Fix%20Lightweight%20Bit-Flip%20Detection%20and%20Rapid%20Recovery%20Framework%20for%20Language%20Models%20Enhanced%20Reader.pdf).
The paper is also available at [arXiv:2511.02866](https://arxiv.org/abs/2511.02866).
