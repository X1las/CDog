# LM-Fix: terminology, detection and recovery

[Index](README.md) | [Watchdog tests](watchdog-detectors.md)

Source: [LM-Fix: Lightweight Bit-Flip Detection and Rapid Recovery Framework for Language Models](../references/LM-Fix%20Lightweight%20Bit-Flip%20Detection%20and%20Rapid%20Recovery%20Framework%20for%20Language%20Models%20Enhanced%20Reader.pdf), Tahmasivand et al., arXiv:2511.02866v1. Page numbers below refer to the PDF. These notes describe the paper, not an implementation or evaluation in this repository.

## Basic concepts

- A **scalar** is one number, a **vector** is a one-dimensional array, and a **matrix** is a two-dimensional array. All are examples of **tensors**, the broader term for arrays with zero or more dimensions.
- Text is split into an **ordered sequence of tokens**, such as word pieces. Each token is represented by a discrete token ID. The model looks up each ID in an embedding table to obtain its numeric **embedding vector**: the token and its vector representation are distinct. These vectors are arranged into a tensor, often with dimensions such as batch size, token count and hidden size. Position information is also incorporated. Later layers produce contextual representations, influenced by other tokens.
- **Inference** means using an already-trained model to process an input and generate output, not training the model.
- A model has many **layers** that transform intermediate numeric data. A **layer output**, or activation, is the tensor produced by a layer. In a transformer, attention and feed-forward operations are among these transformations.
- A **weight matrix** is a table of learned parameters used in a layer's computation. A bit flip changes the stored representation of a parameter and can change the layer's output and later computations.

## The test vector and detection

The paper uses **test vector** for a fixed, known audit input, not something the model must learn (pp. 2-4). For detection, it is useful to think of it as a system-chosen, prompt-like token sequence: it is processed through the model independently of the user's prompt. It need not be meaningful text, and the paper does not specify the exact token sequence or how it was selected. A fixed sequence is reused; it is not randomly regenerated for every audit.

As with a normal input, token IDs are represented numerically inside the model. LM-Fix runs the test input to generate one output token and uses a hook to capture an internal output tensor before sampling. It compares that tensor with a reference recorded from the clean model. A mismatch flags a fault. It checks numeric internal results, not whether a generated answer looks correct. With unchanged weights and a sufficiently repeatable inference setup, the same test should produce the same checked tensor; checking before sampling avoids sampling randomness, but does not by itself guarantee bitwise deterministic computation.

The operational sequence is:

1. **Enroll a clean model.** Run the fixed test vector through the known-healthy model and store the resulting hooked tensor as the reference.
2. **Generate a user response.** Process the user's prompt with the current model. In per-prompt mode, the paper describes verification after response generation but before delivery, and also says detection can run in batch alongside generation. It separately allows periodic checks; periodic mode alone does not mean every response has passed a fresh audit.
3. **Run the audit probe.** Run the same fixed test vector through the current model and capture the corresponding tensor at the same hook point.
4. **Compare with the reference.** A matching tensor passes this check. A mismatch indicates that the probe's internal computation changed and flags possible corruption; it does not, by itself, prove the cause is a bit flip or identify the changed parameter.
5. **Gate delivery and recover if needed.** In per-prompt mode, deliver the response after a passing audit. If that audit fails, do not deliver it as verified; enter the separate recovery procedure, then regenerate the user's response using the restored model and verify it.

**Test-vector length (TVL)** is the number of input tokens in the detection test sequence, not the number of audits, model layers or injected flips (p. 5). TVL 200 means a 200-token input for one audit generating one output token. In the reported experiments, a longer test generally improves detection coverage at additional computational cost. Detection may run per prompt or periodically; periodic checks can leave an interval in which corruption is not yet detected.

## Reference data

The paper describes expected outputs recorded from a clean model and later used for comparison or recovery:

1. **Final audit reference** (`Ref_T`): the expected hooked output tensor for the detection input.
2. **Layer-output references** (`LOT_ref`): expected intermediate outputs used to investigate mismatching layers.
3. **Recovery redundancy**: reference outputs from specially constructed layer inputs, used to formulate equations for reconstructing parameters.

The paper reports reference/redundant memory overhead, but does not clearly specify the physical location and protection of each reference (for example, GPU versus host memory). Their integrity and availability are assumptions to examine in a deployment. The detection input and the specially constructed recovery inputs have different purposes; the paper does not provide enough detail to equate them.

## Localization and recovery

After detection, the paper's recovery procedure (Algorithm 2, pp. 4-5) describes:

1. **Clear cache and recheck.** If the hooked output matches again, the procedure returns without changing weights. The paper presents this as a way to resolve cache-related faults; it does not establish that every cache or transient fault can be detected or repaired.
2. **Search layers.** Compare layer outputs for the test input against stored layer references. Mismatches identify suspect layers. An earlier corruption can propagate into later outputs, so a mismatch alone does not necessarily mean that the mismatching layer's own weights are faulty.
3. **Search columns and rows.** For a layer weight matrix, output mismatches help identify candidate columns. The paper then describes rotating the matrix 90 degrees and repeating the search to identify candidate original rows. Intersecting candidate rows and columns produces candidate weight entries; the intersection can contain more candidates than actually corrupted weights. Rotation is a diagnostic reorientation of the numerical table, not a physical rotation of hardware. The paper does not fully specify the implementation and index mapping for this operation.
4. **Reconstruct parameters.** The method uses saved reference data and linear equations to recover original values rather than reload the whole model. Following recovery, the framework rechecks and reprocesses the user's prompt; it describes an administrator alert for persistent faults/deadlock.

A simplified linear layer obeys **y = xW** (possibly with a bias). If a few weights are unknown, known inputs and correct reference outputs give equations constraining them. For example, `y = 2w1 + 3w2` is one equation in two unknown weights; additional independent equations may permit a unique solution. Merely having enough equations is not sufficient if they are dependent. The paper describes specially constructed recovery inputs and reinterpreting weight bit patterns as integers to avoid floating-point reconstruction errors. Exact reconstruction also depends on the probe design, solvability and arithmetic implementation; the paper does not give enough implementation detail to infer that ordinary floating-point linear solves always recover bits exactly.

## Reported results and limits

- The paper reports 500,000 random single-bit fault injections per model and evaluates several models and numeric formats on an NVIDIA A100 80 GB GPU (p. 5). These are the paper's fault-injection results, not measurements of physical attack success or CDog's Q4_K experiments.
- **Correction to the earlier session summary:** Table I (p. 6) reports **91.1%-99.8% single-bit detection coverage at TVL 200**, not over 94% for every model. Its corresponding measured inference overhead is 1.0%-7.7%. For example, LLaMA 2 13B FP16 is 91.1% and Phi 4 mini 3.5B INT8 is 99.8%. The abstract's broader “more than 94%” claim and text's “over 98%” statement do not match every Table I entry. Timing was measured on WikiText prompts generating up to 200 new tokens; it is workload- and hardware-dependent.
- Figure 4 reports detection improving with multiple injected flips, approaching 100% in the plotted experiments. Table II reports 100% detection for the tested configurations of two targeted attacks on LLaMA 3.2 3B FP8; these results do not prove universal coverage.
- Table I reports under 1 KB memory overhead in the detection table, while Figure 7 reports additional **recovery** memory overhead of approximately 1.66%-5.00% depending on model. These should not be combined into a claim that the whole recovery framework costs under 1 KB. The paper does not clearly reconcile all reference-storage accounting.
- The abstract claims over 100x recovery speedup compared with full-model reload; Figure 7 shows speedup relative to cloud reload and different values across models and numbers of faults. It also compares local disk reload. A single speedup should not be generalized to all cases or hardware.
- The paper calls some undetected flips “silent safe bit-flips” based in part on small measured perplexity changes. That observation does not prove that every prompt, downstream task or safety property is unaffected. A fixed probe can miss changes that do not alter its observed tensor, and clean reference data and repeatable computations are prerequisites.

See [watchdog and detector tests](watchdog-detectors.md) for what this repository has and has not evaluated.
