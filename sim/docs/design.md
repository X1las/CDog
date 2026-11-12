# Design

How `cdogsim` is built, and why. For using it, start at the [sim README](../README.md).

## Overview

A simulation is one YAML file naming a model (a GGUF file pinned by sha256), the backend that runs it, an attack (which bits to flip, and where), the measures to record, and a sweep (what varies, and how many seeds). `cdogsim run` first writes the complete list of conditions to `plan.csv`, then executes it. For each condition, the method flips the bits, runs the measures, restores the model, and appends one row to `rows.csv`. A stopped run resumes where it stopped. `cdogsim report` turns the rows into tables and figures. Before a run, `cdogsim check` refuses a simulation that can't work on the machine; `cdogsim doctor` checks that the machine gives repeatable results.

## Layout

```
sim/
  simulations/   one YAML file per experiment
  configs/       models, backend, datasets, machine profiles (+ the generated JSON schema)
  prompts/       question banks for prompt_bank
  data/          the committed evaluation text
  results/       one folder per run
  tests/         pytest
  cdogsim/
    attacks/  where/  measures/  methods/  backends/   the building blocks, one file each
    gguf/          tensor map of a GGUF file; bit addressing inside quantized blocks
    blocks.py      the block interfaces          registry.py   name -> class
    config.py      pydantic models of every config file, with the parameter descriptions
    simulation.py  a simulation file -> the blocks that run it
    sweep.py       the sweep -> plan.csv          runner.py     plan.csv -> rows.csv, resumable
    report.py      rows.csv -> summary.md and figures
    check.py  doctor.py  fetch.py  environment.py  docs.py  cli.py
```

## Building blocks

There are five kinds of block: attack, where, measure, method and backend. Each block is one class in one file, registered under the name a simulation file uses. Adding a block means adding a file; nothing else changes. Each folder's README documents its blocks and how to add one.

The rules that keep the blocks small and testable:

- **Parameters are pydantic models with a description on every field.** Unknown keys are rejected, so a typo fails in `check` instead of being ignored. The descriptions are the documentation: `cdogsim docs` generates every reference table from them, and the JSON schema that gives editors autocomplete.
- **An attack only chooses bits.** Choosing is a pure function of the tensor map and a random generator, so it is tested without a model. Writing the bits, into a file now or into a running process later, is the job of a separate `where` block, shared by every attack. `where: stored` bends this rule: see [Extension points](#where-stored-and-the-rule-it-bends).
- **A measure never reports a pass it didn't measure.** A measure that can't run, or is skipped by a condition such as `only_if_kld_above`, leaves its columns empty and records why.
- **A corrupted model's failure is a result.** A backend never raises when the model hangs, crashes or fails to load; it returns a status, which the measures record.
- **A backend declares its capabilities** (`generate`, `perplexity`, `hellaswag`, `pid`), and each measure declares what it needs, so `check` refuses an impossible combination before anything runs.
- **A method may call the attack and the measures as often as it likes.** `flip_measure_restore` calls each once per condition; a search method can loop.

## Execution

- **Plan first.** The runner writes every condition to `plan.csv` before running any, and `cdogsim plan` prints that list without running. The plan is the record of what was intended; `rows.csv` is the record of what ran.
- **Deterministic draws.** A condition's random draw depends only on `sweep.seed` and the condition's key, so a re-run, a resumed run or a run with another worker count flips the same bits. The sampled design is prefix-stable: raising `k` adds draws without changing the existing ones.
- **Resumable.** `rows.csv` is append-only, and a resumed run skips the keys already in it. Each worker flips its own scratch copy of the model and journals every flip before writing it, so a copy left flipped by a crash is rolled back on the next start.
- **One clean reference per run.** The measures run once on the clean model; each condition is compared against that reference.
- **Interleaved baselines.** Clean conditions between the attacked ones show drift in the host over a long run.

## Reproducibility

- **Everything downloaded is pinned by sha256:** the llama.cpp release, every model, every dataset. A model's identity is its hash, never a tag that can move. The evaluation text is committed, with its licence, and `doctor` rebuilds it from the official WikiText-2 download to confirm the hash.
- **The clean model is exactly repeatable.** Clean against clean gives a KL divergence of exactly zero, across repeats and thread counts, on the CPU backend with greedy decoding. `doctor` checks this on every machine, and `determinism.yaml` measures it in full. Any non-zero difference in an attacked condition is therefore caused by the flips.
- **Two llama.cpp flags are fixed.** `-lm none` loads the weights into private memory rather than mapping the file, and `--no-repack` keeps them in the file's own layout, so the bytes an attack addresses in the file are the bytes the model computes with. `check` warns when either is removed.
- **Every session is recorded.** `environment.json` holds the machine, profile, versions, model hash and quantization mix, and git commit for each session of a run, so results from different environments are never mixed without a label.
- **One reference environment.** Simulations run in a Debian 13 VM, which is identical on Windows and Linux hosts, or natively on Linux for development. llama.cpp comes as the official prebuilt binary, so nothing is compiled inside a small VM.

## Choices and their reasons

| choice | reason |
|---|---|
| Flips are drawn uniformly over the candidate bits, so a tensor's share is proportional to its size | this is how a physical memory fault would land |
| Attacks skip tensors the text path never runs, by default, and every flip is labelled `exercised` or not | a flip in an unused tensor (a vision encoder, a multi-token-prediction head) can't change any measured output, and would dilute every rate |
| `qwen3.5-0.8b` is the text-only model file | the variant with a vision encoder doesn't load in the pinned llama.cpp, and its extra tensors are never run by text prompts |
| The targeted attack on `qwen3.5-0.8b` flips exponent bits of the fp16 scale `d` of its Q8_0 blocks | the model is 99.8 % Q8_0, and one scale governs all 32 weights of its block |
| The noise floor is measured with the smallest possible flips, not clean against clean | clean against clean is exactly zero, so it is a determinism check; any real weight change already shifts the output slightly, and that shift is the floor |
| Generation in `fluency` can be limited to conditions where KL divergence moved, plus a fixed audit sample | generation is the most expensive measure; the audit sample checks that the trigger misses nothing |
| Manifests store every flip, never just the seed | a manifest stays valid even if the drawing code changes; gzipped, even 32,768 flips take about a megabyte |
| Prompts the clean model answers wrongly stay in the banks | a bank needs consistent clean answers, not correct ones: `n_same_as_clean` detects any change |
| Results are CSV and markdown committed to git; models, builds and scratch files never are | results are reviewable in a pull request; anything large is gzipped |

## Libraries

| need | library |
|---|---|
| config files, validation, parameter documentation | pydantic, PyYAML |
| command line | Typer, rich |
| GGUF parsing and dequantization | gguf (gguf-py) |
| model download and cache | huggingface_hub; plain HTTPS plus a sha256 check for direct URLs |
| talking to `llama-server` | requests |
| CPU and memory monitoring | psutil |
| tables, figures, statistics | pandas, matplotlib, scipy |
| tests | pytest |

Considered and not used:

- **Hydra** splits one experiment over many small files with composition rules to learn; a single YAML file per simulation reads more easily.
- **MLflow, Weights & Biases** need a server or an account; CSV and markdown in git are easier to review.
- **lm-evaluation-harness** depends on PyTorch, too heavy for small VMs; `llama-perplexity` already runs HellaSwag.
- **Fault-injection libraries** (PyTorchFI and similar) target PyTorch models, not GGUF files. The bit flipping is built on gguf-py and numpy instead.

## Extension points

The interfaces leave room for work not built yet:

- **`where: live`** flips the memory of the running `llama-server` process instead of a file. The backend's `pid` capability and the fixed `--no-repack` flag exist for it; `check` refuses `live` on a backend without them.
- **A method around a live flip** can measure the model before, during and after the flip, without reloading it.
- **A search method** can try candidate flips one at a time and keep the ones that move the model towards a chosen output. It needs a measure that returns a continuous score, such as the probability of a chosen answer.

### `where: stored`, and the rule it bends

`where: stored` (docs/at-rest/PLAN.md, step 3) flips the model as it is stored at rest, encrypted or compressed, and decodes it before the backend loads it. A compressed file has no tensor map, and damage in storage ignores tensor boundaries, so here **the attack doesn't choose which weights are hit**. The where block offers the attack one pseudo-tensor, `(stored)`, spanning every stored byte (header, padding, tag and frame bytes included), through `Where.attack_map`. `random_bits` draws uniformly over it, as it would over any tensor, and the attack stays a pure function of a map and a random generator. What the drawn bits became is known only after decoding: an XTS flip scrambles 16 bytes, a zstd flip can change none or thousands, an AES-GCM flip makes the decoder refuse. So the where block reports it, in `last_decode`, and the `decode_status` measure labels the decoded change against the pristine tensor map: region, tensors and weight change. The rule becomes: *an attack chooses bits in the address space the where block offers; the where block says what they did to the model.* With `where: file` the two are the same, and nothing changes.

The other parts of this:

- **A refused decode is a counted result, not an error.** The backend gets a file it can't load, so the measures record `load_failed` as they would for any broken model, and `decode_status` records `refused`. The row's status stays `ok`.
- **A where block can take parameters** (`attack.where: {type: stored, codec: aes_xts}`). A bare name still works, and `config.yaml` keeps writing one.
- **Arms can change the where block.** Each worker opens one session per where setting the plan uses, the first time a condition needs it.
- **Only `random_bits` may be used with `stored`.** `check` refuses the field attacks, whose coordinates belong to the decoded tensors.
- **`plain` is the regression guard.** The `plain` codec stores the file as it is, so the same bits give a file identical byte for byte to the one `where: file` gives. A test checks this.
