# cdogsim

A framework for bit-flip experiments on quantized language models. It flips chosen bits in a GGUF model file, then measures how the model's answers, output distribution, accuracy and speed change.

> For every point of a sweep, a method runs an attack on a model served by a backend, and records measures.

| concept | what it is | defined in |
|---|---|---|
| **model** | the GGUF file under attack | [configs/models.yaml](configs/models.yaml) |
| **backend** | the program that runs the model: `llamacpp` | [configs/backends.yaml](configs/backends.yaml), [cdogsim/backends/](cdogsim/backends/README.md) |
| **attack** | which bits are flipped (`type`), and where (`where`) | [cdogsim/attacks/](cdogsim/attacks/README.md), [cdogsim/where/](cdogsim/where/README.md) |
| **measure** | what is recorded: answers, KL divergence, perplexity, HellaSwag accuracy, speed | [cdogsim/measures/](cdogsim/measures/README.md) |
| **method** | the steps of one condition: `flip_measure_restore` | [cdogsim/methods/](cdogsim/methods/README.md) |
| **sweep** | what varies between conditions, and how many seeds | the simulation file |

A **simulation** is one YAML file in [simulations/](simulations/README.md) that names one of each:

```yaml
# simulations/random_vs_targeted.yaml (comments removed; backend and method are left at their defaults)
description: Do random bit flips hurt the team model as much as flips aimed at its quantization scales?
model: qwen3.5-0.8b
attack: {type: random_bits, where: file}
measures:
  prompt_bank: {bank: short}
  fluency: {chat: true}
  perf: {}
sweep:
  arms:
    random: {attack.num_flips: [8, 64, 512, 4096, 32768]}
    targeted: {attack.type: block_field, attack.qtype: Q8_0, attack.field: d, attack.bit: 14, attack.num_flips: [1, 3, 8]}
    float_exponent: {attack.type: float_field, attack.field: exponent, attack.num_flips: [1, 3, 8]}
  seeds: 10
  baseline_every: round
```

### Encrypted-model comparison

[`simulations/encrypted_model.yaml`](simulations/encrypted_model.yaml) compares the same ciphertext
bit flips under AES-GCM and AES-CTR before inference. GCM authenticates its ciphertext and rejects
modified data; CTR does not authenticate, so a corruption that passes byte verification is measured
as modified plaintext. This experiment illustrates those integrity differences, not a guarantee of
any particular model answer: encryption does not promise that an inference will be correct or
predictable.

After installing the project dependencies and fetching the configured model, validate and run it
with `cdogsim check encrypted_model` and `cdogsim run encrypted_model`.

## Quick start

In the VM (setup in the [repository README](../README.md)), from `/cdog`:

```bash
cdogsim check smoke       # validate, list the conditions, estimate the time, check the model fits in RAM
cdogsim run smoke --new   # run on the 0.5B smoke model: a few minutes
cdogsim report smoke      # write sim/results/smoke/<run>/summary.md
```

`--new` starts a fresh run folder. Without it, `run` resumes the newest run of the same simulation, and most simulations already have a finished run committed.

## Documentation

| topic | file |
|---|---|
| the available simulations; the simulation file, key by key | [simulations/README.md](simulations/README.md) |
| commands, machine profiles, long runs, failed conditions | [docs/running.md](docs/running.md) |
| what a run folder holds; how the report classifies flips | [docs/results.md](docs/results.md) |
| models, backends, datasets, machine profiles | [configs/README.md](configs/README.md) |
| question banks | [prompts/README.md](prompts/README.md) |
| each attack, measure, method and backend, with its parameters | the README in its folder under [cdogsim/](cdogsim/) |
| how the framework is built, and why | [docs/design.md](docs/design.md) |

## Extending

| to add | do this |
|---|---|
| a simulation | copy a file in `simulations/`, edit it, run `cdogsim check` on it |
| a model | add an entry to `configs/models.yaml`, then run `cdogsim fetch <name>` |
| a question bank | add a file to `prompts/` ([format](prompts/README.md#format)) |
| an attack, measure or method | add one file to its folder in `cdogsim/`, copying a short one such as `attacks/random_bits.py`, then run `cdogsim docs`. A block registers itself by name; nothing else needs editing |

## Development

Simulations run on Linux only: in the VM, or natively. A native setup for development:

```bash
sudo apt install python3-venv libgomp1
python3 -m venv ~/venv && ~/venv/bin/pip install -e "sim[dev]"    # from the repository root
~/venv/bin/cdogsim fetch llamacpp wikitext2 hellaswag qwen2.5-0.5b-q4km
~/venv/bin/cdogsim doctor
cd sim && ~/venv/bin/pytest
```

The backend tests run the real `llama-server` and `llama-perplexity` on the smoke model, and are skipped where those aren't fetched (as in CI). After changing a parameter or its description, run `cdogsim docs`: a test fails while a generated reference is out of date.
