# cdogsim

> For every point of a sweep, a method runs an attack on a model served by a backend, and records measures.

A **simulation** (a test) is one YAML file in `simulations/` that picks one of each:

| word | what it is | where it's defined |
|---|---|---|
| **model** | a GGUF file we attack | `configs/models.yaml` |
| **backend** | the program that runs it: `llamacpp` | `configs/backends.yaml`, `cdogsim/backends/` |
| **attack** | which bits get flipped (`type`), and where (`where: file`, a scratch copy on disk) | `cdogsim/attacks/`, `cdogsim/where/` |
| **measure** | what gets recorded: questions answered, KLD, perplexity, HellaSwag, speed | `cdogsim/measures/` |
| **method** | the steps of one condition: `flip_measure_restore` | `cdogsim/methods/` |
| **sweep** | what varies between conditions, and how many seeds | the simulation file |

```yaml
# simulations/random_vs_targeted.yaml (comments removed). backend and method are left at their defaults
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

Every parameter, with its default, is in the [parameter reference](#parameter-reference) at the end. The design behind it is [03-design.md](../docs/merge/03-design.md).

## Quick start

In the VM (see the [repo README](../README.md)), from `/cdog`:

```bash
cdogsim check smoke     # validates it, lists the conditions, estimates the time, checks it fits in RAM
cdogsim run smoke --new # the 0.5B smoke model, a few minutes
cdogsim report smoke    # writes sim/results/smoke/<run>/summary.md
```

`--new` starts a fresh run folder. Without it, `run` resumes the newest run of the same config, and most simulations here already have a finished run committed (`smoke` included), so nothing would run.

## How to …

| I want to… | Do this |
|---|---|
| run a test | `cdogsim check SIM`, then `cdogsim run SIM`, then `cdogsim report SIM` |
| repeat a committed run from scratch | `cdogsim run SIM --new` |
| make a new test | copy a file in `simulations/`, edit it, run `cdogsim check` on it |
| compare attacks side by side | give the sweep `arms`, as `random_vs_targeted.yaml` does. Each arm fixes some parameters and sweeps others; `--set arm=NAME` runs one arm |
| change a parameter for one run | add `--set path=value`, e.g. `--set attack.num_flips=64` (a swept parameter is narrowed to that value) |
| add a model | add an entry to `configs/models.yaml`, run `cdogsim fetch <name>`, then put `model: <name>` in a simulation |
| attack only some tensors | set `attack.tensors` to a regex; try it first with `cdogsim tensors MODEL -p REGEX` |
| ask other questions | add a bank to `prompts/` ([prompts/README.md](prompts/README.md)), then `prompt_bank: {bank: <name>}` |
| add test logic | add one file in `cdogsim/attacks/`, `measures/` or `methods/` (copy a short one, e.g. `attacks/random_bits.py`), then run `cdogsim docs`. A block registers itself by name; nothing else needs editing |
| run on a weak machine | `--profile low` or `--profile tiny`. `cdogsim check` says up front if the model doesn't fit in RAM |
| read results | open `results/<simulation>/<run>/summary.md`; the raw data is in `rows.csv` |
| run something long | see [Long runs](#long-runs) |

## Simulations

| file | question | from |
|---|---|---|
| `smoke.yaml` | does the pipeline run end to end? (the 0.5B smoke model, a few minutes, any profile) | — |
| `random_vs_targeted.yaml` | do random flips hurt the team model as much as flips aimed at its Q8_0 scales? Three arms, 10 rounds, a baseline per round | CDog's severity sweep (`code/bitflip_disk_short.py`; `bitflip_compare.py` for `results/2026-10-11`) |
| `deep_probe.yaml` | do a few targeted flips break every kind of question, or only some? (the 27-question bank) | CDog's deep probe (`code/bitflip_probe_long.py`) |
| `noise_floor.yaml` | how far does the smallest Q4_K flip move the model, per layer? `report` judges every Q4_K run on the same model against it | sim v1 EXP-0 |
| `determinism.yaml` | is the clean model exactly repeatable, across repeats and thread counts? | sim v1 EXP-0 |
| `v1_smoke_flip.yaml` | does v1's one-bit smoke flip still break the model, at the same address, every time? | sim v1 EXP-0 |
| `q4k_field_sensitivity.yaml`, `q4k_headline.yaml` | which field and bit of a Q4_K block does damage? (v1's `standard` and `headline` plans, flip for flip) | sim v1 EXP-1 |
| `dmin_b13_by_role.yaml` | is `dmin` bit 13 more damaging in some tensor roles? | E3 |
| `hellaswag_panel.yaml` | do the loudest flips push HellaSwag accuracy to chance? | sim v1's accuracy panel |

All but `deep_probe` have a run in `results/`; what the parity runs show is in [06-parity.md](../docs/merge/06-parity.md).

## Setup

**In the VM** (see the repo README): nothing to do, provisioning installs everything.

**Natively on Linux** (for development only; runs are Linux-only):
```bash
sudo apt install python3-venv libgomp1
python3 -m venv ~/venv && ~/venv/bin/pip install -e "sim[dev]"    # from the repo root
~/venv/bin/cdogsim fetch llamacpp wikitext2 hellaswag qwen2.5-0.5b-q4km
~/venv/bin/cdogsim doctor
```

## Commands

`SIM` is a file, or the name of one in `simulations/`. `--profile` defaults to the size the VM was built with; `--set path=value` changes one parameter for one run, e.g. `--set attack.num_flips=64` (a swept parameter is narrowed to that value).

| command | does |
|---|---|
| `cdogsim doctor [--profile P] [--model M]` | checks the machine (Linux, AVX2, RAM for the profile, work folder on a local disk), the pinned downloads, and the model: a short answer asked twice, and two clean runs that must give identical logits |
| `cdogsim fetch NAME...` | downloads a model, a dataset, or `llamacpp` by its name in `configs/`, verifies its sha256, and prints a model's real quant mix |
| `cdogsim check SIM [--profile P] [--set ...]` | validates every name and parameter, lists the conditions, and refuses what can't work: a model that doesn't fit the profile's RAM or disk, a measure the backend can't serve. Runs nothing |
| `cdogsim plan SIM [--set ...] [--out F]` | prints every condition in run order |
| `cdogsim run SIM [--profile P] [--set ...] [--limit N] [--retry-failed] [--redo KEY] [--max-minutes M] [--new]` | runs it; running it again resumes the matching run folder |
| `cdogsim report RUN` | writes `summary.md` and `figures/`; `RUN` is a run folder, `results/<sim>/latest` or a simulation name |
| `cdogsim tensors MODEL [-p REGEX] [--exercised-only]` | lists tensors, to try an `attack.tensors` filter |
| `cdogsim docs` | regenerates the parameter reference below and `configs/simulation.schema.json` |

**A run** (method `flip_measure_restore`) first measures the clean model once, then for each condition flips the bits in a scratch copy, runs the measures in file order, and restores the copy. **A run folder** is `results/<simulation>/<YYYY-MM-DD_HHMM>/`. It holds `config.yaml` (the simulation with every default filled in), `environment.json` (one record per session: machine, build, model hash and quant mix, git commit), `plan.csv` (every condition, in order), `reference.json` (the clean model's numbers), `rows.csv` (one row per finished condition, append-only; the last row of a key counts), `answers.csv.gz` (one row per condition and question, when `prompt_bank` runs), `manifests/` (each condition's full flip list with the bytes before and after, gzipped JSON lines), and after `cdogsim report`, `summary.md`, `figures/` and, for field-and-bit runs, `cells.csv`. A row whose `status` isn't `ok` failed to run; `--retry-failed` runs it again, and `--redo KEY` re-runs a named condition (its new row counts). `kld_status: lost_output` means llama.cpp printed no result three times running (an output race in its logger, seen in the VirtualBox VM); the report leaves such rows out. Big scratch files (clean logits, scratch copies, logs) stay in `$CDOGSIM_HOME`.

**What `report` decides** (sim v1's definitions, unchanged): a flip is *catastrophic* if the KLD run failed (non-finite, crash, timeout, model not loading), mean KLD exceeds 1 nat, or the text is gibberish; *above the floor* if mean KLD exceeds 3x the null floor at its layer (from `noise_floor` and the run's own smallest flips); *quiet* if above the floor but not catastrophic. A condition with no flips must equal the clean reference exactly (|mean KLD| <= 1e-5).

## Long runs

EXP-1-sized runs take hours (P6 timings in [06-parity.md §2](../docs/merge/06-parity.md#2-what-ran)).

- **Time.** `cdogsim check`'s estimate is an upper bound only when the host is idle. On a busy host, P6 saw every call run 2.5× slower.
- **Watch progress from the host,** not over `vagrant ssh`. The run folder is in your checkout: `rows.csv` gains one line per finished condition, out of the lines in `plan.csv`.
- **Stopping is safe.** `Ctrl-C` finishes the conditions in progress and stops; a VM shutdown or a crash loses only those, and the next start rolls their flips back. Run the same command again and it resumes the same run folder. Add `--max-minutes M` to stop starting new conditions after M minutes.
- **On a Windows host with Hyper-V on** (WSL2, Docker Desktop), VirtualBox can freeze the whole VM under long loads. P6 saw it once in about 15 hours: no new rows, and `vagrant ssh` hangs. Power the VM off from the host (`VBoxManage controlvm cdog-standard poweroff`), run `vagrant up`, then run the same `cdogsim run` command again. Check on long runs, or script a watchdog that does this when `rows.csv` stops growing. Linux hosts and VirtualBox with Hyper-V off don't run VirtualBox in the mode that froze (not tested).
- **Failed rows.** `--retry-failed` re-runs every condition whose last row isn't `ok`; `--redo KEY` re-runs one named condition (its `sample_key`, repeatable). A new row is appended and counts; old rows stay. `kld_status: lost_output` means llama.cpp exited normally three times without printing its result (a race in its logger); `report` treats it as missing, never as harmless or catastrophic.
- **HellaSwag** needs about 3.2 GB of RAM per worker on the team model, so run HellaSwag panels with `--profile low` (1 worker) in the `standard` VM.
- **Commit before a long run.** `environment.json` records the git commit; on uncommitted code it says `+dirty`, and you can't tell later which code a row ran on.

## Config files

| file | what's in it |
|---|---|
| `configs/profiles/*.yaml` | machine sizes. `vm/Vagrantfile` reads `vm_cores` and `vm_ram_gb`; the runner reads `workers` and `threads` |
| `configs/backends.yaml` | the llama.cpp release and its sha256, the flags every tool gets, generation defaults |
| `configs/models.yaml` | every model: where to download it, sha256, size, whether the pinned llama.cpp can load it |
| `configs/datasets.yaml` | benchmark texts: a download URL or a committed file, sha256, licence |
| `prompts/*.yaml` | question banks for `prompt_bank`, each question with its check (`prompts/README.md`) |

**Add a model:** add an entry to `configs/models.yaml`, then run `cdogsim fetch <name>`.

**Where files go:** downloads live in `$CDOGSIM_HOME` (default `~/.cache/cdogsim`), never in the repo. `$CDOGSIM_PROFILE` is the default `--profile`; the VM sets it to the size it was built with.

## Tests

```bash
cd sim && pytest
```

The backend tests run the real `llama-server` and `llama-perplexity` on the smoke model, and are skipped where those aren't fetched (CI). After changing a parameter or its description, run `cdogsim docs`: a test fails while the reference below is out of date.

<!-- cdogsim docs: start (generated, do not edit) -->
## Parameter reference

Generated by `cdogsim docs` from the descriptions in the code.

### Simulation file (`simulations/*.yaml`)

| parameter | default | what it does |
|---|---|---|
| `description` | required | The question this simulation answers, in one sentence |
| `model` | required | A name from configs/models.yaml |
| `backend` | `llamacpp` | A name from configs/backends.yaml; other keys override that entry for this simulation |
| `method` | `flip_measure_restore` | The steps of one condition |
| `attack` | required | Which bits get flipped, and where |
| `measures` | required | What gets recorded: measure name -> its parameters, run in this order |
| `sweep` | see below | What varies between conditions |

`attack:` keys every attack has (the attack's own parameters are listed under its name below):

| parameter | default | what it does |
|---|---|---|
| `attack.type` | required | Which bits get flipped: random_bits, float_field or block_field |
| `attack.where` | `file` | file = flip a scratch copy on disk; live = flip the running process's RAM (P8a) |
| `attack.tensors` | none | Regex on tensor names: only matching tensors are attacked. Try it with `cdogsim tensors` |
| `attack.exercised_only` | `true` | Skip tensors that text measures never run (v.*, mtp.*), B4 |

`sweep:` What varies between conditions. `design: grid` (default): every combination of the listed value lists, `seeds` times; each other key is a parameter path such as `attack.num_flips`. `arms` runs named variants side by side, each with its own values. `design: sampled` (sim v1's balanced plan, B1): draw `k` flips per (field, bit) cell, dealing locations evenly.

| parameter | default | what it does |
|---|---|---|
| `sweep.design` | `grid` | grid = every combination; sampled = v1's balanced draw |
| `sweep.seed` | `0` | Base seed. A condition's draw depends only on it and the condition's key |
| `sweep.baseline_every` | `0` | Insert a clean-baseline condition after every N conditions (0 = never; grid `round` = after each seed's conditions), so host drift shows |
| `sweep.seeds` | `1` | grid: repeats of each combination, each with its own random draw |
| `sweep.arms` | none | grid: named variants run side by side, e.g. a random and a targeted attack. Each maps parameter paths to a value (fixed in that arm) or a list (swept in it); the other sweep keys apply to every arm |
| `sweep.cells` | none | sampled: the (field, bit) cells to vary |
| `sweep.strata` | `location` | sampled: deal over `location` buckets (v1), tensor `role`, or `layer` (one bucket per layer: L00, L01, ...) |
| `sweep.locations` | none | sampled: which location buckets to use (default: all seen buckets) |
| `sweep.deal` | `balanced` | sampled: balanced = locations round-robin per cell; full = every cell x location |
| `sweep.k` | `30` | sampled: draws per cell |
| `sweep.controls` | none | sampled: control cells in a bucket whose flips should do nothing |

### Config files (`configs/`)

**`profiles/<name>.yaml`**

| parameter | default | what it does |
|---|---|---|
| `vm_cores` | required | CPU cores the VM gets (vm/Vagrantfile) |
| `vm_ram_gb` | required | RAM the VM gets, in GB (vm/Vagrantfile) |
| `workers` | required | Conditions run in parallel, each on its own scratch copy of the model |
| `threads` | required | llama.cpp threads per worker |
| `smoke_only` | `false` | Runs on this profile are labelled smoke-only |

**`backends.yaml`, entry `llamacpp`**

| parameter | default | what it does |
|---|---|---|
| `release` | required | llama.cpp release tag; the prebuilt Linux x64 archive of this release is used |
| `sha256` | required | sha256 of that archive |
| `flags` | required | Flags passed to every llama.cpp tool. Keep `-lm none` and `--no-repack` (03 §2.2) |
| `temperature` | `0.0` | Sampling temperature for generation |
| `seed` | `42` | Sampling seed for generation |
| `n_predict` | `220` | Tokens generated per answer |
| `thinking` | `false` | Let thinking models think before answering (off = `llama-server --reasoning off`) |
| `ctx` | `2048` | llama-server context size in tokens: the prompt plus the answer must fit |
| `timeout_s` | `300` | Seconds before a llama.cpp call counts as hung (a result, not an error) |
| `threads` | none | Threads per llama.cpp call; none = the profile's. Sweep it only to test thread invariance: the clean reference always uses the profile's |

**`models.yaml`, one entry per model**

| parameter | default | what it does |
|---|---|---|
| `source` | required | Where `cdogsim fetch` downloads it from |
| `sha256` | required | sha256 of the GGUF file; the model's identity |
| `size` | required | File size in bytes |
| `loads` | `true` | The pinned llama.cpp can load it. If false, only `cdogsim tensors` works on it |
| `notes` | `` | What the model is for |

**model `source:` from Hugging Face**

| parameter | default | what it does |
|---|---|---|
| `hf` | required | Hugging Face repo, e.g. Qwen/Qwen2.5-1.5B-Instruct-GGUF |
| `file` | required | File name in that repo |
| `revision` | required | Commit hash of the repo (not a branch name) |

**model `source:` by URL**

| parameter | default | what it does |
|---|---|---|
| `url` | required | Direct download URL, e.g. an Ollama-registry blob by digest |

**`datasets.yaml`, one entry per dataset**

| parameter | default | what it does |
|---|---|---|
| `url` | none | Download URL (`cdogsim fetch <name>`) |
| `path` | none | Committed file, relative to sim/ |
| `sha256` | required | sha256 of the file |
| `licence` | required | Licence and credit |
| `derive` | none | How a committed file was made from a downloaded one |
| `notes` | `` | What it is used for |

### Building blocks

**attack**: `block_field`, `float_field`, `random_bits`

`block_field`: One field+bit inside a Q4_K or Q8_0 block.

| parameter | default | what it does |
|---|---|---|
| `field` | `d` | Q4_K: d, dmin, scales, mins, quants · Q8_0: d, quants |
| `bit` | none | Bit within the field (grid mode needs it; sampled sets it) |
| `qtype` | none | Q4_K or Q8_0; inferred when only one fits the field |
| `num_flips` | `1` | Blocks to flip in grid mode (ignored when a sampled draw sets `tensor`) |
| `tensor` | none | Set by the sampler: the exact tensor to flip |
| `block` | none | Set by the sampler: the block index in that tensor |
| `j` | none | Set by the sampler: sub-block 0..7 (scales/mins) |
| `qs_byte` | none | Set by the sampler: quant index in the block (quants) |
| `qs_hi` | none | Set by the sampler: nibble 0/1 (Q4_K quants) |

`float_field`: Sign / exponent / mantissa bit flips in the F32 and F16 tensors of the selection.

| parameter | default | what it does |
|---|---|---|
| `field` | `exponent` | sign, exponent or mantissa |
| `num_flips` | `1` | How many distinct bits to flip |

`random_bits`: Raw bit flips anywhere in the selected tensors, spread by tensor size.

| parameter | default | what it does |
|---|---|---|
| `num_flips` | `1` | How many distinct bits to flip (usually swept, e.g. [8, 64, 512]). 0 = none: a clean condition, e.g. for determinism checks |

**where**: `file`

`file`: A scratch copy of the GGUF, flipped in place and restored, with a crash-safe undo journal.

No parameters.

**measure**: `fluency`, `hellaswag`, `kld`, `perf`, `perplexity`, `prompt_bank`, `weight_delta`

`fluency`: Greedy text from a fixed prompt, scored with sim v1's gibberish heuristic against the clean model's text.

| parameter | default | what it does |
|---|---|---|
| `prompt` | `Question: Why is the sky blue?\nAnswer:` | The prompt to continue (sim v1's) |
| `max_tokens` | `48` | Tokens generated (sim v1: 48) |
| `chat` | `false` | false = continue the prompt as plain text, as sim v1 did; true = ask it as a question through the chat template |
| `only_if_kld_above` | none | Run only when `kld` found mean KLD above this (sim v1: 0.02) or a non-finite result. Needs `kld` listed first |
| `audit_every` | `0` | With only_if_kld_above: still run for 1 in N of the conditions below it (sim v1: 6), picked from the sample key |

`hellaswag`: Accuracy on the first N HellaSwag tasks.

| parameter | default | what it does |
|---|---|---|
| `tasks` | `100` | Tasks scored (sim v1: 100) |
| `timeout_s` | `1800` | Seconds before one run counts as `timeout` (replaces the backend's timeout_s, which is sized for one short text) |

`kld`: KL divergence of the next-token distribution against the clean model, on a fixed text.

| parameter | default | what it does |
|---|---|---|
| `text` | `wikitext_512` | Dataset name in configs/datasets.yaml |
| `ctx` | `512` | Context length in tokens (sim v1: 512) |
| `chunks` | `1` | Chunks of `ctx` tokens to score (sim v1: 1, so the first 512 tokens) |

`perf`: Generation speed, load time, and the server's CPU and memory while it answers a fixed prompt.

| parameter | default | what it does |
|---|---|---|
| `prompt` | `Write a short paragraph about the history of computers.` | The timed prompt |
| `max_tokens` | `128` | Tokens generated at most |
| `sample_s` | `0.2` | Seconds between psutil samples |

`perplexity`: Perplexity on a fixed text (llama-perplexity).

| parameter | default | what it does |
|---|---|---|
| `text` | `wikitext_512` | Dataset name in configs/datasets.yaml |
| `ctx` | `512` | Context length in tokens (sim v1: 512) |
| `chunks` | `1` | Chunks of `ctx` tokens to score (sim v1: 1, so the first 512 tokens) |

`prompt_bank`: Ask fixed questions; an answer is correct if it matches the question's check.

| parameter | default | what it does |
|---|---|---|
| `bank` | `short` | Question bank: sim/prompts/<bank>.yaml (short = CDog's 5, long = 27) |
| `max_tokens` | `220` | Tokens generated per answer at most (CDog: 220) |

`weight_delta`: Size of the weight change the flips caused, computed from the file without running the model.

No parameters.

**method**: `flip_measure_restore`

`flip_measure_restore`: Measure the clean model once per run; then per condition: flip, run every measure in order, restore.

No parameters.

**backend**: `llamacpp`

`llamacpp`: llama.cpp's prebuilt `llama-server` (generation) and `llama-perplexity` (scoring).
<!-- cdogsim docs: end -->
