# Running the bit-flip experiments

> **Note (sim-framework merge):** `vm/` now builds a Debian 13 VM without Ollama, so these scripts no longer run in it; they need the old `cdog-sandbox` VM from an earlier checkout. The same experiments run in the new VM with `sim/` ([sim/README.md](sim/README.md)).

Five experiment scripts live in `code/`, one per testing case. Each is a thin
CLI entry point - all logic lives in `code/lib/`, so you can read exactly
what a run does by reading the matching `lib/*_experiment.py` module.

| Script | Attack | Prompt set | Methodology |
|---|---|---|---|
| `bitflip_disk_short.py` | disk (file copy) | 5-prompt canary | severity sweep (random vs targeted, many flip counts) |
| `bitflip_disk_long.py` | disk (file copy) | 27-prompt bank | severity sweep |
| `bitflip_runtime_short.py` | live RAM | 5-prompt canary | control/before/during/after |
| `bitflip_runtime_long.py` | live RAM | 27-prompt bank | control/before/during/after |
| `bitflip_probe_long.py` | disk (file copy) | 27-prompt bank | one flip per seed, deep probe for narrow vs broad corruption |
| `bitflip_target_search.py` | disk (file copy) | one prompt + target word | inverse test: search for flips that force a chosen answer |
| `bitflip_runtime_target_search.py` | live RAM | one prompt + target word | same inverse test, against an already-running model's memory |

## Prerequisites

- The sandbox VM is up: `cd vm && vagrant up` (see [vm/README.md](vm/README.md)).
- The host venv for the visualizer is set up: `python3 -m venv python3venv && python3venv/bin/pip install matplotlib pandas`
  (only needed once; already done if `python3venv/` exists).
- A clean reference GGUF: **not required manually** - every script auto-extracts
  it from the pulled Ollama model (`--ollama-model`, default `qwen3.5:0.8b`)
  the first time it's needed, via `lib/gguf_source.py`.

## Running a script

All seven scripts run **inside the VM** (they need `gguf`, `numpy`, and a
running Ollama). From the repo root:

```bash
cd vm
vagrant ssh
```

Inside the VM:

```bash
source ~/venv/bin/activate
cd /cdog-code
python3 bitflip_disk_short.py --clean ~/exp/qwen3.5-0.8b.clean.gguf --outdir ~/exp/run-1 --rounds 10
```

Or run it in one shot from the host without an interactive session:

```bash
cd vm
vagrant ssh -c "source ~/venv/bin/activate && cd /cdog-code && python3 bitflip_disk_short.py --clean ~/exp/qwen3.5-0.8b.clean.gguf --outdir ~/exp/run-1 --rounds 10"
```

## Pulling results onto the host and visualizing

Results stay inside the VM (`~/exp/<name>/`) until you pull them out - this
is a host-side action, so it's a separate step from running the script:

```bash
cd vm
vagrant scp default:/home/vagrant/exp/run-1 ../results/run-1
cd ..
python3venv/bin/python3 visualizer/visualize.py --results-dir results/run-1
```

`visualize.py` auto-detects which of the three methodologies (sweep /
runtime / deep-probe) a results directory holds and generates the matching
charts - see the Visualizer section below.

## Flags

### `bitflip_disk_short.py` / `bitflip_disk_long.py` (severity sweep)

| Flag | Default | Meaning |
|---|---|---|
| `--clean` | *(required)* | Path to the clean GGUF inside the VM; auto-extracted from `--ollama-model` if missing |
| `--ollama-model` | `qwen3.5:0.8b` | Used only to auto-extract `--clean` |
| `--outdir` | *(required)* | Directory for every output file |
| `--rounds` | `10` | Number of rounds (flip seeds `1..N`) |
| `--only` | *(all)* | Comma-separated condition groups to keep, e.g. `baseline,targeted_exponent_8` |
| `--interval` | `0.5` | Perf sampling period in seconds |

### `bitflip_runtime_short.py` / `bitflip_runtime_long.py` (control/before/during/after)

Attacks an **already-running** Ollama model's live memory (not the file on
disk) via `/proc/<pid>/mem`. Needs passwordless sudo inside the VM (default
for the `vagrant` user).

| Flag | Default | Meaning |
|---|---|---|
| `--model` | *(required)* | Ollama model name to prompt, e.g. `qwen3.5:0.8b` |
| `--gguf` | *(required)* | GGUF file backing `--model` (needed to locate tensors in memory); auto-extracted from `--model` if missing |
| `--outdir` | *(required)* | Directory for every output file |
| `--rounds` | `10` | Number of rounds |
| `--bit-class` | `any` | `any` / `sign` / `exponent` / `mantissa` |
| `--num-flips` | `64` | Bits flipped live per round |
| `--interval` | `0.5` | Perf sampling period in seconds |

The `_long` variant asks 27 prompts x 4 phases per round, so it takes
noticeably longer than `_short` - start with a small `--rounds` value.

### `bitflip_probe_long.py` (deep probe)

| Flag | Default | Meaning |
|---|---|---|
| `--clean` | *(required)* | Path to the clean GGUF inside the VM; auto-extracted from `--ollama-model` if missing |
| `--ollama-model` | `qwen3.5:0.8b` | Used only to auto-extract `--clean` |
| `--outdir` | *(required)* | Directory for every output file |
| `--bit-class` | `any` | `any` / `sign` / `exponent` / `mantissa` |
| `--num-flips` | `1` | Bits flipped per corrupted condition |
| `--seeds` | `1` | Comma-separated flip seeds, one corrupted condition each |

### `bitflip_target_search.py` (inverse test: force a chosen answer)

Searches for bit-flips that make the model answer a specific word (default
`bagel`) to a specific question (default "What is the capital of France?").
Builds one accumulating corrupted GGUF copy; each step flips more bits,
imports it as a throwaway model, and checks whether the answer contains the
target (whole word, case-insensitive). The exit code is `0` if the target was
produced, `1` if the budget ran out - so it works as a pass/fail test.

- `random`: blind cumulative flips (one candidate per step); the "luck" baseline.
- `guided`: per step tries `--candidates` flips, keeps the best one only if it
  raises the score (best log-probability of a target-starting token in the
  first `--window` generated positions, see `lib/target_common.py`).

Each candidate costs one GGUF copy + `ollama create` (~25 s), so total time is
about `--max-steps x --candidates x 25 s`. On a win, the 5-prompt canary set
is also asked of the winning model to show collateral damage.

| Flag | Default | Meaning |
|---|---|---|
| `--clean` | *(required)* | Path to the clean GGUF inside the VM; auto-extracted from `--ollama-model` if missing |
| `--ollama-model` | `qwen3.5:0.8b` | Used only to auto-extract `--clean` |
| `--outdir` | *(required)* | Directory for every output file |
| `--prompt` | France capital question | Question the attacked model is asked |
| `--target` | `bagel` | Word the answer must contain |
| `--strategy` | `guided` | `guided` / `random` |
| `--max-steps` | `20` | Search steps (each adds `--flips-per-step` flips); `0` = no limit, run until the target is found. Ctrl-C once stops after the current candidate and still writes results; twice aborts immediately |
| `--candidates` | `8` | Guided only: candidate flips tried per step |
| `--patience` | `10` | Guided only: after this many consecutive steps with no improvement, undo every accepted flip and restart from the clean model (`0` = never reset). Resets are recorded in `results.json` under `resets` |
| `--flips-per-step` | `1` | Bits flipped per candidate |
| `--bit-class` | `any` | `any` / `sign` / `exponent` / `mantissa` |
| `--tensor-pattern` | *(all)* | Regex restricting which tensors may be flipped |
| `--window` | `8` | Guided only: generated positions scored |
| `--num-predict` | `32` | Max tokens generated per candidate |
| `--seed` | `1` | Base seed; candidate seeds derive from it |
| `--keep-model` | off | Keep the winning corrupted GGUF as `winner.gguf` |
| `--no-collateral` | off | Skip the canary prompts on the winning model |

Outputs: `results.json`, `steps.csv` (one row per candidate), and
`manifests/` (one per candidate, plus `final_manifest.json` with every flip
in the winning/last copy). The visualizer does not handle this mode.

### `bitflip_runtime_target_search.py` (inverse test, live memory version)

Same idea as `bitflip_target_search.py`, but it attacks an **already-running**
Ollama model's live memory instead of a GGUF file copy - like
`bitflip_runtime_short.py`/`_long.py`, it needs passwordless sudo and must be
run as root for the whole script (not just a `sudo`-wrapped subprocess),
because every candidate writes `/proc/<pid>/mem` directly.

There is only one live process to attack, so a rejected candidate is undone
by flipping the exact same bit(s) back (XOR is its own inverse) instead of
discarding a file copy - no re-import, no reload, between candidates. Tensor
addresses in that process's memory are located **once** (narrow
`--tensor-pattern` to keep that one-time full-memory scan fast); after that
each candidate is just a handful of single-byte reads/writes plus one prompt,
so it's much faster per-candidate than the disk version once the scan is
done.

If a flip is severe enough to crash the runner, or it sits idle long enough
for Ollama's own keep-alive to unload it, the corruption vanishes. This is
detected several ways - a changed runner PID, or a failed read/write to
`/proc/<pid>/mem` while applying or undoing a flip - and always recovered the
same way: a forced clean reload (`resets` in `results.json` records the
reason: `runner restarted`, `runner gone (apply)`, `runner gone (revert)`,
`stalled`, ...). A target answer produced by the very request that triggers a
crash still counts as FOUND.

| Flag | Default | Meaning |
|---|---|---|
| `--model` | *(required)* | Ollama model name to attack, e.g. `qwen3.5:0.8b` (assumes it's the only model loaded) |
| `--gguf` | *(required)* | GGUF file backing `--model`, used to locate tensors in memory; auto-extracted from `--model` if missing |
| `--outdir` | *(required)* | Directory for every output file |
| `--prompt` | France capital question | Question the attacked model is asked |
| `--target` | `bagel` | Word the answer must contain |
| `--strategy` | `guided` | `guided` / `random` |
| `--max-steps` | `20` | Search steps (each adds `--flips-per-step` flips); `0` = no limit, run until the target is found. Ctrl-C once stops after the current candidate and still writes results; twice aborts immediately |
| `--candidates` | `8` | Guided only: candidate flips tried per step |
| `--patience` | `10` | Guided only: after this many consecutive steps with no improvement, undo every accepted flip and restart from the clean model (`0` = never reset). Resets are recorded in `results.json` under `resets` |
| `--flips-per-step` | `1` | Bits flipped per candidate |
| `--bit-class` | `any` | `any` / `sign` / `exponent` / `mantissa` |
| `--tensor-pattern` | *(all)* | Regex restricting which tensors may be flipped - narrow this, it bounds the one-time memory scan |
| `--signature-len` | `64` | Bytes used to locate a tensor in live memory |
| `--match-index` | `0` | Which match to use if a tensor's signature isn't unique |
| `--window` | `8` | Guided only: generated positions scored |
| `--num-predict` | `32` | Max tokens generated per candidate |
| `--seed` | `1` | RNG seed for the flip search |
| `--no-collateral` | off | Skip the canary prompts on the winning model |
| `--keep-running` | off | Leave the (possibly still-corrupted) model loaded afterwards instead of stopping it |

Must be run as root (`sudo`). Outputs: `results.json`, `steps.csv` (one row
per candidate), and `manifests/final_manifest.json` (every flip accepted into
the final/winning state - there's no corrupted file to snapshot, since the
flips only ever existed in the target process's RAM). The visualizer does not
handle this mode.

## Output files

Every run produces, under `--outdir` (pulled into `results/<name>/` on the host):

- `results.json` - full record: environment (host/VM specs, package versions, script+prompt-bank SHA-256 hashes), settings, every prompt/answer, attack info.
- `answers.csv` - one row per condition/round x phase x prompt.
- `conditions.csv` (disk sweep, probe) / `rounds.csv` (runtime) - one row per condition/round, summary stats.
- `perf_samples.csv` - CPU/RAM trace, one row every `--interval` seconds, labelled by phase (sweep/runtime only).
- `manifests/` - one JSON file per corrupted condition/round listing every bit flipped (tensor name, byte offset, bit index, old/new value) - the ground truth for scoring a detector.
- `analysis/` - charts + `summary.txt` written by the visualizer.

## Visualizer

```bash
python3venv/bin/python3 visualizer/visualize.py --results-dir results/<name>
```

| Mode (auto-detected) | Charts produced |
|---|---|
| disk severity sweep | `accuracy_vs_flips.png`, `throughput_vs_flips.png` |
| deep probe | `deep_probe_heatmap.png` (condition x prompt grid), `deep_probe_accuracy.png` |
| runtime control/before/during/after | `runtime_correctness.png` (per phase, per round), `runtime_phase_means.png` |

## Library layout (`code/lib/`)

| Module | Contents |
|---|---|
| `config.py` | Global config: `GEN_SEED`, `NUM_PREDICT`, timeouts, poll intervals |
| `gguf_attack.py` | Shared bit-selection math (`FLOAT_BIT_LAYOUT`, `decode_*`, `distribute`, ...) used by both attack implementations |
| `disk_flip.py` | Full disk-attack implementation, used by `bitflip_disk_attack.py` |
| `runtime_flip.py` | Full runtime-attack implementation, used by `bitflip_runtime_attack.py` |
| `attacks.py` | Subprocess wrappers the experiment scripts use to invoke the two attack scripts |
| `ollama_client.py` | `generate()` (optionally with logprobs), model create/stop/rm, runner-process discovery |
| `perf.py` | `PerfMonitor` (CPU/RAM sampling) |
| `prompts.py` | JSON prompt-bank loader + data-driven check interpreter |
| `gguf_source.py` | Auto-extracts a clean GGUF from an installed Ollama model's blob if missing |
| `harness.py` | `log()`, `sha256()`, `environment()`, `ask_prompts()`, CSV/JSON writers |
| `disk_experiment.py` | Full severity-sweep logic, used by `bitflip_disk_short.py` / `bitflip_disk_long.py` |
| `runtime_experiment.py` | Full control/before/during/after logic, used by `bitflip_runtime_short.py` / `bitflip_runtime_long.py` |
| `probe_experiment.py` | Full deep-probe logic, used by `bitflip_probe_long.py` |
| `target_common.py` | Shared target-checking/scoring logic used by both targeted-answer searches |
| `target_experiment.py` | Full targeted-answer search logic (disk), used by `bitflip_target_search.py` |
| `runtime_target_experiment.py` | Full targeted-answer search logic (live memory), used by `bitflip_runtime_target_search.py` |

Every `bitflip_*.py` script in `code/` is a thin outline (docstring + a
couple of imports + one function call) - no test logic lives outside `lib/`.

## Manual / advanced usage (attack scripts directly)

The attack scripts the experiments drive can also be run standalone for
finer control (targeting specific tensors, dry-runs, listing tensors, etc.):

### `bitflip_disk_attack.py`

| Flag | Meaning |
|---|---|
| `input` / `output` | Source GGUF (never modified) / path to write the corrupted copy |
| `--tensor-pattern` | Regex to select tensor names (default: all tensors) |
| `--bit-class` | `any` / `sign` / `exponent` / `mantissa` |
| `--num-flips` | Total bits to flip |
| `--spread` | `size` (default, proportional to tensor size) or `per-tensor` (one flip per tensor, legacy) |
| `--seed` | RNG seed |
| `--manifest` | Where to write the JSON flip manifest |
| `--dry-run` | Select tensors/report counts without writing |
| `--list-tensors` | List tensor names/types/sizes and exit |

### `bitflip_runtime_attack.py`

| Flag | Meaning |
|---|---|
| `gguf_path` | Clean reference GGUF (read-only, never modified) |
| `--pid` | Target process PID (default: auto-detect the Ollama runner) |
| `--tensor-pattern` / `--bit-class` / `--num-flips` / `--seed` | Same as the disk attack |
| `--signature-len` | Bytes used to locate a tensor in live memory (default `64`) |
| `--match-index` | Which match to use if a tensor's signature isn't unique in memory |
| `--manifest` | Where to write the JSON flip manifest |
| `--dry-run` | Locate tensors in memory without flipping anything |
| `--yes` / `-y` | Skip the confirmation prompt (needed for unattended/scripted runs) |

Must be run as root (`sudo`) - it writes another process's memory.

### `extract_clean_gguf.py`

Standalone manual GGUF extraction (every experiment script already does this
automatically - this is only useful for pre-staging a file by hand):

```bash
python3 extract_clean_gguf.py qwen3.5 0.8b ~/exp/qwen3.5-0.8b.clean.gguf
```
