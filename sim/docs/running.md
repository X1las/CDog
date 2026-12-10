# Running simulations

How to check, run, resume and supervise a simulation, and on which machine size.

## Commands

`SIM` is a file, or the name of one in `simulations/`.

| command | does |
|---|---|
| `cdogsim doctor [--profile P] [--model M]` | checks the machine (Linux, AVX2, RAM for the profile, work folder on a local disk), the pinned downloads, and the model: a short answer asked twice, and two clean runs that must give identical logits |
| `cdogsim fetch NAME...` | downloads a model, a dataset, or `llamacpp` by its name in `configs/`, verifies its sha256, and prints a model's quantization mix |
| `cdogsim check SIM [--profile P] [--set ...]` | validates every name and parameter, lists the conditions, estimates the time, and refuses what can't work: a model that doesn't fit the profile's RAM or disk, a measure the backend can't serve. Runs nothing |
| `cdogsim plan SIM [--set ...] [--out F]` | prints every condition in run order |
| `cdogsim run SIM [--profile P] [--set ...] [--limit N] [--retry-failed] [--redo KEY] [--max-minutes M] [--new]` | runs the simulation; running it again resumes the same run folder |
| `cdogsim report RUN` | writes `summary.md` and `figures/`; `RUN` is a run folder, `results/<sim>/latest`, or a simulation name |
| `cdogsim export RUN [--condition KEY] [--out F] [--force]` | writes a run's flipped model to a GGUF file (the clean model with the run's manifest applied to a copy), to serve and chat with; a run itself always restores the model. `--condition` is needed when the run has several manifests |
| `cdogsim tensors MODEL [-p REGEX] [--exercised-only]` | lists a model's tensors, to try an `attack.tensors` filter |
| `cdogsim docs` | regenerates the reference sections of the READMEs and `configs/simulation.schema.json` |

**`--set path=value`** changes one parameter for one run, e.g. `--set attack.num_flips=64`. A swept parameter is narrowed to that value; `--set arm=NAME` runs one arm of a sweep with `arms`.

## Machine profiles

`--profile` selects a machine size from `configs/profiles/`. The default is `$CDOGSIM_PROFILE`, which the VM sets to the size it was built with.

| profile | VM cores / RAM | workers × threads | use |
|---|---|---|---|
| `standard` | 4 / 6 GB | 2 × 2 | everything |
| `low` | 2 / 3 GB | 1 × 2 | models up to ~1.1 GB; HellaSwag panels |
| `tiny` | 1 / 1 GB | 1 × 1 | models up to ~0.5 GB; smoke runs only |

Each worker runs one condition at a time on its own scratch copy of the model. `cdogsim check` reports up front when a model doesn't fit the profile.

HellaSwag needs about 3.2 GB of RAM per worker on `qwen3.5-0.8b`, so HellaSwag panels run with `--profile low` (one worker), also inside the `standard` VM.

## Resuming and stopping

- `run` resumes the newest run folder whose resolved configuration matches, and skips the conditions already in its `rows.csv`. `--new` starts a fresh folder instead.
- Raising `sweep.k` or `sweep.seeds` resumes the same folder and runs only the new conditions. A resume whose plan would change a condition already planned (the code, the model or the location buckets changed) is refused: start it with `--new`.
- `Ctrl-C` finishes the conditions in progress, then stops. A VM shutdown or a crash loses only the conditions in progress; the next start rolls their flips back.
- `--max-minutes M` stops starting new conditions after M minutes.
- Every start adds a session record to the run's `environment.json`, including starts that run nothing.

## Long runs

Runs of the size of `q4k_field_sensitivity` take hours.

- **Time.** `cdogsim check`'s estimate holds only on an idle host. On a busy host, every call ran about 2.5× slower.
- **Progress.** The run folder is in the repository checkout, which the VM shares with the host. `rows.csv` gains one line per finished condition, out of the lines in `plan.csv`. Watch it from the host rather than over `vagrant ssh`.
- **VM freezes on Windows hosts with Hyper-V on** (WSL2, Docker Desktop). VirtualBox can freeze the whole VM under long loads; this happened once in about 15 hours of runs. Symptoms: `rows.csv` stops growing and `vagrant ssh` hangs. Power the VM off from the host (`VBoxManage controlvm cdog-standard poweroff`), run `vagrant up`, then repeat the same `cdogsim run` command. Linux hosts, and VirtualBox with Hyper-V off, don't use the mode that froze (not tested).
- **Commit before a long run.** `environment.json` records the git commit, marked `+dirty` on uncommitted code; rows from uncommitted code can't be traced to the code that produced them.

## Failed conditions

A row whose `status` isn't `ok` failed to run. A model that crashes, hangs or produces gibberish is a result, not a failure: its row is `ok` and the measures' own columns record what happened.

- `--retry-failed` re-runs every condition whose last row isn't `ok`.
- `--redo KEY` re-runs one named condition, by its `sample_key`; repeat the flag for several.

Both append a new row, which counts; the old rows stay.

`kld_status: lost_output` means llama.cpp exited normally three times in a row without printing its result, a race in its logger seen in the VirtualBox VM (about 2 % of runs). The report leaves such rows out; it never treats them as harmless or as catastrophic.
