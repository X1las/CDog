# Results

What a run folder holds, and how `cdogsim report` turns its rows into verdicts.

## Run folder

A run folder is `results/<simulation>/<YYYY-MM-DD_HHMM>/`. Start with `summary.md`; the raw data is in `rows.csv`.

| file | content |
|---|---|
| `config.yaml` | the simulation with every default filled in; a run resumes only into a folder with the same one, apart from a raised `sweep.k` or `sweep.seeds`, which it then records |
| `environment.json` | one record per session: machine, profile, package and llama.cpp versions, model hash and quantization mix, git commit |
| `plan.csv` | every condition, in run order; a sampled plan also gives each flip's location, offset and block type (`qtype`) |
| `reference.json` | the clean model's measures, taken once per run |
| `rows.csv` | one row per finished condition, append-only; when a condition has several rows, the last one counts |
| `answers.csv.gz` | one row per condition and question, when `prompt_bank` runs |
| `manifests/` | each condition's complete flip list, with the bytes before and after (gzipped JSON lines) |
| `summary.md`, `figures/` | written by `cdogsim report` |
| `cells.csv` | written by `cdogsim report` for field-and-bit runs: one row per (field, bit) cell |

Large working files (downloads, clean logits, scratch copies of the model, llama.cpp logs) stay in `$CDOGSIM_HOME` (default `~/.cache/cdogsim`), outside the repository.

## Conditions and rows

A **condition** is one point of the sweep with one seed: a set of parameters and a random draw. Its `sample_key` names it, and its draw depends only on `sweep.seed` and that key, so a re-run flips the same bits.

A **baseline** condition flips nothing. With `sweep.baseline_every`, baselines are interleaved with the other conditions, so drift in the host shows.

A row's `status` is `ok` when the condition was measured. A model that crashes, hangs or produces gibberish is still `ok`: the measures' own columns record what happened (`kld_status`, `gibberish`, ...).

## The report

`cdogsim report` never edits `rows.csv`. Each section of `summary.md` appears when the run has the columns it needs:

| section | needs | shows |
|---|---|---|
| sessions, progress, by condition | every run | means over seeds, one line per condition |
| verdicts | `kld` | each condition classified, as below |
| field and bit | `kld`, and flips with a known field and layer (`design: sampled`) | rates per (field, bit) cell with confidence intervals; by location, tensor role and byte of the block; heatmap and floor figures |
| questions | `prompt_bank` | accuracy and tokens/s against the number of flips, one line per arm; a condition × question heatmap |
| HellaSwag | `hellaswag` | accuracy per condition against the clean model |
| conditions with no flips | baselines, `num_flips: 0` | each compared with the clean reference |

## Verdicts

These definitions are the same as in the earlier harness (`archive/sim-v1/`), so its results stay comparable.

| verdict | a flip is it when |
|---|---|
| **catastrophic** | the KLD run failed (non-finite result, crash, timeout, model not loading), or mean KLD > 1 nat, or the generated text is gibberish |
| **above the floor** | mean KLD > max(3 × floor(layer), 10⁻⁴) |
| **quiet** | above the floor and not catastrophic: a change that a behavioural check would likely miss |

`catastrophic` is given for every run with `kld`. The floor verdicts need the layer of each flip, which plans with `design: sampled` record. `lost_output` rows count as missing and are not judged.

**The null floor.** Even a minimal weight change shifts the output distribution slightly, because it changes how later activations are rounded. Mean KLD therefore has a floor above zero, which shrinks with depth. `floor(layer)` is the median mean KLD of the minimal flips (bits 0–3 of `d` and `dmin`) within two layers, from at least three samples, interpolated across gaps. The samples come from the run itself and from the newest `noise_floor` run on the same model.

**Conditions with no flips** must equal the clean reference exactly: |mean KLD| ≤ 10⁻⁵, the same top-1 tokens, and the same text and answers. Anything else points to non-determinism in the host or the build.
