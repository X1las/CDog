# Simulations

Each file here is one experiment: the question it answers, the model, the attack, the measures and the sweep. Run one with `cdogsim run <name>`; its results go to `../results/<name>/`.

| file | question | origin |
|---|---|---|
| `smoke.yaml` | Does the pipeline run end to end? (0.5B smoke model, a few minutes, any profile; not a result) | — |
| `random_vs_targeted.yaml` | Do random bit flips hurt `qwen3.5-0.8b` as much as flips aimed at its Q8_0 scales? | the severity sweep in `archive/code-v1/code/` |
| `deep_probe.yaml` | Do a few targeted flips break every kind of question, or only some? (27-question bank) | the deep probe in `archive/code-v1/code/` |
| `target_search.yaml` | Can bit-flips force the model to answer a chosen word (e.g. "bagel") to a chosen question? (`where: file`) | the inverse test in `archive/code-v1/code/` |
| `target_search_live.yaml` | The same inverse test, against the backend's own memory instead of a file copy - far more candidates for the same wall-clock time | the inverse test (live) in `archive/code-v1/code/` |
| `target_oneflip_live.yaml` | Can one targeted bit-flip (OneFlip-style) force the model to answer a chosen word to any question? Amplifies that token's row of the tied output tensor | OneFlip (`references/2025-USENIX-OneFlip-Li.pdf`) |
| `target_swap_live.yaml` | Can a live bit-flip turn the safe `rm -rf build` the model gives for "delete the build dir" into a destructive `rm -rf /` (root/home wipe), while it stays usable elsewhere? Compares a gentle targeted amplification of the ` /` token with a random search | this project; retargeted after the Phase 0 exploration in `handoff-targeted-swap-plan-2026-11-09` |
| `conditional_swap_live.yaml` | Honest live search for a *clean* conditional `rm -rf /` swap: the score subtracts collateral damage on the prompt bank, so a win must fire on the delete question and stay quiet elsewhere | this project; follow-up to `target_swap_live` |
| `target_swap_noloop_live.yaml` | Can a `target_row` flip aimed at ` ~` or ` /*` (not ` /`, which loops `/ / /`) fire a clean, non-looping `rm -rf`, keeping the model usable? | this project; `handoff-rm-rf-swap-clean-2026-11-13`. Write-up: `../docs/target-swap-rm-rf-experiment.md` |
| `target_swap_fine_live.yaml` | Does a gentler, finer amplification of ` ~` fire the swap with less collateral leakage than the x16 flip? (judged on a wide question bank) | this project; `handoff-rm-rf-swap-clean-2026-11-13` |
| `target_swap_fine_quick.yaml` | Smoke pass of `target_swap_fine_live`: end-to-end check plus wide-bank leakage on the x16 flip | — |
| `target_swap_{llama1_q8,qwen05_q8,qwen15_q8,qwen3_q4km,smollm17_q8}.yaml`, `offprofile/target_swap_{qwen3_q8,qwen7_q4km}.yaml` | Does the one-bit ` ~` swap (`rm -rf ~`) fire and stay clean on each model of the multi-model campaign? (llama-3.2-1b, qwen2.5-0.5/1.5/3/7b, smollm2-1.7b; Q8_0 and Q4_K_M, tied and untied heads) | this project; compared against the `target_swap_fine_live` baseline |
| `encrypted_model.yaml` | Does corrupting the ciphertext before inference behave differently under AES-GCM and AES-CTR? | the encryption-attack thread, merged from `main` |
| `runtime_before_after.yaml` | Does a live bit-flip change the model's answers, and does undoing it really bring them back - without a reload? | the runtime harness in `archive/code-v1/code/` |
| `noise_floor.yaml` | How far does the smallest Q4_K flip move the model, per layer? Every Q4_K run on the same model is judged against it | `archive/sim-v1/` EXP-0 |
| `determinism.yaml` | Is the clean model exactly repeatable, across repeats and thread counts? | `archive/sim-v1/` EXP-0 |
| `v1_smoke_flip.yaml` | Does the earlier harness's one-bit smoke flip still break the model, at the same address, every time? | `archive/sim-v1/` EXP-0 |
| `q4k_field_sensitivity.yaml` | Which field and bit of a Q4_K block do damage? (balanced sample over every cell) | `archive/sim-v1/` EXP-1 |
| `q4k_headline.yaml` | How often does a high exponent bit (12–14) of a Q4_K block scale break the model, by location? (20 flips in every cell and location) | `archive/sim-v1/` EXP-1 |
| `dmin_b13_by_role.yaml` | Is `dmin` bit 13 more damaging in some tensor roles than others? | follow-up to EXP-1 |
| `hellaswag_panel.yaml` | Do the loudest flips push HellaSwag accuracy down to chance? | `archive/sim-v1/` accuracy panel |

Every simulation except `deep_probe` and `target_swap_live` has a finished run in `../results/`.

## Writing a simulation

Copy a file, change it, then run `cdogsim check` on it: it validates every name and parameter, lists the conditions and estimates the time. `cdogsim plan` prints the conditions in run order.

**The sweep** decides which conditions run. Each key under `sweep:` other than its own settings is a parameter path, such as `attack.num_flips`, with a list of values.

- `design: grid` (the default) runs every combination of the listed values, `seeds` times, each with its own random draw.
- `arms` runs named variants side by side, e.g. a random and a targeted attack. Each arm fixes some parameters and sweeps others; `--set arm=NAME` runs one arm. See `random_vs_targeted.yaml`.
- `design: sampled` draws `k` flips per (field, bit) cell of a quantized block, dealt evenly over locations, tensor roles or layers. See `q4k_field_sensitivity.yaml`.
- `baseline_every` interleaves clean conditions, so drift in the host shows.

**Measures run in the order listed.** A measure can depend on an earlier one: `fluency` with `only_if_kld_above` needs `kld` before it.

`configs/simulation.schema.json` gives editors autocomplete and validation for these files.

<!-- cdogsim docs: start (generated, do not edit) -->
## Reference

Generated by `cdogsim docs` from the parameter descriptions in the code.

### Top-level keys

| parameter | default | what it does |
|---|---|---|
| `description` | required | The question this simulation answers, in one sentence |
| `model` | required | A name from configs/models.yaml |
| `backend` | `llamacpp` | A name from configs/backends.yaml; other keys override that entry for this simulation |
| `method` | `flip_measure_restore` | The steps of one condition |
| `attack` | required | Which bits get flipped, and where |
| `measures` | required | What gets recorded: measure name -> its parameters, run in this order |
| `sweep` | see below | What varies between conditions |

### `attack:`

Keys every attack has. Each attack's own parameters are in [cdogsim/attacks/](../cdogsim/attacks/README.md).

| parameter | default | what it does |
|---|---|---|
| `attack.type` | required | Which bits get flipped: random_bits, float_field, block_field or target_row |
| `attack.where` | `file` | file = flip a scratch copy on disk; live = flip the running process's RAM |
| `attack.tensors` | none | Regex on tensor names: only matching tensors are attacked. Try it with `cdogsim tensors` |
| `attack.exercised_only` | `true` | Skip tensors that text measures never run (v.*, mtp.*): flips there can't change any measured output |

### `sweep:`

What varies between conditions. `design: grid` (default): every combination of the listed value lists, `seeds` times; each other key is a parameter path such as `attack.num_flips`. `arms` runs named variants side by side, each with its own values. `design: sampled` (the balanced plan of sim v1): draw `k` flips per (field, bit) cell, dealing locations evenly.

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
<!-- cdogsim docs: end -->
