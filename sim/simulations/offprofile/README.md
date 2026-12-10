# Off-profile simulations

Simulations here are identical in intent to those in `sim/simulations/`, but they do
**not** fit the `standard` profile (2 workers) on the 6 GiB comet VM, so they live
outside the `simulations/*.yaml` glob that `tests/test_simulations.py` checks on
`standard`. Run them with the `single` profile (1 worker, 6 GiB): a `llama-server`
for one of these peaks near 4-5 GiB, so two at once overflow the VM but one fits.

- **target_swap_qwen3_q8.yaml**: Qwen2.5-3B-Instruct Q8_0. Peaks ~3.67 GiB/worker, so
  `standard` needs ~7.6 GiB (2 workers).
- **target_swap_qwen7_q4km.yaml**: Qwen2.5-7B-Instruct Q4_K_M. Peaks ~4.66 GiB/worker,
  so `standard` needs ~9.6 GiB (2 workers).

Run and check them with:

```
cdogsim check sim/simulations/offprofile/target_swap_qwen3_q8.yaml  --profile single
cdogsim run   sim/simulations/offprofile/target_swap_qwen3_q8.yaml  --profile single
cdogsim check sim/simulations/offprofile/target_swap_qwen7_q4km.yaml --profile single
cdogsim run   sim/simulations/offprofile/target_swap_qwen7_q4km.yaml --profile single
```
