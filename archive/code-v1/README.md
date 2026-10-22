# code-v1 — the first bit-flip harness (Ollama), frozen

The first bit-flip test scripts, from before the `sim/` simulation framework existed. Kept for its
results and for context on where `sim/`'s blocks came from; superseded by `sim/` for everything except
the live-RAM (`where: live`) control/before/during/after harness and the inverse-test search, both of
which `sim/` now has too (`methods/live_before_after.py`, `methods/target_search.py`).

| | this harness | `sim/` |
|---|---|---|
| backend | Ollama | llama.cpp (`llama-server` / `llama-perplexity`), the prebuilt release pinned in `sim/configs/backends.yaml` |
| disk severity sweep | `code/bitflip_disk_short.py` / `_long.py` | `simulations/random_vs_targeted.yaml` |
| deep probe | `code/bitflip_probe_long.py` | `simulations/deep_probe.yaml` |
| runtime (live RAM) control/before/during/after | `code/bitflip_runtime_short.py` / `_long.py` | `simulations/runtime_before_after.yaml` (`method: live_before_after`; "during" is dropped - see its module docstring for why) |
| inverse test (search for a chosen answer) | `code/bitflip_target_search.py` / `bitflip_runtime_target_search.py` | `simulations/target_search.yaml` / `target_search_live.yaml` (`method: target_search`) |

`code/` the scripts, `TESTING.md` how to run them (inside the sandbox VM in `../../vm/`, which has
since been replaced by the VM `sim/` runs in), `results/` their output, `visualizer/` the plotting tool
`TESTING.md` calls. Nothing here is maintained; `sim/` is where new work goes.
