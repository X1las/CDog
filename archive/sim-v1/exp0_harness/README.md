# EXP-0 — Harness & baseline  ·  **PASSED** (8/8 criteria)

Builds the pinned llama.cpp, fetches the pinned model/data, and proves the harness is deterministic and the flipper hits the bit it claims.
Everything later (EXP-1…3) imports from `../lib/`, which is validated here.

## Reproduce
```bash
bash exp0_harness/run.sh        # from sim/, in Git Bash (Windows) / bash (Linux, macOS). ~30 min first time, ~15 min after.
```
Needs: Python ≥3.10, git, CMake, a C++ toolchain (Windows: Visual Studio "Desktop development with C++"), ~2.5 GB disk, internet for the first run.
All downloads are pinned in `../pins.json` (llama.cpp commit; model URL + sha256; dataset sha256) and verified.

| step | script | produces |
|---|---|---|
| 1-2 pin, build, fetch | `setup.py` | `../third_party/` (llama.cpp @ pinned commit, build), `../models/`, `../data/` |
| record environment | `env_report.py` | `../ENVIRONMENT.md` / `.json` (commit, compiler, CPU, model sha256, runtime policy) |
| offset math | `test_flip_semantics.py` | `results/test_flip_semantics.json` — every field/bit/coordinate of 4 real blocks vs gguf-py's dequantiser |
| 3-4 determinism, noise floor | `noise_floor.py` | `results/noise_floor.json`, `floor_by_layer.csv/.png` |
| 6 smoke flip | `smoke_flip.py` | `results/smoke_flip.json` |
| 5 baseline manifest | `build_manifest.py` | `results/manifest_main.json` (1.1 MB), `manifest_selftest.json` |
| gate | `accept.py` | `results/acceptance.md` |

## Results (this machine: i7-9750H, Windows 11, MSVC 19.44; model qwen2.5-1.5b-instruct-q4_k_m)
| | |
|---|---|
| Clean runs reproducible | 5 repeats: PPL 7.041442 every time, KLD 0, generation identical |
| Thread invariance | **bit-identical** at 1, 4, 6, 12 threads (so the protocol's "fix the thread count" worry does not bite here) |
| Offset math | 4,608 flips (all 1,152 addressable bits × 4 real blocks): 0 failures. The test fails when the map is deliberately broken (checked). |
| Smoke flip (`d` bit 14, mid FFN block) | exactly 1 bit differs at the predicted address; PPL 7.04 → 1.7·10⁷; mean KLD 14.8; top-1 agreement 0.4 %; gibberish; repeatable bit-for-bit |
| Manifest | 339 tensors (169 Q4_K); each of 7 injected flips (all 5 fields) localised to the right tensor, region and 1024-block chunk |

### The noise floor is not what the protocol assumes  (important)
The protocol (EXP-0.4) says: run clean-vs-clean, anything smaller is noise. Here clean-vs-clean is **exactly 0** — the CPU backend is fully deterministic —
so that threshold would be useless. The real floor is different: Q4_K inference quantises activations to int8 in every matmul, so **any
non-trivial weight change, however small, re-rolls rounding decisions downstream** and moves the output to a depth-dependent floor.
Measured with the smallest possible Q4_K perturbation (flip the lowest mantissa bit of `d` in one block; 15 depths × 3 blocks):

| flipped block in layer | mean KLD vs clean |
|---|---|
| early (0-9) | 5.3·10⁻³ (median) |
| mid (10-18) | 4.6·10⁻³ |
| late (19-27) | 1.9·10⁻³ |
| last layer (27) | exactly 0 |

Controls that cannot matter give exactly 0: a ×65 536 `d` flip in an embedding row whose token is absent from the text, and a 1-ULP change to an F32 norm weight.
Consequences, used throughout EXP-1: (a) "damage" must be judged against `floor(layer)`, not against 0; (b) KLD cannot rank flips that sit at the floor;
(c) top-1 agreement is ~96-98 % for *any* effective flip, not 100 %. See `results/floor_by_layer.png`.

### Side finding for EXP-2
Hashing only the 4-byte `d,dmin` headers (2.8 % of Q4_K bytes) was only ~3.8-3.9× faster than hashing everything (0.46 s vs 1.80 s, numpy): each header lives in its own
64-byte cache line, so a strided scan still touches ~44 % of the lines. See `../exp2_watchdog/README.md`.

## Reproducibility evidence
- `bash exp0_harness/run.sh` was re-run end to end after everything else: exit 0, 8/8 PASS, and every result file regenerated **identical** (floor CSV byte-identical; JSON identical apart from timings).
- `setup.py` was also run from an empty directory (fresh fetch of the pinned commit + full build, 4.6 min): the resulting binary reproduces PPL 7.041442 / KLD 0 against the original reference logits.
  (This exposed one Windows pitfall — llama.cpp's deep paths exceed 260 characters in nested project folders — now handled with `core.longpaths`.)

## Deviations from `protocol.md` (and why)
- **Model.** The official `qwen2.5-0.5b-instruct-q4_k_m.gguf` is only 6 % Q4_K (hidden size 896 is not a multiple of 256, so llama.cpp used Q5_0/Q8_0); it is kept as `smoke` model only. EXP-0/1 use the 1.5B (68 % Q4_K). No "larger model" has been chosen yet.
- **`--no-mmap`** is spelled `-lm none` in this llama.cpp commit. **`--no-repack`** is used everywhere so the in-RAM Q4_K layout equals the file layout (repacking changes PPL by ~0.6 % and breaks the 144-byte stride).
- **Threads:** not fixed to 1 — measured invariance instead.
- `runbook.md` → `README.md` (same role).
