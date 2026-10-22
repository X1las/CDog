# EXP-2 — Prioritised watchdog (RQ2)  ·  **NOT RUN — gated on the EXP-1 checkpoint**

Protocol §7 requires a human to review the EXP-1 damage ranking before this is built, because the ranking decides the tiered
policy's frequencies. Nothing here has been executed; no result in this folder is a finding.

## What is ready for it (from EXP-0)
- `../exp0_harness/results/manifest_main.json` — per-tensor sha256 plus per-1024-block chunk hashes split into `hdr` (d,dmin) / `scales` / `qs`.
- `../lib/manifest.py` — `build()` / `diff()`; localises a flip to (tensor, region, chunk).
- `../lib/flip.py` — `tensor_relative_offset()` gives the byte+bit to flip in live memory (valid with `--no-repack`).
- Runtime policy already fixed for everything: `-lm none --no-repack` (weights in writable RAM, GGUF block layout, stride 144 B).

## Things EXP-0/1 found that change the design (read before building)
1. **"Hash 2.8 % of the bytes" is not "2.8 % of the memory traffic".** Each 4-byte `d,dmin` header sits in its own 144-byte block, i.e. its own
   64-byte cache line, so a strided header scan touches ~44 % of the cache lines. Measured in numpy: header-only hashing was only
   ~3.9x faster than hashing everything (`../exp0_harness/results/manifest_selftest.json`). A tiered policy needs a *shadow table* of headers
   (or an incrementally-updated checksum) to get the saving the protocol assumes — decide this before implementing policy B.
2. Route B1 needs in-process access to the tensor buffers (the stock tools do not expose them). Plan: a small C++ tool linking `libllama` from
   `../third_party/llama.cpp`. Route B2 on Windows uses `WriteProcessMemory` instead of `process_vm_writev`.
3. The latency metric must be defined against *injected-flip time*, and the verifier must not share the attacker's address space bookkeeping.

## Intended layout (per protocol)
`README.md` (this) · `watchdog.{cpp,py}` · `run.sh` · `results/`
