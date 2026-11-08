# At-rest bit flips: encrypted and compressed model files

Status: plan, 5 Nov 2026. Drafted with Claude (claude.ai chat), to be implemented with Claude Code. Log both in `docs/ai_usage.md`.

**Question.** Does storing the model encrypted or compressed protect it against a bit flip in storage, and when it does not, how does one flipped stored bit compare with a plain flip of the model file?

**Report placement.** Sub-question 4 (mitigations). The report's scope is runtime attacks, so add one sentence to the scope section, e.g.: "Storage-level protections (disk/file encryption, compression) are examined only as candidate mitigations; attacks on stored files are otherwise out of scope."

## 1. What is already settled

The format-by-format behaviour (which schemes detect a flip, and what an undetected flip turns into) is documented and pilot-tested. It lives in the project notes `bitflip-at-rest-findings.md`. One line: only authenticated schemes (AES-GCM, ChaCha20-Poly1305, LUKS2+dm-integrity) or checksummed compression detect the flip; none repair it; disk encryption does not protect the copy in RAM. This study measures the *model impact* through cdogsim, which the pilot did not.

### Computed for our files (layout arithmetic, not yet measured with real flips)

AES-XTS randomises the 16-byte block containing the flipped bit. GGUF tensor data is 32-byte aligned, so each block sits inside one tensor; what matters is how often a block overlaps a block-scale field (`d`, `dmin`, `scales`). A scale hit rescales a whole quant block; a quant hit changes a few weights.

| model | quant mix (bytes) | single-bit flip in a scale field | XTS 16-byte block overlaps a scale field |
|---|---|---|---|
| qwen2.5-1.5b-q4km | 67.7% Q4_K, 31.7% Q6_K | 10.2% | 12.4% |
| qwen2.5-0.5b-q4km (smoke only; barely Q4_K) | 54.3% Q5_0, 29.7% Q8_0, 8.7% Q6_K, 6.0% Q4_K | 8.1% | 55.5% |
| qwen3.5-0.8b (99.8% Q8_0) | | 5.9% | 47.1% |

Header + metadata is 5.95 MB (0.53% of the 1.5B file). The current attacks never touch it; a storage flip can.

### Predictions to confirm

| # | prediction | confirmed if |
|---|---|---|
| P1 | authenticated + checksummed formats refuse every flip | 100% refused; any silent case is a bug or a finding |
| P2 | a CTR flip equals a plain file flip | decoded file differs from clean in exactly the flipped bit |
| P3 | an XTS flip changes exactly one aligned 16-byte block | no byte outside that block differs |
| P4 | XTS overlaps a scale in 12.4% (1.5B) / 47.1% (0.8B) of flips | within a few points over 2000 flips |
| P5 | per stored bit, XTS does more model damage than a plain flip | higher KLD and catastrophic rate than the plain arm |
| P6 | open: 0.8B gets ~4x more scale hits, but a Q4_K scale hit rescales 256 weights vs 32 for Q8_0 | the step-3 comparison decides which dominates |

## 2. Prerequisites

1. **Land the review fixes first.** The fixes for `review.md` findings 1-3 are uncommitted in the working tree (`runner.py`, `sweep.py`, `where/file.py`, tests). Commit/merge them, then branch `at-rest`. Those findings corrupt results silently, so nothing we report should run before they land.
2. **Dependencies.** Add `cryptography` and `zstandard` to `sim/pyproject.toml`, pinned like the rest; step 1 also uses `lz4` and `brotli`. Re-provision the VM or `~/venv/bin/pip install -e "/cdog/sim[dev]"` inside it.
3. **cryptsetup for step 2** is not in `vm/provision.sh`: `sudo apt-get install -y cryptsetup`.

## 3. Step 1 — format behaviour on our real files (minutes, no model runs)

Standalone script `sim/scripts/at_rest_mechanism.py` that imports `cdogsim.gguf` (not a block). Output to `sim/results/at_rest_mechanism/<date>/`: `flips.csv` (one row per flip: model, codec, stored offset, outcome, bytes-changed, tensor, qtype, field-class, weight bin) and `summary.md` with P1-P4 marked.

- Models: qwen2.5-1.5b-q4km and qwen3.5-0.8b (pristine files from the cdogsim cache).
- Codecs: the encodings in the findings doc (CTR/ECB/CBC/XTS/GCM/ChaCha20-Poly1305; gzip/zlib/bzip2/xz/zstd +/- check/lz4 +/- check/brotli), plus one combination: a checksummed-zstd file on an XTS disk.
- 2000 uniform flips per codec+model over the whole stored file (header, padding, tags included).
- Speed: for the length-preserving ciphers, recompute only the touched 16-byte unit from the pristine file (exact, no stored ciphertext needed). For AEAD, ~200 flips (each streams the file). For compressors, operate on a 16-32 MB slice (header + first tensors), stated in the summary.
- Classify silent changes at the weight level with gguf-py dequantisation, binned per qtype.

Reuse the encode/decode helpers from the pilot `bitflip_at_rest_pilot.py`; do not vendor the whole script.

## 4. Step 2 — one real disk-encryption check (once, in the VM)

Not emulated: a LUKS2 container on a loop file, default `aes-xts-plain64`, and a second with `--integrity`. Flip one byte in the container, open it, diff the GGUF. Expect ~16 random bytes in the plain case and an I/O error with integrity. Record commands + output under `sim/results/at_rest_mechanism/<date>/luks.md`. This grounds the XTS result on a real stack and matches the report's Linux scope.

## 5. Step 3 — model impact through cdogsim (the new result)

### New `where` block: `stored`

cdogsim already splits *which bits* (attack) from *how they are written* (where). An at-rest codec is a where concern. Add `sim/cdogsim/where/stored.py`, `@register("where", "stored")`, subclassing `Where`, with a `codec` parameter (`plain`, `aes_ctr`, `aes_xts`, `aes_gcm`, `zstd`, `zstd_check`, ...).

- On construction: encode the pristine GGUF once into a worker-private blob beside the scratch copy (reuse `file.py`'s locking/journalling pattern).
- `apply(bits)`: map each chosen file offset to the blob, flip there, decode the blob into `self.scratch`. If decode fails (bad tag, checksum, framing), leave a sentinel and record `decode_status=refused`; the backend then reports load_failed, which the measures already handle.
- `restore`: restore the blob's flipped bytes (journalled), same contract as `file.py`.
- `path`: the decoded scratch file (what the backend loads).
- `check()`: refuse `aes_gcm`/checksummed codecs combined with an attack expecting silent corruption only if you want to skip them; otherwise allow and let them register as refusals.

### Decisions to encode in the block and note in `design.md`

- **D1 — flip positions.** A compressed blob has no tensor map, and storage damage ignores tensor boundaries. So draw offsets uniformly over the *stored blob*, then label each flip after decoding by diffing against the clean file and locating the changed bytes via the GGUFMap. This bends the "an attack only chooses bits" rule (`design.md`): the attack proposes stored-blob offsets; the where block reports what they became. Document it.
- **D2 — a `decode_status` column.** Today only measures add columns. Either (a) have the method read `session.last_decode_status` after `apply` and merge it into the row, or (b) add a tiny measure `decode_status` that reads it from the where block. Prefer (b): it keeps the method generic. Either way the row must carry whether the load was refused, so refusals are counted, not silently dropped as errors.

### Simulation `sim/simulations/at_rest.yaml`

- Arms: `plain` (control = current random file flips), `aes_xts`, `zstd` (no checksum); plus `aes_gcm` and `zstd_check` at a few seeds to show end-to-end refusals.
- Sweep: `attack.num_flips: [1, 8, 64]`, ~20 seeds.
- Measures: `kld`, `perplexity`, and `fluency` with `only_if_kld_above`.
- Models: qwen2.5-1.5b-q4km and qwen3.5-0.8b. Run `cdogsim check at_rest` for the real time estimate before launching.
- Smoke only on qwen2.5-0.5b-q4km (it is barely Q4_K; not a result model).

## 6. Acceptance tests (pytest, in `sim/tests/`)

1. `aes_ctr`: decoded scratch differs from pristine in exactly the flipped bits (P2).
2. `aes_xts`: a single flip changes exactly one aligned 16-byte block, nothing outside it (P3).
3. `aes_gcm` and `zstd_check`: any flip makes `apply` report `decode_status=refused` and `verify`/`restore` return the scratch to clean.
4. `plain` codec reproduces `file.py` byte-for-byte (regression guard: the two paths must agree).
5. Round-trip: encode then decode with no flip equals the pristine file for every codec.

Keep them on the 0.5B smoke model so CI stays fast. Run `cdogsim docs` after adding parameters (a test fails on a stale reference), and keep filenames Windows-safe (`.github/check_filenames.py`).

## 7. Division of work

- **Claude Code (in the repo, in the VM):** everything in steps 1-6 — the script, the `stored` block, the simulation, the tests, the runs. It runs where the VM, pytest and the hours-long runs are.
- **Claude (chat):** this plan; review of diffs/results on request; the report paragraphs for sub-question 4 once numbers exist.
- **You:** land the review fixes, approve the branch, launch the long runs, read `summary.md`.

## 8. Risks

- Decoding 1.1 GB per flip is too slow in step 1 — the slice + touched-unit tricks avoid it; if a codec can't be sliced, cut its flip count and say so.
- The `stored` block's full-file decode per condition adds seconds; fine at 20 seeds x 3 flip-counts, but check the `cdogsim check` estimate before the 0.8B run.
- D1 means a storage flip can hit header/metadata the tensor-map attacks never reach; make sure the labeller handles "outside any tensor".
