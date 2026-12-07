# Encrypted-model experiment: coding handoff

## How to use this document

Give the coding model **one numbered step per message**, in order. Include this document in its context.
Ask it to implement that step, list the files it changed, and stop. Do not ask it to build the entire
experiment in one response.

Suggested prompt:

> Read `sim/docs/encrypted-model-experiment.md`. Implement Step N only, including its tests.
> Inspect existing code first. Do not replace working code with placeholders or report success for
> unimplemented behavior. Do not run tests, install packages, download models, or launch simulations.
> State what changed and what remains unverified, then stop.

This document is a plan, not an implementation or a record of experimental results. Paths below are
relative to the repository root. Do not modify the report for this task.

## Goal and fixed decisions

Take a clean GGUF model, encrypt it, flip bits **in the ciphertext**, decrypt it, and record what happens.
Run two modes sequentially for each condition:

| Input corruption | AES-256-GCM | AES-256-CTR |
|---|---|---|
| Zero net flips | Exact original plaintext; run measures | Exact original plaintext; run measures |
| Net payload corruption | Expected authentication rejection; no inference | Same plaintext bits change; run measures |

CTR is an unauthenticated experimental control, not a recommended storage format. GCM authentication
must never be disabled. A changed CTR model is not guaranteed to answer differently or even load.

Fixed implementation decisions:

- One framework condition selects one flip list and uses it for **both** modes.
- One condition yields **one row total**, containing `gcm_...` and `ctr_...` columns.
- Encrypt the whole GGUF, but select flips only from tensor offsets in the pristine model map.
- Ciphertext files contain raw payload only. Keep nonce/tag metadata in memory, outside the file.
  GCM and CTR preserve payload length, so file byte offsets still correspond.
- Use streaming `Cipher`, not the whole-file `AESGCM.encrypt()` convenience API.
- Keep keys in memory, never in results or source control. Use fresh secure randomness, not `ctx.rng`,
  for keys and nonces. Reserve `ctx.rng` for reproducible attack selection.
- Preserve existing runner, backend, and measure interfaces. No new CLI or encryption framework.
- Write tests, but leave test execution, dependency installation, and model runs to the user.

## Current starting point

Observed when preparing this handoff:

- `sim/cdogsim/methods/encrypted_flip_compare.py` is a placeholder. Its `run()` returns an `ok` row
  without encrypting or measuring anything. It also has duplicate and unused imports.
- `sim/pyproject.toml` has a missing comma after `"matplotlib==3.11.2"`, before the newly added
  `cryptography` dependency. Fix this before anything tries to install the project.
- No encryption helper or encrypted-model simulation exists yet.

Re-read these files before editing; another model may already have completed a step.

## Step 0 - Repair the starting point

**Edit:** `sim/pyproject.toml` and `sim/cdogsim/methods/encrypted_flip_compare.py`.

1. Fix the missing dependency-list comma. Preserve unrelated dependency pins.
2. Keep exactly one compatible, pinned `cryptography` dependency. The current proposed pin is
   `42.0.5`; compatibility with the project's Python environments still needs verification.
   Do not claim compatibility based on this document.
3. Remove duplicate imports and unused whole-file `AESGCM` imports from the placeholder.
4. Until Step 5 implements the method, replace its empty success row with an explicit
   `NotImplementedError("encrypted_flip_compare is not implemented yet")`.
5. Keep the existing registration and class name. Do not register a second class with the same name.

**Done when:** the manifest is valid TOML and calling the unfinished method cannot produce a fake success.
Do not install dependencies or execute the method in this step.

## Step 1 - Implement file encryption and decryption only

**Create:** `sim/cdogsim/encryption.py` and `sim/tests/test_encryption.py`.

Use the following helper contracts. These are signatures to implement, not instructions to leave stubs:

```python
Mode = Literal["gcm", "ctr"]

def encrypt_file(
    source: Path, destination: Path, *, mode: Mode, key: bytes, nonce: bytes,
    chunk_size: int = 1 << 20,
) -> bytes | None: ...

def decrypt_file(
    source: Path, destination: Path, *, mode: Mode, key: bytes, nonce: bytes,
    tag: bytes | None, chunk_size: int = 1 << 20,
) -> None: ...
```

Contracts:

1. The caller supplies a new, nonexistent destination in a private temporary directory.
2. Use a 32-byte key. GCM uses a 12-byte nonce and a full 16-byte authentication tag.
   CTR uses a 16-byte initial counter value. Reject invalid arguments explicitly.
3. `encrypt_file()` streams the source through `Cipher(algorithms.AES(key), ...)`.
   Return the GCM tag, or `None` for CTR. Do not prepend or append metadata to ciphertext.
4. `decrypt_file()` writes to a sibling partial file and publishes `destination` only after successful
   finalization. GCM must verify the tag before publication.
5. On `InvalidTag`, remove the partial file and re-raise `InvalidTag`. The method will handle this
   specific exception in Step 5. On other failures, clean partial output and propagate the error.
6. Do not overwrite an existing destination or open the source for writing. Keep created files private.
7. Process fixed-size chunks, including a final short chunk. Do not use `Path.read_bytes()` on models.

**Tests to write:** GCM and CTR round-trips, ciphertext length equals input length, non-block-aligned
input, empty input, rejected bad parameters, corrupted GCM ciphertext/tag, and no published plaintext
after authentication failure. Use a small chunk size in tests to force multiple reads.

**Stop here:** do not connect the helper to the framework yet.

## Step 2 - Implement ciphertext flipping and the manifest data

**Edit:** `sim/cdogsim/encryption.py` and `sim/tests/test_encryption.py`.

Add these contracts:

```python
def xor_masks(bits: list[BitSpec], size: int) -> dict[int, int]: ...

def flip_ciphertext(path: Path, bits: list[BitSpec]) -> list[tuple[int, int]]: ...
```

1. Validate all offsets and bit indices before writing anything:
   `0 <= byte_offset < size` and `0 <= bit_in_byte < 8`.
2. `xor_masks()` aggregates `1 << bit_in_byte` by XOR at each offset.
   Remove zero masks from the returned dictionary. Two identical flips cancel.
3. `flip_ciphertext()` reads each addressed original byte, applies the aggregate XOR, and flushes/closes
   the file before returning. Return `(offset, original_byte)` pairs for all addressed offsets, including
   those whose flips cancelled.
4. Do not flip the pristine file or `ctx.session.path`. Only flip the ciphertext file supplied here.
5. The existing `manifest(bits, patch)` helper in
   `sim/cdogsim/methods/flip_measure_restore.py` can turn this return value into detailed records.
   Those old/new bytes must describe ciphertext, not the clean GGUF.

**Example:** flips `(offset=5, bit=1)`, `(5, 1)`, `(5, 3)` produce `{5: 8}`: three requested flips,
one net changed bit. Do not count three changed bits.

**Tests to write:** first/last bytes, multiple bits in one byte, duplicate cancellation, original-byte
patch values, and invalid input rejected before any bytes change.

## Step 3 - Implement full plaintext verification

**Edit:** `sim/cdogsim/encryption.py` and `sim/tests/test_encryption.py`.

Add a small typed result and a helper:

```python
@dataclass(frozen=True)
class DiffStats:
    changed_bytes: int
    changed_bits: int
    sha256: str

def verify_plaintext(
    pristine: Path, decrypted: Path, expected_masks: dict[int, int], *,
    chunk_size: int = 1 << 20,
) -> DiffStats: ...
```

1. Require equal file lengths.
2. Stream **both complete files**, computing their bytewise XOR and the decrypted file's SHA-256.
3. At every byte, require the actual XOR to equal `expected_masks.get(offset, 0)`.
   Unexpected changes anywhere, including outside selected offsets, must raise a descriptive error.
4. Count changed bytes and use `int.bit_count()` for changed bits.
5. For CTR, supply Step 2's masks. For a successfully authenticated unmodified GCM file, supply `{}`.
6. This helper verifies actual bytes. Do not estimate differences from the manifest alone.

**Tests to write:** identical files, exact expected changes, a change outside the expected offsets,
a missing expected change, different lengths, and corruption on either side of a chunk boundary.

## Step 4 - Define the method's output shape

**Edit:** `sim/cdogsim/methods/encrypted_flip_compare.py`.

Prepare column construction and tests before filling in orchestration. Keep `run()` explicitly
unfinished until Step 5. Use inherited `NoParams`; this version always compares both modes.

Common columns:

| Column | Meaning |
|---|---|
| `n_flips` | Number of selected flip operations, including duplicates |
| `n_exercised` | Existing framework count of flips in exercised tensors |
| `n_tensors` | Number of distinct selected tensor names |
| `net_ciphertext_bits` | Sum of `mask.bit_count()` over Step 2's masks |

For each prefix `gcm` and `ctr`, use:

| Column | Value |
|---|---|
| `<mode>_decrypt_status` | `ok` or `auth_failed` |
| `<mode>_changed_bytes` | Verified plaintext differences, or `None` after rejection |
| `<mode>_changed_bits` | Verified plaintext differences, or `None` after rejection |
| `<mode>_plaintext_sha256` | Verified plaintext hash, or `None` after rejection |
| `<mode>_encrypt_s` | Measured encryption duration |
| `<mode>_decrypt_s` | Measured decryption-attempt duration, even on rejection |
| `<mode>_measure_status` | `completed` or `skipped_auth_failed` |
| `<mode>_answer_sample_key` | `<original sample_key>::<mode>` |
| `<mode>_<measure column>` | Output of configured measures, prefixed after measurement |

`measure_status=completed` means measures ran, not that model inference succeeded. Preserve model
failures in their existing measurement/answer status fields.

**Runner rule:** yield one combined result with top-level `status="ok"` after both modes complete.
Do not yield one row per mode with the same key: `RunFiles.done()` keeps only the last status for a key,
and report loading keeps only the last row for a key.
Do not overwrite the original `sample_key` in `rows.csv`.

## Step 5 - Wire the complete method

**Edit:** `sim/cdogsim/methods/encrypted_flip_compare.py`.

Read `FlipMeasureRestore.run()`, `reference()`, and `measure_all()` in
`sim/cdogsim/methods/flip_measure_restore.py` first. Use their real interfaces.

Implement `run()` in this order:

1. Call `clean = reference(ctx)` before applying condition-specific backend overrides.
   This obtains a cached reference on `ctx.session.pristine`.
2. For a baseline, use `bits = []`. Otherwise use the existing attack pattern:
   `a = ctx.resolved.attack`, bind it with `for_spec(ctx.resolved.sim.attack)`, and call `choose()`
   once with `ctx.gmap`, its params, the requested flip count, and `ctx.rng`.
3. Compute Step 2's masks and common columns. Save the original backend `cfg` and `threads`.
4. Apply this condition's resolved backend settings, following `FlipMeasureRestore.run()`.
5. Loop over `("gcm", "ctr")`, sequentially:
   - Create a unique `TemporaryDirectory` under `ctx.cache`. Use private directory/file permissions.
     Do not put temporary models in the repository or use a fixed filename shared by workers.
   - Generate a fresh 32-byte key and the appropriate nonce with secure randomness.
   - Encrypt `ctx.session.pristine`; time it with `time.perf_counter()`.
   - Flip the ciphertext using Step 2. Build the mode's manifest records before decryption.
   - Attempt decryption and always record its duration.
   - Catch only `InvalidTag` as authentication rejection, and only for GCM. Record the skip fields,
     do not call `backend.start()` or `measure_all()` for this mode, and continue to CTR.
   - On success, verify the decrypted file with Step 3. If GCM ever authenticates net-corrupted
     ciphertext, raise an explicit invariant failure rather than pretending it is the clean control.
   - Start the backend on the **decrypted path**, not the ciphertext or framework scratch path.
   - Make a copy of the condition with `sample_key = f"{original_key}::{mode}"` for answer-table
     attribution. Pass this copy to `measure_all()` with `clean`, common columns, and `bits`.
   - Prefix the returned measurement columns only after all measures finish; measures may read
     earlier measures' unprefixed columns while running.
   - Always stop the backend before the temporary directory exits, including when a measure raises.
6. Combine both modes' manifest records and call `ctx.files.save_manifest(original_key, records)`
   once. Add a `mode` field to every record. Calling it twice with the same key would overwrite it.
7. Restore backend settings in `finally`, even if encryption, verification, or measurement raises.
   Ensure backend shutdown cannot prevent restoration of those settings.
8. Yield the combined row once, after successful cleanup. Do not broadly catch errors and return `ok`.

Important details:

- Never call `ctx.session.apply()` or `restore()` in this method: it only uses the session's pristine
  path. The runner still owns its ordinary scratch session and closes it.
- Never pass `clean=None` for a decrypted condition. That would overwrite clean-reference data.
- Pass the original unprefixed `clean` dictionary into each measurement.
- On GCM rejection, initialize nonapplicable fields to `None`, not zero. Do not fabricate answers.
- Do not write keys/nonces/tags into manifests. It is sufficient to preserve selected flips and actual
  observed ciphertext bytes; exact encrypted artifacts are not a deliverable.
- Normal exceptions must clean temporary files. Forced process termination can leave files behind;
  never reuse such a file as if it were a verified model on resume.

**Done when:** there is no placeholder or unconditional success path, both modes use the same flips,
and the backend can only see a successfully decrypted and verified file.

## Step 6 - Add runner-level tests with fake blocks

**Create:** `sim/tests/test_method_encrypted_flip_compare.py`.

Use `home`, `fakes`, and `sim_file` from `sim/tests/conftest.py`. Use the real `where: file` session.
Use the tiny GGUF and a fake backend/measure; do not load llama.cpp. Existing patterns are in
`sim/tests/test_method_live_before_after.py`.

Write focused tests for:

1. Zero flips: both decryptions succeed, both hashes equal the pristine hash, both differences are zero,
   both modes run measures, and one result row is written.
2. One flip: GCM rejects without a mode-specific backend start; CTR verifies one changed bit and is
   measured on its decrypted path. Reference measurement on the pristine path is still allowed.
3. Duplicate cancelling flips: both modes decrypt to the clean file despite a nonzero requested count.
4. Attack selection occurs once per nonbaseline condition, not once per mode.
5. Baselines do not select flips. A fake measure confirms decrypted conditions receive `clean != None`.
6. Mode-prefixed row values and distinct mode answer keys remain distinguishable.
7. One combined manifest contains both modes, including the rejected GCM mode.
8. On a scripted measure failure: backend stops, temporary files disappear, settings are restored,
   and the runner records an error instead of an `ok` placeholder.
9. I/O failures are not mislabeled as authentication rejection.
10. Pristine bytes and reference cache remain unchanged after conditions.
11. Resume skips the single completed condition, including expected GCM rejection. Parallel workers
    use separate temporary paths. Secure random keys do not consume the attack RNG.

**Stop after writing tests.** Report that they have not been executed.

## Step 7 - Add compatibility and resource checks

**Edit:** the new method, `sim/cdogsim/check.py`, and `sim/tests/test_check.py`.

1. Implement the method's `check()` using `Finding("refuse", ...)` if
   `cc.resolved.sim.attack.where != "file"`. Do not merely check `not where.live`.
2. Keep the standard scratch-disk calculation for other methods. For this method, add
   `2 * workers * model.size / GiB` to the existing disk estimate for ciphertext and plaintext.
   Partial plaintext is renamed, not copied, so it is not another full model allocation.
3. Keep the existing logits allowance and make the insufficient-disk message describe the extra files.
4. Set `estimate_factor()` to `2.0` as an upper-bound multiplier for inference work. Emit an informative
   warning that encryption, decryption, and byte-verification I/O are additional unestimated costs.
   Do not present the estimate as an exact runtime prediction.
5. Add refusal and disk-boundary tests; confirm unrelated methods keep their previous resource estimates.

## Step 8 - Keep answer reporting mode-aware

**Edit:** `sim/cdogsim/report.py` and `sim/tests/test_report.py`.

Why this is necessary: `prompt_bank` writes `sample_key` into `answers.csv.gz`. The report currently
maps those keys to conditions using only the top-level rows. Our mode-specific answer keys would
otherwise be unmapped and their heatmap entries could disappear.

1. Keep the original answer-table columns unchanged; `RunFiles.append_table()` requires a stable schema.
2. Where the report builds the answer-key-to-condition mapping, also map each present
   `gcm_answer_sample_key` to `<condition> [gcm]`, and `ctr_answer_sample_key` to `<condition> [ctr]`.
   Ignore missing values explicitly. Keep the normal mapping and clean reference mapping intact.
3. Add a small encryption-results section only when the prefixed columns exist: include each mode's
   decryption outcome counts and plaintext change counts, plus prefixed prompt-bank counts when present.
   Never interpret missing GCM inference as zero accuracy.
4. Test that clean controls show both modes, rejected GCM produces no invented answer, and ordinary
   reports are unchanged. No general reporting redesign or edits to the LaTeX report are needed.

## Step 9 - Add the simulation and user documentation

**Create:** `sim/simulations/encrypted_model.yaml`.

Use this complete initial configuration:

```yaml
description: Compare ciphertext corruption under AES-GCM and AES-CTR before model inference.
model: qwen3.5-0.8b
method: encrypted_flip_compare
attack: {type: random_bits, where: file}
measures:
  prompt_bank: {bank: short}
sweep:
  attack.num_flips: [0, 1, 8, 64]
  seeds: 3
```

This creates 12 conditions, each comparing both modes. Keep both modes inside the method; do not add a
mode sweep that would choose different flip lists.

Add a short link and usage explanation to `sim/README.md`. Explain authenticated rejection versus
unauthenticated corruption and warn that encryption does not promise a particular model answer.
Regenerate block documentation and schema with `cdogsim docs` when dependencies are available; this
documentation command does not launch a model. Do not manually edit generated sections as a substitute.
If the command cannot be run without installing dependencies, leave it explicitly pending for the user.
Keep this handoff document; do not copy it into the report.

## Step 10 - Validation commands for the user, not the coding model

Do not execute the following automatically. Supply the commands after implementation and distinguish
unexecuted tests from passing tests.

From the activated project environment, after dependency installation:

```bash
cd /cdog/sim
cdogsim docs
pytest -q tests/test_encryption.py tests/test_method_encrypted_flip_compare.py tests/test_check.py tests/test_report.py tests/test_docs.py
cdogsim check encrypted_model
```

The fixture tests require no real model. The configuration check can warn if the model has not been
fetched. After those checks pass, the user can decide whether to fetch the configured model and run
`cdogsim run encrypted_model`.

Final acceptance checklist:

- No unfinished success-shaped placeholders.
- No plaintext flips substituted for ciphertext flips.
- GCM rejection never exposes tentative plaintext to the backend.
- CTR verification proves the complete expected byte difference.
- One row per condition; both modes, manifests, and answer attribution survive reporting and resume.
- Pristine model and clean reference remain intact.
- Keys are not persisted; temporary files and backend state are cleaned on normal/error exits.
- Code is written and test execution status is reported honestly; actual model results are not invented.
