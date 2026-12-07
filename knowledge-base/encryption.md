# Encrypted-model comparison

[Index](README.md) | [Evidence and metrics](interpretation.md)

The [2026-11-07_1157](../sim/results/encrypted_model/2026-11-07_1157/rows.csv) and [2026-11-07_1408](../sim/results/encrypted_model/2026-11-07_1408/rows.csv) runs use Qwen3.5-0.8B and each contain 12/12 recorded conditions, three seeds each at 0, 1, 8 and 64 ciphertext flips. Neither has a committed `summary.md`; these counts are from `rows.csv`. The same condition keys and CTR plaintext hashes recur, so the two runs are **not independent draws**.

## What was compared

The [implementation](../sim/cdogsim/methods/encrypted_flip_compare.py) supports **AES-256-GCM and AES-256-CTR only**. Earlier session statements claiming CBC or ECB were implemented or tested were incorrect. Each mode gets a fresh 32-byte key and its own random nonce: GCM uses 12 bytes and a 16-byte authentication tag; CTR uses a 16-byte initial counter. The pristine model is encrypted separately for each mode, with the **same selected bit positions** applied to the two different ciphertexts.

The method authenticates GCM before publishing decrypted plaintext. It streams a complete plaintext comparison before inference: zero differences for successful GCM, and exactly the selected net XOR masks for CTR. Duplicate flips can cancel. Keys, nonces and tags are not recorded in the results; `auth_failed` means GCM inference was skipped, not that an answer was wrong. See the [encryption helpers](../sim/cdogsim/encryption.py) and the [handoff](../sim/docs/encrypted-model-experiment.md) for the contracts.

## Observed results

In each run, all three zero-flip controls decrypted in both modes and scored 5/5. All nine nonzero-flip GCM conditions recorded `auth_failed` and skipped inference; this is successful detection of the tested ciphertext modification, not a model accuracy of zero. All nine CTR decryptions completed and byte verification found the expected 1, 8 or 64 modified plaintext bits. CTR's five-question scores were 5/5 for all 1- and 8-flip conditions, and 4/5, 2/5, 1/5 at 64 flips.

Correctness and exact answer identity are different: at eight CTR flips, the three seeds still scored 5/5 but matched only 4, 4 and 2 of the clean model's answers, respectively. Each run recorded 5 clean-reference answers, 15 GCM zero-flip answers and 60 CTR answers in its `answers.csv.gz`; no GCM answers were generated for rejected ciphertext. The [run environment](../sim/results/encrypted_model/2026-11-07_1408/environment.json) records llama.cpp b11516 and a standard Vagrant VM. The simulation checkout was dirty, so the recorded commit alone does not identify every line of code used.

This illustrates authenticated integrity versus unauthenticated CTR under this setup, not protection of plaintext or live weights after decryption. See the [method](../sim/cdogsim/methods/encrypted_flip_compare.py) and [simulation](../sim/simulations/encrypted_model.yaml).

## Reading the files

- `rows.csv` has one row per condition, including `<mode>_decrypt_status`, `<mode>_changed_bits`, `<mode>_n_correct` and `<mode>_n_same_as_clean`. Read the mode-specific measurement status and error columns as well as the top-level status.
- `answers.csv.gz` holds the actual answer text and question IDs; its `sample_key` is `clean` or `<condition sample_key>::gcm` / `::ctr`. `manifests/` records the selected positions and observed ciphertext bytes per mode.
- `cdogsim report encrypted_model` generates a summary for the latest run. **Known limitation in this checkout:** [report.py](../sim/cdogsim/report.py) looks for `<mode>_prompt_bank_n_total`, but the method and recorded runs use `<mode>_n_total`. The report may therefore omit the question section and claim prompt-bank measurements are absent; inspect `rows.csv` and `answers.csv.gz` directly until reporting is corrected.

The earlier focused fixture test run reported 66 passes in the VM, but that terminal output was not saved as a test report. The two recorded model runs are separate from those fixture tests.
