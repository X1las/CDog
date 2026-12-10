# At-rest mechanism: what one flipped stored bit becomes

Step 1 of [docs/at-rest/PLAN.md](../../../../docs/at-rest/PLAN.md) (section 3). No model was run: each flip is decoded and compared with the clean file, byte by byte and, where it changed a tensor, weight by weight with gguf-py's dequantiser. One row per flip is in `flips.csv`.

- **Run:** 2026-11-09, commit `688c465abfacb2e10590afaad8b909c8e208c54a` on `at-rest`; 56 min on Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz, Python 3.12.3, cryptography 50.0.2, zstandard 0.25.0, lz4 4.4.5, brotli 1.2.1, gguf 0.19.0, numpy 2.5.3.
- **Command:** `python scripts/at_rest_mechanism.py`
- **Flips:** one bit each, uniform over every stored bit (header, padding, tags and frames included), drawn with replacement, seed 0. 2,000 per model and codec; AEAD 200 (each decodes the whole file); the compressors store the first 32 MiB of the file (see the slice column below), since each of their flips decompresses the whole stream.
- **Ciphers:** AES-256 with test keys derived from the seed. CTR/CBC/ECB/XTS encrypt the file padded to whole 4 KiB sectors (XTS: one tweak per sector, plain64), and the loader cuts the padding off again. Each of their flips is decoded over the 3 sectors around it; the first 3 per codec were also decoded in full with the pilot's decoder and agreed byte for byte (see the last table). AEAD stores ciphertext then tag, unpadded.
- **Checked formats** (✓ below: authenticated or checksummed, so P1 expects a refusal): AES-GCM, ChaCha20-Poly1305, gzip, zlib, bzip2, xz, zstd + checksum, lz4 + checksums, and the checksummed zstd file on an XTS disk. `aes_gcm_unverified` is GCM misused (its plaintext is consumed before the tag is checked).

## Models

| model | sha256 | size | header | quant mix (tensor bytes) | compressor slice | bytes in a scale field |
|---|---|---|---|---|---|---|
| qwen2.5-1.5b-q4km | 6a1a2eb6d156 | 1,065.6 MiB | 5.67 MiB (0.5%) | Q4_K 68.1%, Q6_K 31.9%, F32 0.1% | 32 MiB = header + 26.3 MiB of tensors | 10.2% |
| qwen3.5-0.8b | 889ea3b9143c | 774.2 MiB | 10.45 MiB (1.4%) | Q8_0 99.8%, F32 0.2% | 32 MiB = header + 21.5 MiB of tensors | 5.8% |

## Predictions

P5 and P6 (model damage per stored bit) need model runs: they are step 3's question (the `stored` where block). P1 counts any outcome other than a refusal as a failure, as PLAN.md words it, including flips that decoded to the clean bytes; the evidence column says how many were silent changes.

| # | model | measured | verdict |
|---|---|---|---|
| P1 | qwen2.5-1.5b-q4km | 14,400/14,400 refused | PASS |
| P2 | qwen2.5-1.5b-q4km | 2,000/2,000 in-file flips changed exactly the flipped bit; 0 in the sector padding changed nothing | PASS |
| P3 | qwen2.5-1.5b-q4km | 2,000/2,000 in-file flips changed bytes only inside the flipped bit's aligned 16-byte block; bytes changed per flip: 16: 1884, 15: 112, 14: 4 | PASS |
| P4 | qwen2.5-1.5b-q4km | 13.1% of 2,000 XTS flips changed a scale byte (95% CI 11.6%-14.5%); exact share of 16-byte units overlapping a scale in this file: 12.4%; plan: 12.4% | PASS |
| P1 | qwen3.5-0.8b | 14,400/14,400 refused | PASS |
| P2 | qwen3.5-0.8b | 2,000/2,000 in-file flips changed exactly the flipped bit; 0 in the sector padding changed nothing | PASS |
| P3 | qwen3.5-0.8b | 2,000/2,000 in-file flips changed bytes only inside the flipped bit's aligned 16-byte block; bytes changed per flip: 16: 1885, 15: 112, 14: 3 | PASS |
| P4 | qwen3.5-0.8b | 43.5% of 2,000 XTS flips changed a scale byte (95% CI 41.3%-45.7%); exact share of 16-byte units overlapping a scale in this file: 46.3%; plan: 47.1% | FAIL |

## qwen2.5-1.5b-q4km

### Outcome per codec

Shares are of all flips of the codec. *Hit a scale* / *hit the header*: the decoded file changed at least one byte there.

| codec | stored | flips | refused | no change | silent change | silent, other length | median bytes changed | median weights changed | hit a scale | hit the header |
|---|---|---|---|---|---|---|---|---|---|---|
| aes_ctr | 1,065.6 MiB | 2000 | 0.0% | 0.0% | 100.0% | 0.0% | 1 | 1 | 9.2% | 0.7% |
| aes_cbc | 1,065.6 MiB | 2000 | 0.0% | 0.0% | 100.0% | 0.0% | 17 | 32 | 20.5% | 0.8% |
| aes_ecb | 1,065.6 MiB | 2000 | 0.0% | 0.0% | 100.0% | 0.0% | 16 | 31 | 11.6% | 0.4% |
| aes_xts | 1,065.6 MiB | 2000 | 0.0% | 0.0% | 100.0% | 0.0% | 16 | 31 | 13.1% | 0.8% |
| aes_gcm ✓ | 1,065.6 MiB | 200 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |
| chacha20_poly1305 ✓ | 1,065.6 MiB | 200 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |
| aes_gcm_unverified | 1,065.6 MiB | 200 | 0.0% | 0.0% | 100.0% | 0.0% | 1 | 1 | 11.0% | 0.0% |
| gzip ✓ | 27.8 MiB (0.870x) | 2000 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |
| zlib ✓ | 27.9 MiB (0.871x) | 2000 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |
| deflate_raw | 27.9 MiB (0.871x) | 2000 | 0.6% | 0.0% | 93.1% | 6.3% | 1 | 2 | 9.9% | 3.1% |
| bzip2 ✓ | 27.5 MiB (0.860x) | 2000 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |
| xz ✓ | 27.6 MiB (0.861x) | 2000 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |
| zstd | 28.0 MiB (0.874x) | 2000 | 2.5% | 0.0% | 97.5% | 0.0% | 1 | 1 | 6.7% | 4.6% |
| zstd_check ✓ | 28.0 MiB (0.874x) | 2000 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |
| lz4 | 28.8 MiB (0.900x) | 2000 | 1.8% | 0.0% | 98.2% | 0.0% | 1 | 1 | 8.2% | 6.8% |
| lz4_check ✓ | 28.8 MiB (0.900x) | 2000 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |
| brotli | 27.2 MiB (0.850x) | 2000 | 2.2% | 0.0% | 97.8% | 0.0% | 1 | 1 | 7.8% | 0.7% |
| zstd_check_on_xts ✓ | 28.0 MiB (0.874x) | 2000 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |

An AES-CTR flip is a plain flip of the file (P2), so its scale share is the plain one: 9.2% of 2,000 flips; 10.2% of this file's bytes are in a scale field (PLAN.md section 1: 10.2%).

### Silent changes at the weight level

Flips that decoded without an error to other bytes, by the qtype they changed and the largest changed weight relative to its tensor's clean max |w| (`unchanged`: the bytes changed, no dequantised weight did). Header-only changes have no qtype and are not counted here.

| codec | qtype | unchanged | le2x | 2-100x | gt100x | nan_inf |
|---|---|---|---|---|---|---|
| aes_ctr | F32 | 0 | 2 | 0 | 0 | 0 |
| aes_ctr | Q4_K | 0 | 1347 | 6 | 2 | 0 |
| aes_ctr | Q6_K | 0 | 630 | 0 | 0 | 0 |
| aes_cbc | F32 | 0 | 0 | 0 | 1 | 0 |
| aes_cbc | Q4_K | 0 | 1165 | 19 | 121 | 5 |
| aes_cbc | Q6_K | 0 | 624 | 11 | 38 | 1 |
| aes_ecb | F32 | 0 | 0 | 0 | 3 | 0 |
| aes_ecb | Q4_K | 0 | 1206 | 15 | 105 | 9 |
| aes_ecb | Q6_K | 0 | 619 | 7 | 26 | 2 |
| aes_xts | F32 | 0 | 0 | 0 | 2 | 0 |
| aes_xts | Q4_K | 0 | 1193 | 17 | 113 | 15 |
| aes_xts | Q6_K | 0 | 598 | 10 | 33 | 4 |
| aes_gcm_unverified | Q4_K | 0 | 126 | 0 | 0 | 0 |
| aes_gcm_unverified | Q6_K | 0 | 74 | 0 | 0 | 0 |
| deflate_raw | Q6_K | 0 | 1768 | 10 | 21 | 0 |
| zstd | Q6_K | 0 | 1855 | 1 | 3 | 0 |
| lz4 | Q6_K | 1 | 1822 | 2 | 4 | 0 |
| brotli | Q6_K | 0 | 1939 | 1 | 1 | 0 |

## qwen3.5-0.8b

### Outcome per codec

Shares are of all flips of the codec. *Hit a scale* / *hit the header*: the decoded file changed at least one byte there.

| codec | stored | flips | refused | no change | silent change | silent, other length | median bytes changed | median weights changed | hit a scale | hit the header |
|---|---|---|---|---|---|---|---|---|---|---|
| aes_ctr | 774.2 MiB | 2000 | 0.0% | 0.0% | 100.0% | 0.0% | 1 | 1 | 5.2% | 1.1% |
| aes_cbc | 774.2 MiB | 2000 | 0.0% | 0.0% | 100.0% | 0.0% | 17 | 32 | 52.8% | 1.6% |
| aes_ecb | 774.2 MiB | 2000 | 0.0% | 0.0% | 100.0% | 0.0% | 16 | 16 | 48.4% | 1.5% |
| aes_xts | 774.2 MiB | 2000 | 0.0% | 0.0% | 100.0% | 0.0% | 16 | 16 | 43.5% | 1.5% |
| aes_gcm ✓ | 774.2 MiB | 200 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |
| chacha20_poly1305 ✓ | 774.2 MiB | 200 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |
| aes_gcm_unverified | 774.2 MiB | 200 | 0.0% | 0.0% | 100.0% | 0.0% | 1 | 1 | 4.5% | 2.0% |
| gzip ✓ | 23.7 MiB (0.742x) | 2000 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |
| zlib ✓ | 23.8 MiB (0.744x) | 2000 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |
| deflate_raw | 23.8 MiB (0.744x) | 2000 | 0.5% | 0.0% | 87.6% | 11.8% | 1 | 1 | 8.6% | 7.1% |
| bzip2 ✓ | 23.2 MiB (0.726x) | 2000 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |
| xz ✓ | 23.1 MiB (0.723x) | 2000 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |
| zstd | 23.8 MiB (0.742x) | 2000 | 4.7% | 0.0% | 95.3% | 0.0% | 1 | 1 | 14.2% | 7.2% |
| zstd_check ✓ | 23.8 MiB (0.742x) | 2000 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |
| lz4 | 26.2 MiB (0.820x) | 2000 | 2.5% | 0.0% | 97.5% | 0.0% | 1 | 1 | 4.3% | 13.9% |
| lz4_check ✓ | 26.2 MiB (0.820x) | 2000 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |
| brotli | 23.0 MiB (0.718x) | 2000 | 12.9% | 0.0% | 87.1% | 0.0% | 1 | 1 | 9.8% | 3.4% |
| zstd_check_on_xts ✓ | 23.8 MiB (0.742x) | 2000 | 100.0% | 0.0% | 0.0% | 0.0% |  |  | 0.0% | 0.0% |

An AES-CTR flip is a plain flip of the file (P2), so its scale share is the plain one: 5.2% of 2,000 flips; 5.8% of this file's bytes are in a scale field (PLAN.md section 1: 5.9%).

### Silent changes at the weight level

Flips that decoded without an error to other bytes, by the qtype they changed and the largest changed weight relative to its tensor's clean max |w| (`unchanged`: the bytes changed, no dequantised weight did). Header-only changes have no qtype and are not counted here.

| codec | qtype | le2x | 2-100x | gt100x | nan_inf |
|---|---|---|---|---|---|
| aes_ctr | F32 | 7 | 0 | 0 | 0 |
| aes_ctr | Q8_0 | 1958 | 9 | 5 | 0 |
| aes_cbc | F32 | 0 | 0 | 7 | 0 |
| aes_cbc | Q8_0 | 1211 | 191 | 528 | 32 |
| aes_ecb | F32 | 0 | 0 | 5 | 0 |
| aes_ecb | Q8_0 | 1183 | 172 | 583 | 27 |
| aes_xts | F32 | 0 | 0 | 5 | 0 |
| aes_xts | Q8_0 | 1297 | 140 | 502 | 26 |
| aes_gcm_unverified | F32 | 2 | 0 | 0 | 0 |
| aes_gcm_unverified | Q8_0 | 192 | 2 | 0 | 0 |
| deflate_raw | Q8_0 | 1545 | 10 | 32 | 23 |
| zstd | Q8_0 | 1554 | 16 | 96 | 97 |
| lz4 | Q8_0 | 1659 | 12 | 2 | 0 |
| brotli | Q8_0 | 1608 | 23 | 35 | 9 |

## Codec details

| model | codec | plain_bytes | stored_bytes | flips | seconds | spot_checks | frame_flags |
|---|---|---|---|---|---|---|---|
| qwen2.5-1.5b-q4km | aes_ctr | 1,117,320,736 | 1,117,323,264 | 2000 | 10.4 | 3/3 |  |
| qwen2.5-1.5b-q4km | aes_cbc | 1,117,320,736 | 1,117,323,264 | 2000 | 13.9 | 3/3 |  |
| qwen2.5-1.5b-q4km | aes_ecb | 1,117,320,736 | 1,117,323,264 | 2000 | 12.8 | 3/3 |  |
| qwen2.5-1.5b-q4km | aes_xts | 1,117,320,736 | 1,117,323,264 | 2000 | 31.3 | 3/3 |  |
| qwen2.5-1.5b-q4km | aes_gcm | 1,117,320,736 | 1,117,320,752 | 200 | 90.7 |  |  |
| qwen2.5-1.5b-q4km | chacha20_poly1305 | 1,117,320,736 | 1,117,320,752 | 200 | 119.2 |  |  |
| qwen2.5-1.5b-q4km | aes_gcm_unverified | 1,117,320,736 | 1,117,320,752 | 200 | 380.2 |  |  |
| qwen2.5-1.5b-q4km | gzip | 33,554,432 | 29,200,653 | 2000 | 732.8 |  |  |
| qwen2.5-1.5b-q4km | zlib | 33,554,432 | 29,239,570 | 2000 | 591.2 |  |  |
| qwen2.5-1.5b-q4km | deflate_raw | 33,554,432 | 29,239,564 | 2000 | 782.2 |  |  |
| qwen2.5-1.5b-q4km | bzip2 | 33,554,432 | 28,870,811 | 2000 | 5369.5 |  |  |
| qwen2.5-1.5b-q4km | xz | 33,554,432 | 28,904,724 | 2000 | 379.5 |  |  |
| qwen2.5-1.5b-q4km | zstd | 33,554,432 | 29,311,832 | 2000 | 360.7 |  | False |
| qwen2.5-1.5b-q4km | zstd_check | 33,554,432 | 29,311,836 | 2000 | 446.9 |  | True |
| qwen2.5-1.5b-q4km | lz4 | 33,554,432 | 30,212,987 | 2000 | 435.0 |  | {'content': False, 'block': False} |
| qwen2.5-1.5b-q4km | lz4_check | 33,554,432 | 30,215,039 | 2000 | 148.1 |  | {'content': True, 'block': True} |
| qwen2.5-1.5b-q4km | brotli | 33,554,432 | 28,531,099 | 2000 | 521.9 |  |  |
| qwen2.5-1.5b-q4km | zstd_check_on_xts | 33,554,432 | 29,315,072 | 2000 | 725.5 |  |  |
| qwen3.5-0.8b | aes_ctr | 811,843,520 | 811,843,584 | 2000 | 6.4 | 3/3 |  |
| qwen3.5-0.8b | aes_cbc | 811,843,520 | 811,843,584 | 2000 | 9.2 | 3/3 |  |
| qwen3.5-0.8b | aes_ecb | 811,843,520 | 811,843,584 | 2000 | 9.2 | 3/3 |  |
| qwen3.5-0.8b | aes_xts | 811,843,520 | 811,843,584 | 2000 | 19.7 | 3/3 |  |
| qwen3.5-0.8b | aes_gcm | 811,843,520 | 811,843,536 | 200 | 66.2 |  |  |
| qwen3.5-0.8b | chacha20_poly1305 | 811,843,520 | 811,843,536 | 200 | 74.1 |  |  |
| qwen3.5-0.8b | aes_gcm_unverified | 811,843,520 | 811,843,536 | 200 | 208.6 |  |  |
| qwen3.5-0.8b | gzip | 33,554,432 | 24,892,472 | 2000 | 682.0 |  |  |
| qwen3.5-0.8b | zlib | 33,554,432 | 24,967,194 | 2000 | 518.0 |  |  |
| qwen3.5-0.8b | deflate_raw | 33,554,432 | 24,967,188 | 2000 | 586.8 |  |  |
| qwen3.5-0.8b | bzip2 | 33,554,432 | 24,371,916 | 2000 | 3351.6 |  |  |
| qwen3.5-0.8b | xz | 33,554,432 | 24,260,340 | 2000 | 2225.9 |  |  |
| qwen3.5-0.8b | zstd | 33,554,432 | 24,904,393 | 2000 | 243.1 |  | False |
| qwen3.5-0.8b | zstd_check | 33,554,432 | 24,904,397 | 2000 | 294.3 |  | True |
| qwen3.5-0.8b | lz4 | 33,554,432 | 27,521,005 | 2000 | 260.9 |  | {'content': False, 'block': False} |
| qwen3.5-0.8b | lz4_check | 33,554,432 | 27,523,057 | 2000 | 95.2 |  | {'content': True, 'block': True} |
| qwen3.5-0.8b | brotli | 33,554,432 | 24,094,633 | 2000 | 763.2 |  |  |
| qwen3.5-0.8b | zstd_check_on_xts | 33,554,432 | 24,907,776 | 2000 | 438.1 |  |  |

`seconds`: wall time of the codec's encode and flips; for the compressors, the decode time of their flips summed over the parallel workers. `frame_flags`: the checksum bits the pilot reads from a zstd or lz4 frame header.

Step 2 (a real LUKS2 container, with and without `--integrity`) is run by hand in the VM; its record goes next to this file as `luks.md`.
