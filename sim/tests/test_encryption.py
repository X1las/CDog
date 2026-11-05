from __future__ import annotations

import hashlib

import pytest
from cryptography.exceptions import InvalidTag

from cdogsim.blocks import BitSpec
from cdogsim.encryption import decrypt_file, encrypt_file, flip_ciphertext, xor_masks, verify_plaintext


KEY = bytes(range(32))
NONCES = {"gcm": bytes(range(12)), "ctr": bytes(range(16))}


@pytest.mark.parametrize("mode", ["gcm", "ctr"])
@pytest.mark.parametrize("data", [b"streamed plaintext with a short tail", b""])
def test_encrypt_decrypt_round_trip(tmp_path, mode, data):
    source = tmp_path / "source.bin"
    ciphertext = tmp_path / f"{mode}.ciphertext"
    decrypted = tmp_path / f"{mode}.decrypted"
    source.write_bytes(data)

    tag = encrypt_file(source, ciphertext, mode=mode, key=KEY, nonce=NONCES[mode], chunk_size=5)
    assert ciphertext.stat().st_size == len(data)
    assert (tag is not None) is (mode == "gcm")

    decrypt_file(
        ciphertext,
        decrypted,
        mode=mode,
        key=KEY,
        nonce=NONCES[mode],
        tag=tag,
        chunk_size=3,
    )
    assert decrypted.read_bytes() == data


@pytest.mark.parametrize(
    ("mode", "key", "nonce", "chunk_size"),
    [
        ("unknown", KEY, b"n" * 12, 4),
        ("gcm", b"short", NONCES["gcm"], 4),
        ("gcm", KEY, b"n" * 16, 4),
        ("ctr", KEY, b"n" * 12, 4),
        ("ctr", KEY, NONCES["ctr"], 0),
    ],
)
def test_encrypt_rejects_bad_parameters(tmp_path, mode, key, nonce, chunk_size):
    source = tmp_path / "source.bin"
    source.write_bytes(b"data")
    destination = tmp_path / "ciphertext.bin"

    with pytest.raises(ValueError):
        encrypt_file(source, destination, mode=mode, key=key, nonce=nonce, chunk_size=chunk_size)
    assert not destination.exists()


@pytest.mark.parametrize(
    ("mode", "nonce", "tag"),
    [
        ("gcm", NONCES["gcm"], None),
        ("gcm", NONCES["gcm"], b"short"),
        ("ctr", b"n" * 12, None),
        ("ctr", NONCES["ctr"], b"unexpected tag"),
    ],
)
def test_decrypt_rejects_bad_parameters(tmp_path, mode, nonce, tag):
    ciphertext = tmp_path / "ciphertext.bin"
    ciphertext.write_bytes(b"data")
    destination = tmp_path / "decrypted.bin"

    with pytest.raises(ValueError):
        decrypt_file(ciphertext, destination, mode=mode, key=KEY, nonce=nonce, tag=tag)
    assert not destination.exists()


@pytest.mark.parametrize("corruption", ["ciphertext", "tag"])
def test_gcm_authentication_failure_does_not_publish_plaintext(tmp_path, corruption):
    source = tmp_path / "source.bin"
    ciphertext = tmp_path / "ciphertext.bin"
    destination = tmp_path / "decrypted.bin"
    source.write_bytes(b"a message long enough to span multiple chunks")
    tag = encrypt_file(source, ciphertext, mode="gcm", key=KEY, nonce=NONCES["gcm"], chunk_size=7)
    assert tag is not None

    if corruption == "ciphertext":
        changed = bytearray(ciphertext.read_bytes())
        changed[4] ^= 0x01
        ciphertext.write_bytes(changed)
    else:
        changed_tag = bytearray(tag)
        changed_tag[0] ^= 0x01
        tag = bytes(changed_tag)

    with pytest.raises(InvalidTag):
        decrypt_file(
            ciphertext,
            destination,
            mode="gcm",
            key=KEY,
            nonce=NONCES["gcm"],
            tag=tag,
            chunk_size=5,
        )

    assert not destination.exists()
    assert not list(tmp_path.glob(f".{destination.name}.*.partial"))


def test_file_helpers_do_not_overwrite_existing_files(tmp_path):
    source = tmp_path / "source.bin"
    destination = tmp_path / "output.bin"
    source.write_bytes(b"original source")
    destination.write_bytes(b"existing destination")

    with pytest.raises(FileExistsError):
        encrypt_file(source, destination, mode="gcm", key=KEY, nonce=NONCES["gcm"])

    assert source.read_bytes() == b"original source"
    assert destination.read_bytes() == b"existing destination"


def bit(offset, bit_index):
    return BitSpec(tensor="tensor", byte_offset=offset, bit_in_byte=bit_index)


def test_xor_masks_combines_bits_and_cancels_duplicates():
    assert xor_masks([bit(5, 1), bit(5, 1), bit(5, 3), bit(0, 7)], size=6) == {5: 8, 0: 128}
    assert xor_masks([bit(2, 4), bit(2, 4)], size=3) == {}


def test_flip_ciphertext_handles_first_and_last_bytes(tmp_path):
    path = tmp_path / "ciphertext.bin"
    original = bytes([0b00000001, 0b01010101, 0b10000000])
    path.write_bytes(original)
    bits = [bit(0, 0), bit(2, 7)]

    patch = flip_ciphertext(path, bits)

    assert patch == [(0, original[0]), (2, original[2])]
    assert path.read_bytes() == bytes([0, original[1], 0])


def test_flip_ciphertext_combines_multiple_bits_in_one_byte(tmp_path):
    path = tmp_path / "ciphertext.bin"
    path.write_bytes(b"\x00\x20")

    patch = flip_ciphertext(path, [bit(1, 0), bit(1, 3), bit(1, 6)])

    assert patch == [(1, 0x20)]
    assert path.read_bytes() == b"\x00\x69"


def test_flip_ciphertext_reports_original_byte_when_flips_cancel(tmp_path):
    path = tmp_path / "ciphertext.bin"
    path.write_bytes(b"\x00\xa5")

    patch = flip_ciphertext(path, [bit(1, 2), bit(1, 2)])

    assert patch == [(1, 0xA5)]
    assert path.read_bytes() == b"\x00\xa5"


@pytest.mark.parametrize(
    "bits",
    [
        [bit(-1, 0)],
        [bit(3, 0)],
        [bit(0, -1)],
        [bit(0, 8)],
    ],
)
def test_flip_ciphertext_rejects_invalid_bits_before_writing(tmp_path, bits):
    path = tmp_path / "ciphertext.bin"
    original = b"\x11\x22\x33"
    path.write_bytes(original)

    with pytest.raises(ValueError):
        flip_ciphertext(path, bits)

    assert path.read_bytes() == original


def test_verify_plaintext_accepts_identical_files_and_hashes_decrypted_bytes(tmp_path):
    pristine = tmp_path / "pristine.bin"
    decrypted = tmp_path / "decrypted.bin"
    data = b"identical plaintext"
    pristine.write_bytes(data)
    decrypted.write_bytes(data)

    stats = verify_plaintext(pristine, decrypted, {})

    assert stats.changed_bytes == stats.changed_bits == 0
    assert stats.sha256 == hashlib.sha256(data).hexdigest()


def test_verify_plaintext_counts_exact_expected_changes(tmp_path):
    pristine = tmp_path / "pristine.bin"
    decrypted = tmp_path / "decrypted.bin"
    before = b"\x00\xff\x55"
    masks = {0: 0b00000101, 2: 0b10000001}
    pristine.write_bytes(before)
    decrypted.write_bytes(bytes(value ^ masks.get(index, 0) for index, value in enumerate(before)))

    stats = verify_plaintext(pristine, decrypted, masks, chunk_size=2)

    assert stats.changed_bytes == 2
    assert stats.changed_bits == 4
    assert stats.sha256 == hashlib.sha256(decrypted.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("actual", "expected", "message"),
    [
        (b"\x00\x01", {}, "unexpected plaintext difference at byte 1"),
        (b"\x00\x00", {1: 1}, "unexpected plaintext difference at byte 1"),
    ],
)
def test_verify_plaintext_rejects_unexpected_or_missing_changes(tmp_path, actual, expected, message):
    pristine = tmp_path / "pristine.bin"
    decrypted = tmp_path / "decrypted.bin"
    pristine.write_bytes(b"\x00\x00")
    decrypted.write_bytes(actual)

    with pytest.raises(ValueError, match=message):
        verify_plaintext(pristine, decrypted, expected)


def test_verify_plaintext_rejects_different_lengths(tmp_path):
    pristine = tmp_path / "pristine.bin"
    decrypted = tmp_path / "decrypted.bin"
    pristine.write_bytes(b"short")
    decrypted.write_bytes(b"longer")

    with pytest.raises(ValueError, match="plaintext lengths differ"):
        verify_plaintext(pristine, decrypted, {})


@pytest.mark.parametrize("offset", [3, 4])
def test_verify_plaintext_checks_changes_on_both_sides_of_chunk_boundary(tmp_path, offset):
    pristine = tmp_path / "pristine.bin"
    decrypted = tmp_path / "decrypted.bin"
    original = bytearray(b"\x00" * 8)
    changed = bytearray(original)
    changed[offset] = 0x80
    pristine.write_bytes(original)
    decrypted.write_bytes(changed)

    stats = verify_plaintext(pristine, decrypted, {offset: 0x80}, chunk_size=4)

    assert stats.changed_bytes == 1
    assert stats.changed_bits == 1