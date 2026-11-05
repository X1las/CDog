"""Streaming file encryption helpers for encrypted-model experiments."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Literal

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from .blocks import BitSpec

Mode = Literal["gcm", "ctr"]


def xor_masks(bits: list[BitSpec], size: int) -> dict[int, int]:
    """Aggregate requested bit flips into net XOR masks, validating before mutation."""
    if type(size) is not int or size < 0:
        raise ValueError("size must be a non-negative integer")

    masks: dict[int, int] = {}
    for bit in bits:
        offset, bit_index = bit.byte_offset, bit.bit_in_byte
        if type(offset) is not int or not 0 <= offset < size:
            raise ValueError(f"byte offset {offset!r} is outside the file size {size}")
        if type(bit_index) is not int or not 0 <= bit_index < 8:
            raise ValueError(f"bit index {bit_index!r} is outside 0..7")
        mask = masks.get(offset, 0) ^ (1 << bit_index)
        if mask:
            masks[offset] = mask
        else:
            masks.pop(offset)
    return masks


def flip_ciphertext(path: Path, bits: list[BitSpec]) -> list[tuple[int, int]]:
    """Flip selected bits in a ciphertext file and return each addressed original byte."""
    path = Path(path)
    with path.open("r+b") as ciphertext:
        size = os.fstat(ciphertext.fileno()).st_size
        masks = xor_masks(bits, size)
        offsets = sorted({bit.byte_offset for bit in bits})
        originals: dict[int, int] = {}

        for offset in offsets:
            ciphertext.seek(offset)
            original = ciphertext.read(1)
            if len(original) != 1:
                raise OSError(f"could not read ciphertext byte at offset {offset}")
            originals[offset] = original[0]

        for offset, mask in masks.items():
            ciphertext.seek(offset)
            ciphertext.write(bytes([originals[offset] ^ mask]))
        ciphertext.flush()

    return [(offset, originals[offset]) for offset in offsets]


def _validate(mode: Mode, key: bytes, nonce: bytes, chunk_size: int) -> None:
    if mode not in ("gcm", "ctr"):
        raise ValueError("mode must be 'gcm' or 'ctr'")
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError("key must be exactly 32 bytes")
    expected_nonce_size = 12 if mode == "gcm" else 16
    if not isinstance(nonce, bytes) or len(nonce) != expected_nonce_size:
        raise ValueError(f"{mode} nonce must be exactly {expected_nonce_size} bytes")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")


def _cipher(mode: Mode, key: bytes, nonce: bytes):
    algorithm = algorithms.AES(key)
    cipher_mode = modes.GCM(nonce) if mode == "gcm" else modes.CTR(nonce)
    return Cipher(algorithm, cipher_mode)


def _ensure_new_destination(destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if not destination.parent.is_dir():
        raise FileNotFoundError(destination.parent)


def encrypt_file(
    source: Path,
    destination: Path,
    *,
    mode: Mode,
    key: bytes,
    nonce: bytes,
    chunk_size: int = 1 << 20,
) -> bytes | None:
    """Encrypt a file to a new ciphertext-only file and return its GCM tag, if any."""
    _validate(mode, key, nonce, chunk_size)
    source, destination = Path(source), Path(destination)
    _ensure_new_destination(destination)
    cipher = _cipher(mode, key, nonce)
    encryptor = cipher.encryptor()

    with source.open("rb") as source_file:
        fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb") as destination_file:
                while chunk := source_file.read(chunk_size):
                    destination_file.write(encryptor.update(chunk))
                destination_file.write(encryptor.finalize())
            return encryptor.tag if mode == "gcm" else None
        except BaseException:
            destination.unlink(missing_ok=True)
            raise


def decrypt_file(
    source: Path,
    destination: Path,
    *,
    mode: Mode,
    key: bytes,
    nonce: bytes,
    tag: bytes | None,
    chunk_size: int = 1 << 20,
) -> None:
    """Decrypt to a private sibling partial file, publishing only after finalization."""
    _validate(mode, key, nonce, chunk_size)
    if mode == "gcm" and (not isinstance(tag, bytes) or len(tag) != 16):
        raise ValueError("gcm decryption requires a 16-byte authentication tag")
    if mode == "ctr" and tag is not None:
        raise ValueError("ctr decryption does not accept an authentication tag")

    source, destination = Path(source), Path(destination)
    _ensure_new_destination(destination)
    cipher_mode = modes.GCM(nonce, tag) if mode == "gcm" else modes.CTR(nonce)
    decryptor = Cipher(algorithms.AES(key), cipher_mode).decryptor()

    with source.open("rb") as source_file:
        fd, partial_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".partial", dir=destination.parent
        )
        partial = Path(partial_name)
        published = False
        try:
            with os.fdopen(fd, "wb") as partial_file:
                while chunk := source_file.read(chunk_size):
                    partial_file.write(decryptor.update(chunk))
                partial_file.write(decryptor.finalize())
            os.link(partial, destination)
            published = True
            partial.unlink()
        except BaseException:
            partial.unlink(missing_ok=True)
            if published:
                destination.unlink(missing_ok=True)
            raise