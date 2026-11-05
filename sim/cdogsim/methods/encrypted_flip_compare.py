"""Compare GCM authentication with CTR corruption for one selected ciphertext bit list."""
from __future__ import annotations

import secrets
import tempfile
import time
from pathlib import Path

from cryptography.exceptions import InvalidTag

from ..blocks import Finding, Method, RunContext
from ..encryption import DiffStats, decrypt_file, encrypt_file, flip_ciphertext, verify_plaintext, xor_masks
from ..registry import register
from .flip_measure_restore import manifest, measure_all, reference


@register("method", "encrypted_flip_compare")
class EncryptedFlipCompare(Method):
    """Encrypt pristine bytes in both modes, flip the same ciphertext bits, and measure verified plaintext."""

    def run(self, ctx: RunContext, p):
        clean = reference(ctx)
        rc, backend = ctx.resolved, ctx.backend
        original_key = ctx.condition["sample_key"]
        attack = rc.attack
        if ctx.condition.get("baseline"):
            bits = []
        else:
            bits = attack.cls().for_spec(rc.sim.attack).choose(
                ctx.gmap,
                attack.params,
                getattr(attack.params, "num_flips", 1),
                ctx.rng,
            )

        pristine = ctx.session.pristine
        masks = xor_masks(bits, pristine.stat().st_size)
        common = {
            "n_flips": len(bits),
            "n_exercised": sum(bit.exercised for bit in bits),
            "n_tensors": len({bit.tensor for bit in bits}),
            "net_ciphertext_bits": sum(mask.bit_count() for mask in masks.values()),
        }
        row: dict = {"sample_key": original_key, **common}
        records: list[dict] = []
        backend_cfg, backend_threads = backend.cfg, backend.threads

        try:
            backend.cfg = rc.backend.params
            backend.threads = rc.backend.params.threads or backend_threads
            for mode in ("gcm", "ctr"):
                with tempfile.TemporaryDirectory(
                    prefix=f"encrypted-{mode}-w{ctx.worker}-",
                    dir=ctx.cache,
                ) as temp_name:
                    temp_dir = Path(temp_name)
                    key = secrets.token_bytes(32)
                    nonce = secrets.token_bytes(12 if mode == "gcm" else 16)
                    ciphertext = temp_dir / "model.ciphertext"
                    decrypted = temp_dir / "model.decrypted"

                    started = time.perf_counter()
                    tag = encrypt_file(
                        pristine, ciphertext, mode=mode, key=key, nonce=nonce
                    )
                    encrypt_s = time.perf_counter() - started

                    patch = flip_ciphertext(ciphertext, bits)
                    records.extend(
                        {"mode": mode, **record} for record in manifest(bits, patch)
                    )

                    decrypt_status = "ok"
                    started = time.perf_counter()
                    try:
                        decrypt_file(
                            ciphertext,
                            decrypted,
                            mode=mode,
                            key=key,
                            nonce=nonce,
                            tag=tag,
                        )
                    except InvalidTag:
                        if mode != "gcm":
                            raise
                        decrypt_status = "auth_failed"
                    finally:
                        decrypt_s = time.perf_counter() - started

                    prefix = f"{mode}_"
                    answer_key = f"{original_key}::{mode}"
                    row.update({
                        f"{prefix}decrypt_status": decrypt_status,
                        f"{prefix}encrypt_s": encrypt_s,
                        f"{prefix}decrypt_s": decrypt_s,
                        f"{prefix}answer_sample_key": answer_key,
                    })
                    if decrypt_status == "auth_failed":
                        row.update({
                            f"{prefix}changed_bytes": None,
                            f"{prefix}changed_bits": None,
                            f"{prefix}plaintext_sha256": None,
                            f"{prefix}measure_status": "skipped_auth_failed",
                        })
                        continue

                    expected = masks if mode == "ctr" else {}
                    stats: DiffStats = verify_plaintext(pristine, decrypted, expected)
                    if mode == "gcm" and masks:
                        raise RuntimeError(
                            "GCM authenticated ciphertext with net corruption; expected authentication rejection"
                        )
                    row.update({
                        f"{prefix}changed_bytes": stats.changed_bytes,
                        f"{prefix}changed_bits": stats.changed_bits,
                        f"{prefix}plaintext_sha256": stats.sha256,
                        f"{prefix}measure_status": "completed",
                    })

                    mode_condition = dict(ctx.condition, sample_key=answer_key)
                    try:
                        backend.start(decrypted)
                        measured = measure_all(ctx, mode_condition, clean, common, bits)
                    finally:
                        backend.stop()
                    for column, value in measured.items():
                        if column not in common:
                            row[f"{prefix}{column}"] = value
        finally:
            try:
                backend.stop()
            finally:
                backend.cfg, backend.threads = backend_cfg, backend_threads

        ctx.files.save_manifest(original_key, records)
        yield row

    def estimate_factor(self, p) -> float:
        return 2.0

    @classmethod
    def check(cls, cc, p):
        if cc.resolved.sim.attack.where != "file":
            yield Finding("refuse", "encrypted_flip_compare requires attack.where: file")
        yield Finding(
            "warn",
            "runtime estimate excludes encryption, decryption, and byte-verification I/O",
        )
