"""`encrypted_flip_compare`: compare GCM and CTR encrypted GGUFs after bit flips."""
from __future__ import annotations

from ..blocks import Method, RunContext
from ..registry import register

@register("method", "encrypted_flip_compare")
class EncryptedFlipCompare(Method):
    """Compare GCM and CTR encrypted GGUFs after bit flips."""

    def run(self, ctx: RunContext, p):
        raise NotImplementedError("encrypted_flip_compare is not implemented yet")
