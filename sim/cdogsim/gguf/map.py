"""Where every tensor of a GGUF file lives, what it is, and whether text measures run it.

Ported from sim v1's lib/gguf_map.py (02 C1), widened to every tensor type and to the team model's
names: `ssm_dt.bias` and friends get a role, and the vision encoder (`v.*`) and the multi-token
prediction head (`mtp.*`) are marked not exercised, since text prompts never run them (01 §7, B4).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path

import gguf

ATTN = {"attn_q", "attn_k", "attn_v", "attn_qkv", "attn_output", "attn_gate"}
FFN = {"ffn_gate", "ffn_up", "ffn_down"}
NOT_EXERCISED = ("v.", "mtp.", "mm.")  # vision encoder, MTP head, multimodal projector

_blk = re.compile(r"^blk\.(\d+)\.(.+?)(?:\.weight|\.bias)?$")


def classify(name: str) -> tuple[int | None, str]:
    """(layer, role): `blk.14.ffn_up.weight` -> (14, "ffn_up"). Same roles as sim v1 for its tensors."""
    if name.startswith("v."):
        return None, "vision"
    if name.startswith("mtp."):
        return None, "mtp"
    m = _blk.match(name)
    if m:
        return int(m.group(1)), m.group(2)
    return None, {"token_embd.weight": "token_embd", "output.weight": "output"}.get(name, "other")


@dataclass(frozen=True)
class TensorInfo:
    name: str
    qtype: str          # e.g. "Q4_K", "Q8_0", "F32"
    shape: tuple        # ggml order (ne0 = row length, ne1, ...)
    n_bytes: int
    data_offset: int    # absolute file offset of the first byte
    layer: int | None   # blk.N -> N
    role: str           # attn_q ... ffn_down | token_embd | output | vision | mtp | other
    exercised: bool     # do text measures run it? (B4)

    @property
    def group(self) -> str:
        """attention | ffn | embedding | head | other (sim v1's groups)"""
        if self.role in ATTN:
            return "attention"
        if self.role in FFN:
            return "ffn"
        return {"token_embd": "embedding", "output": "head"}.get(self.role, "other")

    @property
    def block_size(self) -> int:
        """Weights per block (1 for F32/F16)."""
        return gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[self.qtype]][0]

    @property
    def n_blocks(self) -> int:
        """Quantized blocks in the tensor; 0 for F32/F16/BF16."""
        size, type_size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[self.qtype]]
        return self.n_bytes // type_size if size > 1 else 0


@dataclass(frozen=True)
class GGUFMap:
    path: Path
    arch: str
    n_layers: int | None
    n_vocab: int | None
    tensors: tuple[TensorInfo, ...]

    @classmethod
    def load(cls, path: Path) -> GGUFMap:
        """Parsed once per file version (path, size, mtime)."""
        st = Path(path).stat()
        return _load(str(Path(path).resolve()), st.st_size, st.st_mtime_ns)

    def __getitem__(self, name: str) -> TensorInfo:
        return self._by_name[name]

    @cached_property
    def _by_name(self) -> dict[str, TensorInfo]:
        return {t.name: t for t in self.tensors}

    def select(self, pattern: str | None = None, exercised_only: bool = False) -> list[TensorInfo]:
        """Tensors whose name matches the regex `pattern` (re.search), optionally only exercised ones."""
        rx = re.compile(pattern) if pattern else None
        return [t for t in self.tensors if (not exercised_only or t.exercised) and (rx is None or rx.search(t.name))]

    def quant_mix(self, tensors: list[TensorInfo] | None = None) -> dict[str, dict]:
        """Per tensor type: tensors, bytes, share of the tensor bytes, blocks (03 §2.1: catches a mislabelled 'Q4_K' model)."""
        ts = self.tensors if tensors is None else tensors
        total = sum(t.n_bytes for t in ts) or 1
        mix: dict[str, dict] = {}
        for t in sorted(ts, key=lambda t: -t.n_bytes):
            m = mix.setdefault(t.qtype, {"tensors": 0, "bytes": 0, "share": 0.0, "blocks": 0})
            m["tensors"] += 1
            m["bytes"] += t.n_bytes
            m["blocks"] += t.n_blocks
        for m in mix.values():
            m["share"] = round(m["bytes"] / total, 4)
        return dict(sorted(mix.items(), key=lambda kv: -kv[1]["bytes"]))

    def summary(self) -> dict:
        """What environment.json records about the model."""
        return {"arch": self.arch, "n_layers": self.n_layers, "n_vocab": self.n_vocab, "n_tensors": len(self.tensors),
                "not_exercised_tensors": sum(not t.exercised for t in self.tensors), "quant_mix": self.quant_mix()}


@cache
def _load(path: str, size: int, mtime_ns: int) -> GGUFMap:
    r = gguf.GGUFReader(path, "r")
    try:
        arch = str(r.fields["general.architecture"].contents())
        block_count = r.fields.get(f"{arch}.block_count")
        tensors = []
        for t in r.tensors:
            layer, role = classify(t.name)
            tensors.append(TensorInfo(t.name, t.tensor_type.name, tuple(int(x) for x in t.shape), int(t.n_bytes),
                                      int(t.data_offset), layer, role, not t.name.startswith(NOT_EXERCISED)))
        emb = next((t for t in tensors if t.role == "token_embd"), None)
        tokens = r.fields.get("tokenizer.ggml.tokens")
        n_vocab = emb.shape[1] if emb and len(emb.shape) > 1 else (len(tokens.data) if tokens else None)
        n_layers = int(block_count.contents()) if block_count else None
    finally:
        del r  # release the memmap
    return GGUFMap(Path(path), arch, n_layers, n_vocab, tuple(tensors))
