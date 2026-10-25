"""Shared test helpers: a temporary work folder and results folder, a tiny real GGUF file, and
throwaway blocks, so the runner and `check` can be tested with no model download."""
from __future__ import annotations

import random
from pathlib import Path

import gguf
import numpy as np
import pytest
import yaml
from pydantic import BaseModel

from cdogsim import blocks, config, registry
from cdogsim.backends.base import Backend
from cdogsim.blocks import BitSpec, Finding
from cdogsim.fetch import sha256

TINY = "tiny-test"
TINY_Q4K = "tiny-q4k"
Q4_K = gguf.GGMLQuantizationType.Q4_K
Q8_0 = gguf.GGMLQuantizationType.Q8_0


def write_q4k_gguf(path: Path, n_layers: int = 3) -> Path:
    """A real GGUF whose weight tensors are Q4_K (the quant sim v1 attacks), plus a Q8_0 tensor and an F32
    head. gguf-py can't quantise to Q4_K, so the Q4_K blocks are random bytes: valid 144-byte blocks, which
    is all the bit-addressing and dequantiser checks need. Shapes give token_embd one block per row."""
    rng = np.random.default_rng(1)

    def q4k(n_blocks: int) -> np.ndarray:
        return rng.integers(0, 256, size=(n_blocks, 144), dtype=np.uint8)   # -> ggml shape (256, n_blocks)

    w = gguf.GGUFWriter(str(path), "llama")
    w.add_block_count(n_layers)
    w.add_tensor("token_embd.weight", q4k(8), raw_dtype=Q4_K)               # 8 rows, 1 block each
    for layer in range(n_layers):
        w.add_tensor(f"blk.{layer}.attn_q.weight", q4k(3), raw_dtype=Q4_K)
        w.add_tensor(f"blk.{layer}.ffn_up.weight", q4k(4), raw_dtype=Q4_K)
    q8 = gguf.quants.quantize(rng.standard_normal((6, 32)).astype(np.float32), Q8_0)
    w.add_tensor("blk.0.ffn_down.weight", q8, raw_dtype=Q8_0)               # 6 Q8_0 blocks
    w.add_tensor("output.weight", rng.standard_normal((16, 16)).astype(np.float32))  # an F32 tensor
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def write_tiny_gguf(path: Path) -> Path:
    """A real GGUF: an F32 embedding (vocabulary 16), F32 and F16 layer tensors, a Q8_0 tensor,
    and one vision and one MTP tensor that text measures never run."""
    rng = np.random.default_rng(0)
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_block_count(2)
    w.add_tensor("token_embd.weight", rng.standard_normal((16, 32)).astype(np.float32))
    w.add_tensor("blk.0.attn_q.weight", rng.standard_normal((32, 32)).astype(np.float32))
    w.add_tensor("blk.1.ffn_up.weight", rng.standard_normal((32, 32)).astype(np.float16))
    q = gguf.quants.quantize(rng.standard_normal((4, 64)).astype(np.float32), gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor("blk.1.ffn_down.weight", q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)  # shape (4, 64) from the bytes
    w.add_tensor("blk.1.ssm_dt.bias", np.ones(32, np.float32))
    w.add_tensor("v.blk.0.attn_q.weight", np.ones((8, 8), np.float16))
    w.add_tensor("mtp.fc.weight", np.ones((8, 8), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


@pytest.fixture
def home(tmp_path, monkeypatch):
    """CDOGSIM_HOME and the results folder in tmp_path, with the tiny model fetched and registered."""
    h = tmp_path / "home"
    monkeypatch.setenv("CDOGSIM_HOME", str(h))
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    (h / "models").mkdir(parents=True)
    model = write_tiny_gguf(h / "models" / f"{TINY}.gguf")
    q4k = write_q4k_gguf(h / "models" / f"{TINY_Q4K}.gguf")
    real = config.load_models

    def tiny(path, note):
        return config.Model(source={"url": "https://example.invalid/tiny.gguf"}, sha256=sha256(path),
                            size=path.stat().st_size, notes=note)

    def models():
        return {**real(), TINY: tiny(model, "tests only (Q8_0)"), TINY_Q4K: tiny(q4k, "tests only (Q4_K)")}
    monkeypatch.setattr(config, "load_models", models)
    return h


# Throwaway blocks. They follow the real interfaces, so the runner is exercised as the real blocks use it.

class FakeAttack(blocks.Attack):
    """Chooses random bytes of the selected tensors."""
    class Params(BaseModel):
        model_config = {"extra": "forbid"}
        num_flips: int = 1

    def choose(self, gmap, p, n, rng: random.Random):
        ts = gmap.select(None, exercised_only=True)
        out = []
        for _ in range(n):
            t = rng.choice(ts)
            out.append(BitSpec(t.name, t.data_offset + rng.randrange(t.n_bytes), rng.randrange(8), role=t.role))
        return out


class FakeWhere(blocks.Where):
    """Records flips in memory instead of writing them."""
    def apply(self, bits):
        return list(bits)

    def restore(self, patch):
        pass


class LiveWhere(FakeWhere):
    live = True


class FakeMeasure(blocks.Measure):
    """Returns a score that grows with the number of flips."""
    class Params(BaseModel):
        model_config = {"extra": "forbid"}
        scale: float = 1.0

    def run(self, backend, ctx, p):
        return {"score": p.scale * ctx.columns.get("n_flips", 0)}

    def estimate_s(self, p, model, threads):
        return 2.0


class GenMeasure(FakeMeasure):
    needs = frozenset({"generate"})


class NeedsMagic(FakeMeasure):
    needs = frozenset({"magic"})


class FakeMethod(blocks.Method):
    """flip -> measures -> restore, with a manifest; raises on the conditions named in `fail`."""
    class Params(BaseModel):
        model_config = {"extra": "forbid"}
        fail: list[str] = []
        extra_column: bool = False

    def run(self, ctx, p):
        if any(f in ctx.condition["sample_key"] for f in p.fail):
            raise RuntimeError("asked to fail")
        a = ctx.resolved.attack
        bits = [] if ctx.condition["baseline"] else a.cls().choose(ctx.gmap, a.params, a.params.num_flips, ctx.rng)
        patch = ctx.session.apply(bits)
        try:
            cols = {"n_flips": len(bits), "first_offset": bits[0].byte_offset if bits else None}
            for m in ctx.resolved.measures:
                cols.update(m.cls().run(ctx.backend, blocks.MeasureContext(ctx.condition, None, cols, ctx.files, ctx.cache),
                                        m.params))
        finally:
            ctx.session.restore(patch)
        ctx.files.save_manifest(ctx.condition["sample_key"], [{"tensor": b.tensor, "byte_offset": b.byte_offset} for b in bits])
        if p.extra_column and ctx.condition["seed"] == 1:
            cols["late_column"] = "x"
        yield cols


class RefusingAttack(FakeAttack):
    @classmethod
    def check(cls, cc, p):
        yield Finding("refuse", "no blocks of that type in this model")


class NoopBackend(Backend):
    """Stands in for llama.cpp: the fake blocks never call it."""
    capabilities = frozenset({"perplexity"})
    Params = config.Llamacpp

    def start(self, gguf):
        self.model = gguf


FAKES = [("attack", "fake_bits", FakeAttack), ("attack", "refusing", RefusingAttack), ("where", "fake", FakeWhere),
         ("where", "fake_live", LiveWhere), ("measure", "fake_score", FakeMeasure), ("measure", "fake_gen", GenMeasure),
         ("measure", "needs_magic", NeedsMagic), ("method", "fake_method", FakeMethod), ("backend", "noop", NoopBackend)]


@pytest.fixture
def fakes(home, monkeypatch):
    registry.load_all()
    for kind, name, cls in FAKES:
        registry.register(kind, name)(cls)
    real = config.load_backends
    monkeypatch.setattr(config, "load_backends", lambda: {**real(), "noop": real()["llamacpp"]})
    yield
    for kind, name, _ in FAKES:
        registry.unregister(kind, name)


@pytest.fixture
def sim_file(tmp_path):
    """Write a simulation YAML (a dict) to tmp_path/<name>.yaml, with fake blocks by default."""
    def make(name: str = "fake_sim", **over) -> Path:
        sim = {"description": "A test simulation", "model": TINY, "backend": "noop", "method": "fake_method",
               "attack": {"type": "fake_bits", "where": "fake"}, "measures": {"fake_score": {}},
               "sweep": {"attack.num_flips": [1, 4], "seeds": 2}}
        sim.update(over)
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(sim, sort_keys=False), encoding="utf-8")   # measures run in file order
        return path
    return make
