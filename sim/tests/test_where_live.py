"""`where: live` on the real llama-server and the smoke model: flips its memory in place, restores it,
and the model's own answers prove both actually happened. Skipped where they aren't fetched (CI); runs
in the VM and on a native Linux machine set up like it."""
import pytest

from cdogsim import config
from cdogsim.backends.llamacpp import LlamacppBackend
from cdogsim.blocks import BitSpec
from cdogsim.gguf import GGUFMap
from cdogsim.registry import get
from cdogsim.where.live import ProcessGone

CFG = config.load_backends()["llamacpp"]
SMOKE = config.model_path("qwen2.5-0.5b-q4km")
PROMPT = "What is the capital of France? Answer in one short sentence."

pytestmark = pytest.mark.skipif(not (config.llamacpp_dir(CFG) / "llama-server").exists() or not SMOKE.exists(),
                                reason="needs `cdogsim fetch llamacpp qwen2.5-0.5b-q4km`")

LiveWhere = get("where", "live")


def live_where(backend):
    return LiveWhere(SMOKE, SMOKE, backend, GGUFMap.load(SMOKE))


@pytest.fixture
def backend(tmp_path):
    with LlamacppBackend(CFG, 2, tmp_path) as b:
        b.start(SMOKE)
        yield b


def test_a_baseline_applies_nothing(backend):
    w = live_where(backend)
    assert w.apply([]) == []
    w.restore([])
    assert w.verify_clean()


def test_flip_then_restore_reproduces_the_clean_answer(backend):
    backend.generate(PROMPT, max_tokens=4)   # the server loads lazily: make sure it's up before flipping
    clean = backend.generate(PROMPT, max_tokens=16)
    assert clean.status == "ok" and "Paris" in clean.text

    w = live_where(backend)
    gmap = GGUFMap.load(SMOKE)
    t = gmap["blk.0.attn_q.weight"]
    assert w.verify_clean()
    # every bit of the tensor's first 1500 bytes: small but enough to visibly wreck this tensor's output
    bits = [BitSpec(t.name, t.data_offset + i, b) for i in range(1500) for b in range(8)]
    patch = w.apply(bits)
    assert len(patch) == len(bits) and not w.verify_clean()

    flipped = backend.generate(PROMPT, max_tokens=16)
    assert flipped.status == "ok" and flipped.text != clean.text

    w.restore(patch)
    assert w.verify_clean()
    restored = backend.generate(PROMPT, max_tokens=16)
    assert restored.status == "ok" and restored.text == clean.text


def test_two_flips_in_one_byte_restore_to_the_original(backend):
    backend.generate("Hi", max_tokens=2)
    w = live_where(backend)
    t = GGUFMap.load(SMOKE)["blk.0.attn_q.weight"]
    patch = w.apply([BitSpec(t.name, t.data_offset, 1), BitSpec(t.name, t.data_offset, 4)])
    assert not w.verify_clean()
    w.restore(patch)
    assert w.verify_clean()


def test_a_dead_process_raises_process_gone_not_a_bare_exception(backend):
    backend.generate("Hi", max_tokens=2)
    w = live_where(backend)
    t = GGUFMap.load(SMOKE)["blk.0.attn_q.weight"]
    bits = [BitSpec(t.name, t.data_offset, 0)]
    patch = w.apply(bits)   # locates the tensor and caches its address
    backend.stop()          # the process behind that address is gone
    with pytest.raises(ProcessGone):
        w.apply(bits)
    with pytest.raises(ProcessGone):
        w.restore(patch)


def test_relocates_after_the_backend_restarts(backend):
    """A new process (`backend.stop()` + a fresh `generate`) gets a new PID and, under ASLR, almost
    certainly a different address - the cache must not be reused across it."""
    backend.generate("Hi", max_tokens=2)
    w = live_where(backend)
    t = GGUFMap.load(SMOKE)["blk.0.attn_q.weight"]
    bits = [BitSpec(t.name, t.data_offset, 0)]
    w.apply(bits)
    pid_before, addr_before = w._pid, dict(w._addr)
    backend.stop()
    backend.generate("Hi", max_tokens=2)   # a fresh process
    patch = w.apply(bits)
    assert w._pid != pid_before and w.verify_clean() is False
    w.restore(patch)
    assert w.verify_clean()
