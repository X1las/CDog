"""The llamacpp backend on the real binary and the smoke model. Skipped where they aren't fetched
(CI); runs in the VM and on a native Linux machine set up like it."""
import pytest

from cdogsim import config
from cdogsim.backends.llamacpp import LlamacppBackend, version

CFG = config.load_backends()["llamacpp"]
SMOKE = config.model_path("qwen2.5-0.5b-q4km")
TEAM = config.model_path("qwen3.5-0.8b")
TEXT = config.dataset_path(config.load_datasets()["wikitext_512"])

pytestmark = pytest.mark.skipif(not (config.llamacpp_dir(CFG) / "llama-server").exists() or not SMOKE.exists(),
                                reason="needs `cdogsim fetch llamacpp qwen2.5-0.5b-q4km`")


@pytest.fixture
def backend(tmp_path):
    with LlamacppBackend(CFG, 2, tmp_path) as b:
        yield b


def test_version_is_the_pinned_release():
    assert "11516" in version(CFG)


def test_generate_is_repeatable(backend):
    backend.start(SMOKE)
    a, b = (backend.generate("What is the capital of France? Answer in one sentence.", max_tokens=24) for _ in range(2))
    assert a.status == "ok" and "Paris" in a.text and a.text == b.text
    assert a.n_tokens > 0 and a.tokens_per_s > 0 and backend.load_s > 0
    assert backend.pid() is not None and backend.process().memory_info().rss > SMOKE.stat().st_size / 2


def test_plain_completion_continues_the_text(backend):
    """chat=False: no chat template, the model continues the prompt (sim v1's fluency generation)."""
    backend.start(SMOKE)
    a, b = (backend.generate("Question: Why is the sky blue?\nAnswer:", max_tokens=16, chat=False) for _ in range(2))
    assert a.status == "ok" and a.text == b.text and 0 < a.n_tokens <= 16 and a.tokens_per_s > 0


@pytest.mark.skipif(not TEAM.exists(), reason="needs `cdogsim fetch qwen3.5-0.8b`")
def test_thinking_is_off_for_the_team_model(backend):
    backend.start(TEAM)
    g = backend.generate("What is the capital of France? Answer in one sentence.", max_tokens=60)
    assert g.status == "ok" and "Paris" in g.text and not g.reasoning and g.n_tokens < 30


def test_a_broken_model_is_a_status_not_an_exception(backend, tmp_path):
    broken = tmp_path / "broken.gguf"
    broken.write_bytes(SMOKE.read_bytes()[:20_000_000])
    backend.start(broken)
    g = backend.generate("Hello")
    assert g.status == "load_failed" and "llama-server exited" in g.error
    assert backend.generate("Hello").status == "load_failed"  # remembered: no second load attempt
    p = backend.perplexity(TEXT)
    assert p["status"] == "load_failed"


def test_perplexity_saves_logits_and_scores_kld_against_them(backend, tmp_path):
    backend.start(SMOKE)
    backend.generate("Hi", max_tokens=4)
    base = tmp_path / "clean.kld"
    clean = backend.perplexity(TEXT, save_logits=base)
    assert backend.pid() is None  # the server is stopped first, so the two never share the RAM
    assert clean["status"] == "ok" and clean["ppl"] == pytest.approx(10.3279, abs=1e-3) and base.stat().st_size > 0
    k = backend.perplexity(TEXT, base_logits=base)
    assert k["status"] == "ok" and abs(k["mean_kld"]) <= 1e-5 and k["same_top_p"] == 100  # rounding, see the parser tests


def test_generate_with_logprobs(backend):
    backend.start(SMOKE)
    g = backend.generate("What is the capital of France? Answer in one short sentence.",
                         max_tokens=6, logprobs=True, top_logprobs=3)
    assert g.status == "ok" and len(g.logprobs) == g.n_tokens
    assert all(len(pos) >= 1 and pos == sorted(pos, key=lambda e: -e["logprob"]) for pos in g.logprobs)
    assert any(e["token"].strip().lower() == "paris" for pos in g.logprobs for e in pos)
    # without logprobs=True, the field stays empty (the extra request cost is opt-in)
    assert backend.generate("Hi", max_tokens=2).logprobs == []
