"""The measures on the real binary and the smoke model, clean against clean: every comparison must come out
unchanged. Skipped where llama.cpp or the model isn't fetched (CI)."""
import math

import pytest

from cdogsim import config, registry
from cdogsim.backends.llamacpp import LlamacppBackend
from cdogsim.blocks import MeasureContext
from cdogsim.runner import RunFiles

CFG = config.load_backends()["llamacpp"]
SMOKE = config.model_path("qwen2.5-0.5b-q4km")

pytestmark = pytest.mark.skipif(not (config.llamacpp_dir(CFG) / "llama-server").exists() or not SMOKE.exists(),
                                reason="needs `cdogsim fetch llamacpp qwen2.5-0.5b-q4km`")


@pytest.fixture
def backend(tmp_path):
    with LlamacppBackend(CFG, 2, tmp_path) as b:
        b.start(SMOKE)
        yield b


def reference_then_again(backend, tmp_path, name, **params):
    """The measure on the clean model as the reference, then again as an ordinary condition."""
    cls = registry.get("measure", name)
    m, p = cls(), cls.Params(**params)
    files = RunFiles(tmp_path)
    ref = m.run(backend, MeasureContext({"sample_key": "clean"}, None, {}, files, tmp_path), p)
    again = m.run(backend, MeasureContext({"sample_key": "baseline#001"}, ref, {}, files, tmp_path), p)
    return ref, again


def test_prompt_bank_clean_answers_repeat(backend, tmp_path):
    ref, again = reference_then_again(backend, tmp_path, "prompt_bank", bank="short")
    assert again["n_same_as_clean"] == again["n_total"] == 5 and again["n_errors"] == 0
    assert again["n_correct"] == ref["n_correct"] >= 3 and again["mean_tokens_per_s"] > 0


def test_kld_of_clean_against_clean_is_zero(backend, tmp_path):
    ref, again = reference_then_again(backend, tmp_path, "kld")
    assert ref["ppl_base"] == pytest.approx(10.3279, abs=1e-3)
    assert again["kld_status"] == "ok" and abs(again["mean_kld"]) <= 1e-5 and again["same_top_p"] == 100


def test_fluency_clean_text_repeats(backend, tmp_path):
    ref, again = reference_then_again(backend, tmp_path, "fluency")
    assert again["gen_run"] and again["diverges"] is False and again["gibberish"] is False
    assert again["common_prefix"] > 0 and again["why"] == ""


def test_perf_reads_the_server(backend, tmp_path):
    _, got = reference_then_again(backend, tmp_path, "perf", max_tokens=48)
    assert got["perf_status"] == "ok" and got["tokens_per_s"] > 0 and got["load_s"] > 0
    assert got["rss_mb"] > SMOKE.stat().st_size / 2**20 / 2 and got["cpu_pct"] > 0 and not math.isnan(got["sys_mem_used_mb"])


def test_target_logprob_sees_the_clean_model_near_paris(backend, tmp_path):
    """Score and status against the real, clean smoke model - not `found` (that's the inverse test's
    job to cause, not the clean model's job to already do)."""
    ref, again = reference_then_again(backend, tmp_path, "target_logprob",
                                     prompt="What is the capital of France? Answer in one short sentence.",
                                     target="bagel", window=4)
    assert ref["status"] == "ok" and again["status"] == "ok"
    assert ref["found"] is False and again["found"] is False
    assert ref["score"] == again["score"]   # deterministic: same prompt, same clean model
    assert ref["score"] > -15   # "bagel" is nowhere close, but a real top-20 list always has *some* floor
