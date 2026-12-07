"""The llama-perplexity parsers on real b11516 output (tests/fixtures/llamacpp/).

The fixtures were recorded with the smoke model qwen2.5-0.5b-q4km: a clean run, a run with fp16 `d`
bit 14 flipped in one Q4_K block of blk.2.ffn_down, a run with `d` set to NaN in 64 blocks, HellaSwag on
20 tasks, a truncated file, and the qwen3.5-0.8b-vision file, which this build can't load.
"""
import math
import re
import subprocess
from pathlib import Path

import pytest

from cdogsim import config
from cdogsim.backends import llamacpp
from cdogsim.backends.llamacpp import (LlamacppBackend, parse_completion_logprobs, parse_hellaswag, parse_kld,
                                      parse_logprobs, parse_ppl, perplexity_status)

FIX = Path(__file__).parent / "fixtures" / "llamacpp"


def read(name: str) -> str:
    return (FIX / f"{name}.txt").read_text(encoding="utf-8")


def test_kld_of_a_real_flip():
    text = read("kld_flip_d_b14")
    r = parse_kld(text)
    assert r["mean_kld"] == pytest.approx(16.986820) and r["kld_se"] == pytest.approx(0.218768)
    assert r["ppl_base"] == pytest.approx(10.327899) and r["ppl_q"] == pytest.approx(239045638.894827)
    assert r["same_top_p"] == 0.0 and r["rms_dp"] == pytest.approx(59.724)
    assert r["kld_median"] == pytest.approx(16.435095) and r["kld_p99"] == pytest.approx(25.783752)
    assert r["max_kld"] == pytest.approx(27.415398) and r["mean_dp"] == pytest.approx(-44.433)
    assert perplexity_status(0, text, "kld") == "ok"


def test_clean_vs_clean_prints_rounding_not_zero():
    """Identical logits, yet llama-perplexity prints Mean KLD -0.000001 and a PPL gap of 1.5e-5: its float
    sums round. Clean against clean being exactly 0 is checked on the logits files (doctor), not on these numbers."""
    r = parse_kld(read("kld_clean_vs_clean"))
    assert r["mean_kld"] == pytest.approx(-1e-6) and r["same_top_p"] == 100 and abs(r["dppl"]) < 1e-4


def test_nan_output_is_nonfinite_not_crash():
    text = read("kld_nan")
    assert math.isnan(parse_kld(text)["mean_kld"])
    assert perplexity_status(0, text, "kld") == "nonfinite"


def test_ppl():
    assert parse_ppl(read("ppl_clean_save_base")) == pytest.approx(10.3279)
    assert parse_ppl(read("ppl_plain")) == pytest.approx(10.3279)
    assert perplexity_status(0, read("ppl_plain"), "ppl") == "ok"


def test_hellaswag():
    text = read("hellaswag_20")
    assert parse_hellaswag(text) == (20, pytest.approx(0.30))
    assert perplexity_status(0, text, "hellaswag") == "ok"


def test_failures():
    for name in ("load_failed_truncated", "load_failed_vision"):
        assert perplexity_status(1, read(name), "kld") == "load_failed"
        # in the VM the same failure sometimes stops before its last line
        cut = read(name).split("E llama_perplexity: unable to load model")[0]
        assert perplexity_status(1, cut, "kld") == "load_failed"
    assert perplexity_status(None, "", "kld") == "timeout"
    assert perplexity_status(-11, "Segmentation fault", "kld") == "crash"
    assert "dimension_sections" in read("load_failed_vision")


def test_exit_0_without_results_is_lost_output_not_crash():
    """In the VM, llama.cpp's async logger sometimes drops the tail of the output; the run exits 0.
    Recorded in the VM: the header is the last line on stdout."""
    cut = read("kld_flip_d_b14").split("====== Perplexity statistics")[0]
    cut = cut.split("chunk             PPL")[0] + "chunk             PPL               ln(PPL(Q)/PPL(base))\n"
    assert perplexity_status(0, cut, "kld") == "lost_output"
    hs = re.split(r"^\s*\d+\s+[\d.]+%", read("hellaswag_20"), flags=re.M)[0]
    assert perplexity_status(0, hs, "hellaswag") == "lost_output"
    assert perplexity_status(0, read("ppl_plain").split("Final estimate")[0], "ppl") == "lost_output"
    assert perplexity_status(0, "", "kld") == "lost_output"


@pytest.mark.parametrize("lost, status, attempts", [(1, "ok", 2), (3, "lost_output", 3)])
def test_lost_output_is_run_again(monkeypatch, tmp_path, lost, status, attempts):
    """The backend repeats a run whose output was lost (up to 3 tries); the error keeps rc and both streams."""
    full = read("kld_flip_d_b14")
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        out = "chunk             PPL\n" if len(calls) <= lost else full
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="kl_divergence: 11.57 seconds per pass - ETA ")

    monkeypatch.setattr(llamacpp.subprocess, "run", fake_run)
    monkeypatch.setattr(llamacpp, "binary", lambda cfg, tool: Path(tool))
    b = llamacpp.LlamacppBackend(config.load_backends()["llamacpp"], 2, tmp_path)
    b.start(tmp_path / "m.gguf")
    r = b.perplexity(tmp_path / "t.txt", base_logits=tmp_path / "clean.logits")
    assert r["status"] == status and r["attempts"] == attempts and len(calls) == attempts
    if status == "ok":
        assert r["mean_kld"] == pytest.approx(16.986820) and "error" not in r
    else:
        assert r["error"].startswith("rc=0 | stderr: kl_divergence") and "stdout: chunk" in r["error"]


def test_parse_logprobs_sorts_and_keeps_the_generated_token():
    content = [
        {"token": "The", "logprob": -0.11, "top_logprobs": [
            {"token": "The", "logprob": -0.11}, {"token": "Paris", "logprob": -2.39}]},
        {"token": " capital", "logprob": -0.0009, "top_logprobs": [
            {"token": " capital", "logprob": -0.0009}, {"token": " current", "logprob": -5.4}]},
    ]
    out = parse_logprobs(content)
    assert out == [[{"token": "The", "logprob": -0.11}, {"token": "Paris", "logprob": -2.39}],
                   [{"token": " capital", "logprob": -0.0009}, {"token": " current", "logprob": -5.4}]]


def test_parse_logprobs_adds_the_generated_token_if_missing_from_top_logprobs():
    """Greedy decoding makes this rare (the generated token is usually the most likely one, so top_logprobs
    already includes it) but not impossible, e.g. after a repetition penalty."""
    content = [{"token": "bagel", "logprob": -3.0, "top_logprobs": [{"token": "Paris", "logprob": -0.1}]}]
    assert parse_logprobs(content) == [[{"token": "Paris", "logprob": -0.1}, {"token": "bagel", "logprob": -3.0}]]


def test_parse_logprobs_keeps_the_best_duplicate_token_text():
    content = [{"token": "ba", "logprob": -0.5,
                "top_logprobs": [{"token": "ba", "logprob": -0.5}, {"token": "ba", "logprob": -6.0}]}]
    assert parse_logprobs(content) == [[{"token": "ba", "logprob": -0.5}]]


def test_parse_completion_logprobs_normalizes_the_plain_completion_shape():
    data = {"tokens": ["bag", "el"], "token_logprobs": [-0.2, -0.1],
            "top_logprobs": [{"bag": -0.2, "Paris": -2.0}, {"el": -0.1, "ed": -1.5}]}
    assert parse_completion_logprobs(data) == [
        [{"token": "bag", "logprob": -0.2}, {"token": "Paris", "logprob": -2.0}],
        [{"token": "el", "logprob": -0.1}, {"token": "ed", "logprob": -1.5}],
    ]


def test_plain_completion_requests_and_parses_completion_logprobs(tmp_path, monkeypatch):
    backend = LlamacppBackend(config.load_backends()["llamacpp"], 1, tmp_path)
    backend._url = "http://localhost"
    monkeypatch.setattr(backend, "_ensure_server", lambda: "")
    calls = []

    class Response:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"text": "bagel", "logprobs": {
                "tokens": ["bagel"], "token_logprobs": [-0.1],
                "top_logprobs": [{"bagel": -0.1, "Paris": -2.0}],
            }}]}

    def post(url, *, json, timeout):
        calls.append((url, json))
        return Response()

    monkeypatch.setattr(backend.http, "post", post)
    result = backend.generate("prompt", chat=False, logprobs=True, top_logprobs=3)
    assert calls[0][0].endswith("/v1/completions")
    assert calls[0][1]["logprobs"] == 3 and "top_logprobs" not in calls[0][1]
    assert result.logprobs == [[{"token": "bagel", "logprob": -0.1}, {"token": "Paris", "logprob": -2.0}]]


def test_live_phase_can_prevent_server_respawn(tmp_path, monkeypatch):
    backend = LlamacppBackend(config.load_backends()["llamacpp"], 1, tmp_path)

    class DeadProcess:
        def poll(self):
            return 1

    backend._server = DeadProcess()
    backend._server_started = True
    backend.prevent_respawn = True
    monkeypatch.setattr(backend, "_ensure_server", lambda: pytest.fail("server respawn was attempted"))
    result = backend.generate("prompt")
    assert result.status == "crash" and "respawn is disabled" in result.error


def test_parse_logprobs_of_nothing_is_empty():
    assert parse_logprobs(None) == [] and parse_logprobs([]) == []
