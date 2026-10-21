"""`flip_measure_restore` end to end through the runner (03 §3.4, §10 item 7): the real attacks, `where: file`
and the real measures, on a tiny GGUF, with a scripted backend that answers badly whenever the file it
loaded differs from the pristine one. No model download, so it runs in CI."""
import csv
import gzip
import json
from pathlib import Path

import pandas as pd
import pytest

from cdogsim import config, registry, report, runner
from cdogsim.backends.base import Backend, GenResult
from cdogsim.blocks import Measure
from cdogsim.measures.prompt_bank import load_bank
from conftest import TINY

CLEAN_SHORT = {"capital": "The capital of France is Paris.", "math": "42", "colors": "Red, blue and yellow.",
               "code": "print('hello')", "translate": "Bonjour"}
CLEAN_TEXT = "The sky is blue because air scatters blue light more than red light."


class FileAware(Backend):
    """Answers like the clean model when the loaded file equals the pristine model, and like a broken one
    when it doesn't. Records what it was asked, with the file and the thread count."""
    capabilities = frozenset({"generate", "perplexity"})
    Params = config.Llamacpp
    calls: list = []

    def start(self, gguf):
        self.model = Path(gguf)
        FileAware.calls.append(("start", self.model.name, self.threads))

    def _flipped(self) -> bool:
        pristine = config.model_path(self.model.stem.split("_w")[0])   # scratch copies are <model>_w<N>.gguf
        return self.model.read_bytes() != pristine.read_bytes()

    def generate(self, prompt, max_tokens=None, *, chat=True):
        if self._flipped():
            return GenResult(text="zz" * 40, n_tokens=40, tokens_per_s=10.0)
        answers = {q.text: CLEAN_SHORT[q.id] for q in load_bank("short")}
        return GenResult(text=answers.get(prompt, CLEAN_TEXT), n_tokens=8, tokens_per_s=20.0)

    def perplexity(self, text, *, ctx=512, chunks=1, base_logits=None, save_logits=None, hellaswag_tasks=None):
        FileAware.calls.append(("save" if save_logits else "score", self.model.name, self.threads))
        if save_logits:
            save_logits.write_bytes(b"clean logits")
            return {"status": "ok", "ppl": 7.0, "wall_s": 0.1}
        bad = self._flipped()
        return {"status": "ok", "wall_s": 0.1, "mean_kld": 2.5 if bad else -1e-6, "same_top_p": 40.0 if bad else 100.0,
                "ppl_q": 90.0 if bad else 7.0, "ppl_base": 7.0}


class Boom(Measure):
    """Raises once the model is flipped, to show the flips are restored anyway."""
    def run(self, backend, ctx, p):
        if ctx.bits:
            raise RuntimeError("boom")
        return {"boom": 0}


@pytest.fixture
def scripted(fakes, monkeypatch):
    FileAware.calls = []
    registry.register("backend", "file_aware")(FileAware)
    registry.register("measure", "boom")(Boom)
    real = config.load_backends
    monkeypatch.setattr(config, "load_backends", lambda: {**real(), "file_aware": real()["llamacpp"]})
    yield
    registry.unregister("backend", "file_aware")
    registry.unregister("measure", "boom")


def sim(sim_file, **over):
    base = {"model": TINY, "backend": "file_aware", "method": "flip_measure_restore",
            "attack": {"type": "random_bits", "where": "file"},
            "measures": {"weight_delta": {}, "kld": {}, "fluency": {}, "prompt_bank": {"bank": "short"}},
            "sweep": {"attack.num_flips": [0, 4], "seeds": 2, "baseline_every": "round"}}
    return sim_file("fmr", **{**base, **over})


def rows_of(run_dir):
    with open(run_dir / "rows.csv", newline="", encoding="utf-8") as f:
        return {r["sample_key"]: r for r in csv.DictReader(f)}


def scratch_is_pristine(worker: int) -> bool:
    return config.scratch_path(TINY, worker).read_bytes() == config.model_path(TINY).read_bytes()


def test_flip_measure_restore_end_to_end(scripted, sim_file):
    out = runner.run(sim(sim_file), [], "standard", log=lambda s: None)
    assert out.ran == 6 and out.failed == 0 and not out.stopped
    rows = rows_of(out.run_dir)
    assert set(rows) == {"num_flips=0#00", "num_flips=4#00", "baseline#001", "num_flips=0#01", "num_flips=4#01", "baseline#002"}
    for key in ("num_flips=0#00", "baseline#001"):        # nothing flipped: identical to the clean reference
        r = rows[key]
        assert r["n_flips"] == "0" and float(r["mean_kld"]) == -1e-6 and r["n_correct"] == "5" and r["n_same_as_clean"] == "5"
        assert r["diverges"] == "False" and r["gibberish"] == "False" and float(r["dw_rel"]) == 0
    flipped = rows["num_flips=4#01"]
    assert flipped["n_flips"] == "4" and int(flipped["n_exercised"]) == 4
    assert float(flipped["mean_kld"]) == 2.5 and flipped["n_correct"] == "0" and flipped["gibberish"] == "True"
    assert float(flipped["dw_rel"]) > 0
    # the reference: measured once, on the pristine file, though two workers ran
    assert [c for c in FileAware.calls if c[0] == "save"] == [("save", f"{TINY}.gguf", 2)]
    assert all(c[1] != f"{TINY}.gguf" for c in FileAware.calls if c[0] == "score")   # conditions load the scratch copy
    ref = json.loads((out.run_dir / "reference.json").read_text())
    (only,) = ref.values()
    assert only["columns"]["n_correct"] == 5 and set(only["measures"]) == {"weight_delta", "kld", "fluency", "prompt_bank"}
    # restored: both scratch copies equal the pristine model again
    assert scratch_is_pristine(0) and scratch_is_pristine(1)
    # the manifest has every flip with its byte before and after
    with gzip.open(out.run_dir / "manifests" / "num_flips=4#01.jsonl.gz", "rt") as f:
        flips = [json.loads(line) for line in f]
    assert len(flips) == 4 and all(r["exercised"] and r["role"] for r in flips)
    for r in flips:   # all flips in a byte are applied in new_byte, so each one's bit differs
        assert (r["old_byte"] ^ r["new_byte"]) >> r["bit_in_byte"] & 1
    assert not (out.run_dir / "manifests" / "baseline#001.jsonl.gz").exists()
    with gzip.open(out.run_dir / "answers.csv.gz", "rt") as f:
        answers = list(csv.DictReader(f))
    assert len(answers) == 5 * 7 and sum(a["sample_key"] == "clean" for a in answers) == 5


def test_resume_reuses_the_reference(scripted, sim_file):
    first = runner.run(sim(sim_file), [], "low", limit=2, log=lambda s: None)
    second = runner.run(sim(sim_file), [], "low", log=lambda s: None)
    assert second.run_dir == first.run_dir and second.ran == 4
    assert sum(c[0] == "save" for c in FileAware.calls) == 1


def test_flips_are_restored_when_a_measure_raises(scripted, sim_file):
    out = runner.run(sim(sim_file, measures={"boom": {}}), [], "low", log=lambda s: None)
    rows = rows_of(out.run_dir)
    assert rows["num_flips=4#00"]["status"] == "error" and "boom" in rows["num_flips=4#00"]["error"]
    assert rows["num_flips=0#01"]["status"] == "ok" and rows["baseline#002"]["status"] == "ok"
    assert scratch_is_pristine(0)


def test_swept_threads_apply_to_the_conditions_not_the_reference(scripted, sim_file):
    path = sim(sim_file, attack={"type": "random_bits", "where": "file", "num_flips": 0},
               sweep={"backend.threads": [1, 3]}, measures={"kld": {}})
    out = runner.run(path, [], "low", log=lambda s: None)   # low: 1 worker x 2 threads
    assert out.ran == 2 and out.failed == 0
    assert [c for c in FileAware.calls if c[0] in ("save", "score")] == [
        ("save", f"{TINY}.gguf", 2), ("score", f"{TINY}_w0.gguf", 1), ("score", f"{TINY}_w0.gguf", 3)]
    text = report.summarise(out.run_dir)
    assert "2 of 2 identical to the clean reference" in text and "backend.threads" in text


def test_a_swept_measure_parameter_gets_its_own_reference(scripted, sim_file):
    path = sim(sim_file, measures={"prompt_bank": {"bank": "short"}}, sweep={"measures.prompt_bank.max_tokens": [10, 20]})
    out = runner.run(path, [], "low", log=lambda s: None)
    assert out.failed == 0 and len(json.loads((out.run_dir / "reference.json").read_text())) == 2


def test_report_of_a_cdog_style_run(scripted, sim_file):
    path = sim(sim_file, measures={"prompt_bank": {"bank": "short"}, "fluency": {"chat": True}},
               sweep={"arms": {"random": {"attack.num_flips": [1, 8]},
                               "floats": {"attack.type": "float_field", "attack.num_flips": [2]}},
                      "seeds": 2, "baseline_every": "round"})
    out = runner.run(path, [], "standard", log=lambda s: None)
    assert out.ran == 8 and out.failed == 0
    rows = rows_of(out.run_dir)
    assert rows["arm=floats,num_flips=2#00"]["arm"] == "floats" and rows["arm=floats,num_flips=2#00"]["attack.type"] == "float_field"
    with gzip.open(out.run_dir / "manifests" / "arm=floats,num_flips=2#00.jsonl.gz", "rt") as f:
        assert all(json.loads(line)["field"] == "exponent" for line in f)   # the arm's attack ran
    text = report.summarise(out.run_dir)
    assert "## Questions (prompt_bank)" in text and "baselines (n=2)" in text
    assert "| random | 8 | 2 | 0 |" in text and "| floats | 2 | 2 | 0 |" in text   # arm, flips, n, accuracy
    assert "2 of 2 identical to the clean reference" in text
    assert (out.run_dir / "figures" / "accuracy_and_speed_vs_flips.png").exists()
    assert (out.run_dir / "figures" / "answers_heatmap.png").exists()


def test_report_of_a_sampled_kld_run(scripted, sim_file):
    path = sim(sim_file, model="tiny-q4k", attack={"type": "block_field", "where": "file", "qtype": "Q4_K"},
               measures={"weight_delta": {}, "kld": {}, "fluency": {"only_if_kld_above": 0.02, "audit_every": 6}},
               sweep={"design": "sampled", "seed": 1, "cells": {"field": ["d", "dmin"], "bit": [0, 14]}, "k": 3,
                      "locations": ["attn_early", "ffn_early", "ffn_late"]})
    out = runner.run(path, [], "standard", log=lambda s: None)
    assert out.ran == 12 and out.failed == 0
    text = report.summarise(out.run_dir)
    assert "## Damage by field and bit (sim v1's analysis)" in text and "Floor: this run's null cells only" in text
    cells = pd.read_csv(out.run_dir / "cells.csv")
    assert sorted(zip(cells.field, cells.bit)) == [("d", 0), ("d", 14), ("dmin", 0), ("dmin", 14)]
    assert (cells.n == 3).all() and (cells.p_catastrophic == 1).all()   # the scripted model scores 2.5 nats on any flip
    assert "Bytes holding catastrophic flips: 0 (3 of 3), 1 (3 of 3), 2 (3 of 3), 3 (3 of 3)." in text
    assert (out.run_dir / "figures" / "field_bit_heatmap.png").exists()
