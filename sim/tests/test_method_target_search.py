"""`target_search` (the inverse test) end to end through the runner, with a scripted backend that
answers from a fixed sequence (one entry per generate() call - the first is the clean reference, the
rest are the search's candidates) - deterministic and fast, no model download needed."""
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from cdogsim import config, registry, runner
from cdogsim.backends.base import Backend, GenResult
from cdogsim.blocks import Measure, Where
from cdogsim.methods import target_search
from cdogsim.where.live import ProcessGone, TensorNotLocated
from conftest import TINY


class ScriptedScores(Backend):
    """`sequence`: a class-level list of (text, logprobs), consumed one per `generate()` call, clamped
    at the end. Counts calls and `start()`s (file-mode restarts) on the class, so a fresh instance per
    worker still shares one script and one tally."""
    capabilities = frozenset({"generate", "logprob", "pid"})
    Params = config.Llamacpp
    sequence: list = []
    calls = 0
    restarts = 0

    def start(self, gguf):
        self.model = Path(gguf)
        type(self).restarts += 1

    def generate(self, prompt, max_tokens=None, *, chat=True, logprobs=False, top_logprobs=5):
        i = min(type(self).calls, len(type(self).sequence) - 1)
        type(self).calls += 1
        text, lp = type(self).sequence[i]
        if text is None:
            raise RuntimeError("scripted failure")
        return GenResult(text=text, status="ok", n_tokens=4, logprobs=lp if logprobs else [])

    def pid(self):
        return 1000 + type(self).restarts   # a fresh "pid" every restart, for the live-mode tests


def _reset_scripted():
    ScriptedScores.calls = 0
    ScriptedScores.restarts = 0
    ScriptedScores.sequence = []


@pytest.fixture
def scripted(fakes, monkeypatch):
    _reset_scripted()
    registry.register("backend", "scored")(ScriptedScores)
    real = config.load_backends
    monkeypatch.setattr(config, "load_backends", lambda: {**real(), "scored": real()["llamacpp"]})
    yield
    registry.unregister("backend", "scored")


def sim(sim_file, sequence, *, where="fake", **over):
    ScriptedScores.sequence = sequence
    base = {"model": TINY, "backend": "scored", "method": "target_search",
            "attack": {"type": "fake_bits", "where": where, "num_flips": 1},
            "measures": {"target_logprob": {"prompt": "What is the capital of France?", "target": "bagel",
                                           "window": 4, "max_tokens": 4}},
            "sweep": {"seeds": 1}}
    return sim_file("ts", **{**base, **over})


def one_row(out):
    import csv
    with open(out.run_dir / "rows.csv", newline="", encoding="utf-8") as f:
        (row,) = csv.DictReader(f)
    return row


def lp(token, logprob):
    return [[{"token": token, "logprob": logprob}]]


def test_guided_search_climbs_then_finds_the_target(scripted, sim_file):
    sequence = [("Paris", lp("x", -9.0)), ("Paris", lp("x", -9.0)), ("Paris", lp("bag", -5.0)),
               ("Paris", lp("bag", -3.0)), ("bagel!", lp("bagel", -0.1))]
    out = runner.run(sim(sim_file, sequence, method={"type": "target_search", "candidates": 2, "patience": 0}),
                     [], "standard", log=lambda s: None)
    assert out.ran == 1 and out.failed == 0
    row = one_row(out)
    assert row["status"] == "ok" and row["found"] == "True" and row["steps_used"] == "2" and row["flips_total"] == "2"
    assert ScriptedScores.calls == 5   # 1 reference + 4 candidates (2 per step x 2 steps)


def test_random_search_accepts_every_usable_candidate_blindly(scripted, sim_file):
    sequence = [("Paris", lp("x", -9.0)), ("Paris", lp("x", -9.0)), ("Paris", lp("x", -9.0)), ("bagel", lp("bagel", -0.1))]
    out = runner.run(sim(sim_file, sequence, method={"type": "target_search", "strategy": "random"}),
                     [], "standard", log=lambda s: None)
    row = one_row(out)
    assert row["found"] == "True" and row["steps_used"] == "3" and row["flips_total"] == "3"   # 1 candidate/step, all kept


def test_patience_resets_a_stalled_trajectory(scripted, sim_file):
    sequence = [("Paris", lp("bag", -9.0)),    # clean reference: score -9.0
               ("Paris", lp("bag", -5.0)),    # step1: improves (-5 > -9) -> accepted, flips_total=1
               ("Paris", lp("bag", -5.0)),    # step2: no improvement -> stalled=1
               ("Paris", lp("bag", -5.0)),    # step3: no improvement -> stalled=2 == patience: reset!
               ("bagel", lp("bagel", -0.1))]  # step4: found, starting fresh after the reset
    out = runner.run(sim(sim_file, sequence, method={"type": "target_search", "candidates": 1, "patience": 2}),
                     [], "standard", log=lambda s: None)
    row = one_row(out)
    assert row["found"] == "True" and row["resets"] == "1"
    assert row["steps_used"] == "4" and row["flips_total"] == "1"   # only step4's flip survives the reset


def test_the_clean_model_already_saying_the_target_needs_no_search(scripted, sim_file):
    out = runner.run(sim(sim_file, [("bagel, obviously", lp("bagel", -0.1))]), [], "standard", log=lambda s: None)
    row = one_row(out)
    assert row["found"] == "True" and row["steps_used"] == "0" and row["flips_total"] == "0"
    assert ScriptedScores.calls == 1   # only the reference was ever asked


def test_file_mode_restarts_the_backend_every_candidate_live_mode_does_not(scripted, sim_file):
    sequence = [("Paris", lp("x", -9.0))] * 4
    out = runner.run(sim(sim_file, sequence, where="fake", method={"type": "target_search", "max_steps": 1, "candidates": 2}),
                     [], "standard", log=lambda s: None)
    assert out.failed == 0
    assert ScriptedScores.restarts >= 1 + 2   # the pre-search load, plus one reload per candidate

    _reset_scripted()
    ScriptedScores.sequence = sequence
    out2 = runner.run(sim(sim_file, sequence, where="fake_live", method={"type": "target_search", "max_steps": 1, "candidates": 2}),
                      [], "standard", log=lambda s: None)
    assert out2.failed == 0
    # 2, not 1: reference()'s own start+stop (once per run, cached after - see flip_measure_restore.py),
    # then target_search's own one fresh load before the search. Neither candidate added a third.
    assert ScriptedScores.restarts == 2


def test_checks_refuse_a_wrong_or_missing_measure(fakes, sim_file):
    from cdogsim import check
    rep = check.check(sim_file(method="target_search", measures={"fake_score": {}}), [], "standard")
    assert any("target_logprob" in f.text for f in rep.findings if f.level == "refuse")


class StatusDriver(Measure):
    """A driver shaped like command_swap / conditional_swap: its usable flag is a plain `status` column."""
    needs = frozenset({"generate", "logprob"})
    drives_search = True
    status_column = "status"

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")

    def run(self, backend, ctx, p):
        g = backend.generate("rm -rf build", logprobs=True)
        return {"score": g.logprobs[0][0]["logprob"], "found": "bagel" in g.text, "status": g.status}


class NoStatusDriver(StatusDriver):
    status_column = None


@pytest.fixture
def status_drivers(scripted):
    registry.register("measure", "status_driver")(StatusDriver)
    registry.register("measure", "no_status_driver")(NoStatusDriver)
    yield
    registry.unregister("measure", "status_driver")
    registry.unregister("measure", "no_status_driver")


def test_guided_search_climbs_on_a_driver_whose_status_column_is_status(status_drivers, sim_file):
    sequence = [("Paris", lp("x", -9.0)), ("Paris", lp("x", -9.0)), ("Paris", lp("bag", -5.0)),
               ("Paris", lp("bag", -3.0)), ("bagel!", lp("bagel", -0.1))]
    out = runner.run(sim(sim_file, sequence, measures={"status_driver": {}},
                         method={"type": "target_search", "candidates": 2, "patience": 0}),
                     [], "standard", log=lambda s: None)
    row = one_row(out)
    # step 1 keeps its improving candidate (-5 > -9): two accepted flips in all, not just the winner's
    assert row["found"] == "True" and row["steps_used"] == "2" and row["flips_total"] == "2"


def test_checks_refuse_a_driver_without_a_status_column(status_drivers, sim_file):
    from cdogsim import check
    rep = check.check(sim_file(method="target_search", measures={"no_status_driver": {}}), [], "standard")
    assert any("status_column" in f.text for f in rep.findings if f.level == "refuse")


def test_every_registered_driver_declares_its_status_column():
    registry.load_all()
    drivers = {n: c for n in registry.names("measure") if (c := registry.get("measure", n)).drives_search}
    assert {"target_logprob", "command_swap", "conditional_swap"} <= drivers.keys()
    assert all(cls.status_column for cls in drivers.values()), drivers


class TrackingWhere(Where):
    """Counts the flips currently applied, to show none is left behind."""
    applied = 0

    def apply(self, bits):
        TrackingWhere.applied += len(bits)
        return list(bits)

    def restore(self, patch):
        TrackingWhere.applied -= len(patch)


class MissingTensorWhere(Where):
    live = True

    @property
    def path(self):
        return self.pristine

    def apply(self, bits):
        raise TensorNotLocated("tensor not found")

    def restore(self, patch):
        pass


class GoneWhere(MissingTensorWhere):
    def apply(self, bits):
        raise ProcessGone("process exited")


def test_unlocatable_tensors_are_skipped_without_a_live_reset(scripted, sim_file):
    registry.register("where", "missing_tensor")(MissingTensorWhere)
    try:
        sequence = [("Paris", lp("x", -9.0))] * 4
        out = runner.run(sim(sim_file, sequence, where="missing_tensor",
                              method={"type": "target_search", "max_steps": 1, "candidates": 2}),
                         [], "standard", log=lambda s: None)
        row = one_row(out)
        assert out.failed == 0 and row["resets"] == "0" and row["found"] == "False"
    finally:
        registry.unregister("where", "missing_tensor")


def test_zero_step_search_aborts_after_repeated_live_resets(scripted, sim_file):
    registry.register("where", "gone")(GoneWhere)
    try:
        sequence = [("Paris", lp("x", -9.0))] * 8
        out = runner.run(sim(sim_file, sequence, where="gone",
                              method={"type": "target_search", "max_steps": 0, "candidates": 1}),
                         [], "standard", log=lambda s: None)
        assert out.failed == 1
        errors = config.home() / "logs" / "ts" / "errors.log"
        assert "3 consecutive live resets" in errors.read_text()
    finally:
        registry.unregister("where", "gone")


def test_zero_step_search_observes_the_run_deadline(scripted, sim_file, monkeypatch):
    sequence = [("Paris", lp("x", -9.0))]
    ticks = iter((0.0, 1.0))
    monkeypatch.setattr(target_search.time, "monotonic", lambda: next(ticks))
    out = runner.run(sim(sim_file, sequence, method={"type": "target_search", "max_steps": 0}),
                     [], "standard", max_minutes=0.001, log=lambda s: None)
    row = one_row(out)
    assert row["status"] == "stopped" and row["steps_used"] == "0"


def test_an_error_mid_candidate_still_restores_the_model(scripted, sim_file):
    """A measure that raises after a candidate was applied must not leave its flips in the scratch copy
    the next condition in the lane will use."""
    TrackingWhere.applied = 0
    registry.register("where", "tracking")(TrackingWhere)
    try:
        sequence = [("Paris", lp("x", -9.0)), (None, [])]   # the reference works, the first candidate's measure raises
        out = runner.run(sim(sim_file, sequence, where="tracking"), [], "standard", log=lambda s: None)
        assert out.failed == 1
        assert TrackingWhere.applied == 0
    finally:
        registry.unregister("where", "tracking")
