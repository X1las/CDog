"""`live_before_after` through the runner, with fake blocks (deterministic, no model needed) - the
measures just report how many flips are currently "live" (via `ctx.bits`), so before/after/restored are
trivially distinguishable without needing a real backend."""
import pytest

from cdogsim import config, registry, runner
from cdogsim.backends.base import Backend
from cdogsim.blocks import Measure, Where
from cdogsim.where.live import ProcessGone
from conftest import TINY


class FakeLiveBackend(Backend):
    """A fake backend that declares `pid` (as `where: live` requires) but is never actually asked to
    generate anything - `CountingMeasure` doesn't need it."""
    capabilities = frozenset({"pid"})
    Params = config.Llamacpp
    pid_value = 4242

    def start(self, gguf):
        self.model = gguf

    def pid(self):
        return type(self).pid_value


class CountingMeasure(Measure):
    """`n_live` = how many bits this phase was called with - 0 for before/restored, >0 for after."""
    calls = 0

    def run(self, backend, ctx, p):
        type(self).calls += 1
        return {"n_live": len(ctx.bits), "clean_is_none": ctx.clean is None}


class PidChangingMeasure(Measure):
    calls = 0

    def run(self, backend, ctx, p):
        type(self).calls += 1
        if backend.prevent_respawn:
            type(backend).pid_value += 1
        return {}


class CrashyWhere(Where):
    """Exercises `live_before_after`'s crash handling: raises on whichever of apply/restore is named."""
    live = True

    @property
    def path(self):
        return self.pristine

    def apply(self, bits):
        if CrashyWhere.crash_on == "apply":
            raise ProcessGone("scripted crash")
        return list(bits)

    def restore(self, patch):
        if CrashyWhere.crash_on == "restore":
            raise ProcessGone("scripted crash")


@pytest.fixture
def live_fakes(fakes, monkeypatch):
    registry.register("measure", "counting")(CountingMeasure)
    registry.register("measure", "pid_changing")(PidChangingMeasure)
    registry.register("where", "crashy")(CrashyWhere)
    registry.register("backend", "fake_live_backend")(FakeLiveBackend)
    real = config.load_backends
    monkeypatch.setattr(config, "load_backends", lambda: {**real(), "fake_live_backend": real()["llamacpp"]})
    CrashyWhere.crash_on = None
    FakeLiveBackend.pid_value = 4242
    CountingMeasure.calls = 0
    PidChangingMeasure.calls = 0
    yield
    registry.unregister("measure", "counting")
    registry.unregister("measure", "pid_changing")
    registry.unregister("where", "crashy")
    registry.unregister("backend", "fake_live_backend")


def sim(sim_file, *, where="fake_live", **over):
    base = {"model": TINY, "backend": "fake_live_backend", "method": "live_before_after",
            "attack": {"type": "fake_bits", "where": where, "num_flips": 2},
            "measures": {"counting": {}}, "sweep": {"seeds": 1}}
    return sim_file("lba", **{**base, **over})


def one_row(out):
    import csv
    with open(out.run_dir / "rows.csv", newline="", encoding="utf-8") as f:
        (row,) = csv.DictReader(f)
    return row


def test_before_after_restored_are_measured_in_order(live_fakes, sim_file):
    out = runner.run(sim(sim_file), [], "standard", log=lambda s: None)
    assert out.ran == 1 and out.failed == 0
    row = one_row(out)
    assert row["status"] == "ok" and row["crashed"] == "False"
    assert row["before_n_live"] == "0" and row["after_n_live"] == "2" and row["restored_n_live"] == "0"
    assert row["before_clean_is_none"] == row["after_clean_is_none"] == row["restored_clean_is_none"] == "False"
    assert row["n_flips"] == "2"
    assert (out.run_dir / "reference.json").exists()


def test_refuses_without_where_live(live_fakes, sim_file):
    from cdogsim import check
    rep = check.check(sim(sim_file, where="fake"), [], "standard")
    assert any("needs attack.where: live" in f.text for f in rep.findings if f.level == "refuse")


def test_a_crash_applying_the_flip_skips_after_and_restored(live_fakes, sim_file):
    CrashyWhere.crash_on = "apply"
    out = runner.run(sim(sim_file, where="crashy"), [], "standard", log=lambda s: None)
    row = one_row(out)
    assert row["crashed"] == "True" and row["before_n_live"] == "0"
    assert "after_n_live" not in row or row["after_n_live"] == ""


def test_a_crash_restoring_is_still_recorded_as_crashed(live_fakes, sim_file):
    CrashyWhere.crash_on = "restore"
    out = runner.run(sim(sim_file, where="crashy"), [], "standard", log=lambda s: None)
    row = one_row(out)
    assert row["crashed"] == "True" and row["after_n_live"] == "2"
    assert "restored_n_live" not in row or row["restored_n_live"] == ""


def test_a_respawn_between_measures_stops_the_live_phase(live_fakes, sim_file):
    measures = {"pid_changing": {}, "counting": {}}
    out = runner.run(sim(sim_file, measures=measures), [], "standard", log=lambda s: None)
    row = one_row(out)
    assert row["crashed"] == "True"
    assert "after_n_live" not in row
    assert PidChangingMeasure.calls == 3   # clean reference, before, then the first after measure only
    assert CountingMeasure.calls == 2
