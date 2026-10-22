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

    def start(self, gguf):
        self.model = gguf

    def pid(self):
        return 4242


class CountingMeasure(Measure):
    """`n_live` = how many bits this phase was called with - 0 for before/restored, >0 for after."""
    def run(self, backend, ctx, p):
        return {"n_live": len(ctx.bits)}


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
    registry.register("where", "crashy")(CrashyWhere)
    registry.register("backend", "fake_live_backend")(FakeLiveBackend)
    real = config.load_backends
    monkeypatch.setattr(config, "load_backends", lambda: {**real(), "fake_live_backend": real()["llamacpp"]})
    CrashyWhere.crash_on = None
    yield
    registry.unregister("measure", "counting")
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
    assert row["n_flips"] == "2"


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
