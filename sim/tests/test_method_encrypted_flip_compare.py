from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from cdogsim import config, registry, runner
from cdogsim.backends.base import Backend
from cdogsim.blocks import Attack, BitSpec, Measure, NoParams
from conftest import TINY


class CountingAttack(Attack):
    class Params(BaseModel):
        model_config = {"extra": "forbid"}
        num_flips: int = 1
        cancel_duplicates: bool = False

    calls = 0

    def choose(self, gmap, p, n, rng):
        type(self).calls += 1
        tensor = gmap.select(None, exercised_only=True)[0]
        selected = BitSpec(tensor.name, tensor.data_offset + 3, 2, role=tensor.role)
        if p.cancel_duplicates:
            return [selected] * n
        return [
            BitSpec(tensor.name, tensor.data_offset + 3 + index, 2, role=tensor.role)
            for index in range(n)
        ]


class TrackingBackend(Backend):
    capabilities = frozenset()
    Params = config.Llamacpp
    starts: list[Path] = []
    stop_states: list[tuple[object, int]] = []
    initial_threads: int | None = None

    def __init__(self, cfg, threads, log_dir, worker=0):
        super().__init__(cfg, threads, log_dir, worker)
        type(self).initial_threads = threads

    def start(self, gguf):
        self.model = Path(gguf)
        type(self).starts.append(self.model)

    def stop(self):
        type(self).stop_states.append((self.cfg, self.threads))
        self.model = None


class ObservingMeasure(Measure):
    Params = NoParams
    seen: list[tuple[str, bool, Path | None]] = []
    fail_suffix: str | None = None

    def run(self, backend, ctx, p):
        sample_key = ctx.condition["sample_key"]
        clean_exists = ctx.clean is not None
        model = backend.model
        type(self).seen.append((sample_key, clean_exists, model))
        if type(self).fail_suffix and sample_key.endswith(type(self).fail_suffix):
            raise RuntimeError("scripted measure failure")
        return {"probe": sample_key}


@pytest.fixture
def encrypted_fakes(fakes, monkeypatch):
    registry.register("attack", "counting_encrypted")(CountingAttack)
    registry.register("measure", "observing_encrypted")(ObservingMeasure)
    registry.register("backend", "tracking_encrypted")(TrackingBackend)
    real = config.load_backends
    monkeypatch.setattr(
        config,
        "load_backends",
        lambda: {**real(), "tracking_encrypted": real()["llamacpp"]},
    )
    CountingAttack.calls = 0
    TrackingBackend.starts = []
    TrackingBackend.stop_states = []
    TrackingBackend.initial_threads = None
    ObservingMeasure.seen = []
    ObservingMeasure.fail_suffix = None
    yield
    registry.unregister("attack", "counting_encrypted")
    registry.unregister("measure", "observing_encrypted")
    registry.unregister("backend", "tracking_encrypted")


def simulation(sim_file, **overrides):
    sweep = overrides.pop("sweep", {"attack.num_flips": [1], "seeds": 1})
    return sim_file(
        "encrypted_test",
        **{
            "backend": "tracking_encrypted",
            "method": "encrypted_flip_compare",
            "attack": {"type": "counting_encrypted", "where": "file"},
            "measures": {"observing_encrypted": {}},
            "sweep": sweep,
            **overrides,
        },
    )


def run_rows(out):
    with (out.run_dir / "rows.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_zero_flips_measure_both_modes_once_and_write_one_row(encrypted_fakes, sim_file, home):
    out = runner.run(
        simulation(sim_file, sweep={"attack.num_flips": [0], "seeds": 1}),
        [],
        "standard",
        log=lambda _: None,
    )

    [row] = run_rows(out)
    pristine = config.model_path(TINY)
    assert out.ran == 1 and out.failed == 0
    assert row["status"] == "ok"
    assert row["n_flips"] == "0" and row["net_ciphertext_bits"] == "0"
    for mode in ("gcm", "ctr"):
        assert row[f"{mode}_decrypt_status"] == "ok"
        assert row[f"{mode}_changed_bytes"] == "0"
        assert row[f"{mode}_changed_bits"] == "0"
        assert row[f"{mode}_plaintext_sha256"]
        assert row[f"{mode}_measure_status"] == "completed"
        assert row[f"{mode}_probe"] == f"{row['sample_key']}::{mode}"
    assert CountingAttack.calls == 1
    assert [entry[0] for entry in ObservingMeasure.seen] == [
        "clean",
        f"{row['sample_key']}::gcm",
        f"{row['sample_key']}::ctr",
    ]
    assert all(entry[1] for entry in ObservingMeasure.seen[1:])
    assert TrackingBackend.starts[0] == pristine
    assert all(path != pristine and not path.exists() for path in TrackingBackend.starts[1:])
    assert not list((home / "runs").rglob("encrypted-*"))


def test_gcm_rejects_flipped_ciphertext_and_ctr_is_measured_after_decryption(
    encrypted_fakes, sim_file, home
):
    out = runner.run(simulation(sim_file), [], "standard", log=lambda _: None)

    [row] = run_rows(out)
    pristine = config.model_path(TINY)
    assert out.failed == 0 and row["status"] == "ok"
    assert row["gcm_decrypt_status"] == "auth_failed"
    assert row["gcm_changed_bytes"] == "" and row["gcm_changed_bits"] == ""
    assert row["gcm_measure_status"] == "skipped_auth_failed"
    assert row["ctr_decrypt_status"] == "ok"
    assert row["ctr_changed_bytes"] == "1" and row["ctr_changed_bits"] == "1"
    assert row["ctr_measure_status"] == "completed"
    assert [entry[0] for entry in ObservingMeasure.seen] == [
        "clean",
        f"{row['sample_key']}::ctr",
    ]
    assert TrackingBackend.starts[0] == pristine
    assert len(TrackingBackend.starts) == 2
    assert TrackingBackend.starts[1] != pristine
    assert not TrackingBackend.starts[1].exists()
    assert not list((home / "runs").rglob("encrypted-*"))

    manifest_path = out.run_dir / "manifests" / f"{row['sample_key']}.jsonl.gz"
    with gzip.open(manifest_path, "rt", encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    assert {record["mode"] for record in records} == {"gcm", "ctr"}
    assert all(record["old_byte"] is not None and record["new_byte"] is not None for record in records)


def test_duplicate_cancelling_flips_are_verified_as_no_net_change(encrypted_fakes, sim_file):
    out = runner.run(
        simulation(
            sim_file,
            attack={"type": "counting_encrypted", "where": "file", "cancel_duplicates": True},
            sweep={"attack.num_flips": [2], "seeds": 1},
        ),
        [],
        "standard",
        log=lambda _: None,
    )

    [row] = run_rows(out)
    assert row["n_flips"] == "2" and row["net_ciphertext_bits"] == "0"
    assert row["gcm_decrypt_status"] == row["ctr_decrypt_status"] == "ok"
    assert row["gcm_changed_bits"] == row["ctr_changed_bits"] == "0"
    assert CountingAttack.calls == 1


def test_baseline_skips_attack_and_measurements_receive_clean_reference(encrypted_fakes, sim_file):
    out = runner.run(
        simulation(
            sim_file,
            sweep={
                "attack.num_flips": [1],
                "seeds": 1,
                "baseline_every": "round",
            },
        ),
        [],
        "standard",
        log=lambda _: None,
    )

    rows = run_rows(out)
    assert out.ran == 2 and out.failed == 0
    baseline = next(row for row in rows if row["baseline"] == "True")
    assert baseline["n_flips"] == "0"
    assert CountingAttack.calls == 1
    assert all(clean for sample_key, clean, _path in ObservingMeasure.seen if sample_key != "clean")
    assert baseline["gcm_probe"] == f"{baseline['sample_key']}::gcm"
    assert baseline["ctr_probe"] == f"{baseline['sample_key']}::ctr"


def test_measure_failure_is_recorded_and_cleans_temps_and_backend(encrypted_fakes, sim_file, home):
    ObservingMeasure.fail_suffix = "::ctr"
    out = runner.run(
        simulation(
            sim_file,
            sweep={
                "attack.num_flips": [0],
                "backend.threads": [7],
                "seeds": 1,
            },
        ),
        [],
        "standard",
        log=lambda _: None,
    )

    [row] = run_rows(out)
    assert out.failed == 1 and row["status"] == "error"
    assert row["error"] == "RuntimeError: scripted measure failure"
    assert not list((home / "runs").rglob("encrypted-*"))
    assert TrackingBackend.stop_states
    assert TrackingBackend.stop_states[-1][1] == TrackingBackend.initial_threads
    assert all(entry[1] for entry in ObservingMeasure.seen[1:])
