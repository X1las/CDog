"""The simulation file: schema, name lookup, parameter validation, --set."""
import pytest
import yaml

from cdogsim import config, simulation
from cdogsim.simulation import SimulationError


def test_resolves_and_fills_defaults(fakes, sim_file):
    r = simulation.load(sim_file())
    d = r.dump()
    assert d["attack"] == {"type": "fake_bits", "where": "fake", "tensors": None, "exercised_only": True, "num_flips": 1}
    assert d["backend"]["type"] == "noop" and d["backend"]["release"] == "b11516"  # backends.yaml merged in
    assert d["measures"] == {"fake_score": {"scale": 1.0}}
    assert d["sweep"]["attack.num_flips"] == [1, 4] and d["sweep"]["seeds"] == 2


def test_problems_are_all_listed_and_name_the_known_blocks(fakes, sim_file):
    path = sim_file(attack={"type": "nope", "where": "fake"}, measures={"fake_score": {"scael": 2}}, model="nomodel")
    with pytest.raises(SimulationError) as e:
        simulation.load(path)
    text = "\n".join(e.value.problems)
    assert "no attack named 'nope'; known: block_field, fake_bits, float_field, random_bits, refusing" in text
    assert "measure fake_score: scael: Extra inputs are not permitted" in text
    assert "model 'nomodel' is not in configs/models.yaml" in text


def test_set_on_a_block_left_out_starts_from_its_default(fakes, sim_file):
    path = sim_file()
    raw = yaml.safe_load(path.read_text())
    del raw["backend"]
    path.write_text(yaml.safe_dump(raw))
    assert simulation.load(path, ["backend.threads=3"]).backend.params.threads == 3   # llamacpp, not a missing type


def test_unknown_top_level_key_is_rejected(fakes, sim_file):
    with pytest.raises(SimulationError, match="sweeps"):
        simulation.load(sim_file(sweeps={}))


def test_sweep_keys_must_be_parameter_paths(fakes, sim_file):
    with pytest.raises(SimulationError, match="not a parameter path"):
        simulation.load(sim_file(sweep={"num_flips": [1, 2]}))
    with pytest.raises(SimulationError, match="non-empty list"):
        simulation.load(sim_file(sweep={"attack.num_flips": 8}))
    with pytest.raises(SimulationError, match="needs `cells`"):
        simulation.load(sim_file(sweep={"design": "sampled"}))
    with pytest.raises(SimulationError, match="no sweep axes"):
        simulation.load(sim_file(sweep={"design": "sampled", "cells": {"field": ["d"]}, "attack.num_flips": [1]}))


def test_set_narrows_a_swept_path_and_sets_any_other(fakes, sim_file):
    r = simulation.load(sim_file(), sets=["attack.num_flips=4", "measures.fake_score.scale=0.5", "backend.n_predict=16",
                                          "method.extra_column=true"])
    assert r.sim.sweep.axes == {"attack.num_flips": [4]}
    assert r.measures[0].params.scale == 0.5
    assert r.backend.params.n_predict == 16
    assert r.method.params.extra_column is True
    with pytest.raises(SimulationError, match="path=value"):
        simulation.load(sim_file(), sets=["attack.num_flips"])


def test_a_condition_applies_its_swept_values(fakes, sim_file):
    r = simulation.load(sim_file())
    assert r.for_condition({"attack.num_flips": 4}).attack.params.num_flips == 4
    assert r.for_condition({"attack.num_flips": None}).attack.params.num_flips == 1  # a baseline row


def test_conditions_resolve_against_the_configs_read_at_load(fakes, sim_file, monkeypatch):
    """An edit of configs/backends.yaml during a run must not reach the conditions after it."""
    r = simulation.load(sim_file())

    def read_again():
        raise AssertionError("configs/ read again")
    monkeypatch.setattr(config, "load_models", read_again)
    monkeypatch.setattr(config, "load_backends", read_again)
    rc = r.for_condition({"attack.num_flips": 4})
    assert rc.attack.params.num_flips == 4 and rc.backend.params == r.backend.params


def test_a_simulation_is_found_by_name(fakes, sim_file, monkeypatch):
    path = sim_file("by_name")
    monkeypatch.setattr(simulation, "SIMULATIONS", path.parent)
    assert simulation.load("by_name").name == "by_name"
    with pytest.raises(SimulationError, match="by_name"):
        simulation.load("missing")


def test_bare_names_and_empty_measure_params(fakes, tmp_path):
    path = tmp_path / "bare.yaml"
    path.write_text(yaml.safe_dump({"description": "x", "model": "tiny-test", "backend": "noop", "method": "fake_method",
                                    "attack": {"type": "fake_bits", "where": "fake"}, "measures": {"fake_score": None}}))
    r = simulation.load(path)
    assert r.measures[0].params.scale == 1.0 and r.sim.sweep.seeds == 1
