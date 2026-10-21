"""The shipped simulation files (03 §6, §10 item 9): every one resolves and passes `check`; with the real 1.5B model
fetched, the v1 files give v1's plans flip for flip."""
from collections import Counter

import pandas as pd
import pytest

from cdogsim import check, config, simulation, sweep
from cdogsim.backends import llamacpp
from cdogsim.gguf import GGUFMap

FILES = sorted(simulation.SIMULATIONS.glob("*.yaml"))
V1_PLANS = config.REPO_DIR / "archive" / "sim-v1" / "exp1_sensitivity" / "results"


def test_the_planned_files_are_there():
    assert {f.stem for f in FILES} >= {"random_vs_targeted", "deep_probe", "noise_floor", "determinism",
                                       "q4k_field_sensitivity", "q4k_headline", "dmin_b13_by_role", "hellaswag_panel", "smoke",
                                       "v1_smoke_flip"}


@pytest.mark.parametrize("path", FILES, ids=[f.stem for f in FILES])
def test_shipped_simulation_passes_check(home, path):
    """In an empty work folder: grid files pass; sampled files need the model (and HellaSwag's RAM rule assumes
    a 250k vocabulary until it is fetched), and say so."""
    rep = check.check(path, [], "standard")
    refusals = [f.text for f in rep.findings if f.level == "refuse"]
    r = simulation.load(path)
    if r.sim.sweep.design == "grid":
        assert rep.ok, refusals
        assert rep.rows and all(r.for_condition(row) for row in rep.rows)
    else:
        assert all("fetch the model first" in t or "vocabulary assumed" in t or
                   t.startswith("hellaswag: dataset hellaswag is not fetched") for t in refusals), refusals


def test_random_vs_targeted_has_cdogs_rounds(home):
    rows = sweep.expand(simulation.load(simulation.find("random_vs_targeted")))
    assert len(rows) == 10 * (5 + 3 + 3 + 1)
    first = [row["sample_key"] for row in rows[:12]]
    assert first[0] == "arm=random,num_flips=8#00" and first[-1] == "baseline#001"
    assert Counter(row["arm"] for row in rows if not row["baseline"]) == {"random": 50, "targeted": 30, "float_exponent": 30}


def fetched(model):
    cfg = config.load_backends()["llamacpp"]
    return config.model_path(model).exists() and llamacpp.binary(cfg, "llama-tokenize").exists()


def plan_of(name):
    r = simulation.load(simulation.find(name))
    gmap = GGUFMap.load(config.model_path(r.sim.model))
    return r, sweep.expand(r, gmap, sweep.seen_rows(r, gmap))


@pytest.mark.skipif(not fetched("qwen2.5-1.5b-q4km"), reason="needs the 1.5B model and llama.cpp fetched")
@pytest.mark.parametrize("name, v1", [("q4k_field_sensitivity", "plan_standard.csv"), ("q4k_headline", "plan_headline.csv")])
def test_v1_files_give_v1s_plans(name, v1):
    _, rows = plan_of(name)
    theirs = pd.read_csv(V1_PLANS / v1)
    assert [row["sample_key"] for row in rows] == list(theirs.sample_key)
    assert [(row["abs_offset"], row["bit_in_byte"]) for row in rows] == list(zip(theirs.abs_offset, theirs.bit_in_byte))


@pytest.mark.skipif(not fetched("qwen2.5-1.5b-q4km"), reason="needs the 1.5B model and llama.cpp fetched")
def test_noise_floor_and_role_deals():
    _, rows = plan_of("noise_floor")
    main = [row for row in rows if not row["condition"].endswith("|control")]
    per_layer = Counter(row["layer"] for row in main)
    assert sorted(per_layer) == [*range(0, 28, 2), 27] and set(per_layer.values()) == {3}
    assert all(row["role"] == "ffn_up" for row in main)
    controls = [row for row in rows if row["condition"].endswith("|control")]
    assert len(controls) == 3 and {row["location"] for row in controls} == {"emb_unseen"}
    _, rows = plan_of("dmin_b13_by_role")
    per_role = Counter((row["attack.field"], row["location"]) for row in rows)
    assert len({n for n in per_role.values()}) == 1   # every role gets the same share in both cells
