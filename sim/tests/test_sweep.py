"""The grid sweep and plan.csv; the sampled plan (sim v1's balanced design)."""
from collections import Counter

import pytest

from cdogsim import config, simulation, sweep
from cdogsim.gguf import GGUFMap


def test_grid_is_seed_major_with_stable_keys(fakes, sim_file):
    r = simulation.load(sim_file(sweep={"attack.num_flips": [1, 4], "measures.fake_score.scale": [1, 2], "seeds": 2}))
    rows = sweep.expand(r)
    assert len(rows) == 8
    assert [row["seed"] for row in rows] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert rows[0]["sample_key"] == "num_flips=1,scale=1#00" and rows[-1]["sample_key"] == "num_flips=4,scale=2#01"
    assert len({row["sample_key"] for row in rows}) == 8
    assert rows[1]["attack.num_flips"] == 1 and rows[1]["measures.fake_score.scale"] == 2


def test_baseline_rows_are_interleaved(fakes, sim_file):
    r = simulation.load(sim_file(sweep={"attack.num_flips": [1, 4], "seeds": 2, "baseline_every": 2}))
    keys = [row["sample_key"] for row in sweep.expand(r)]
    assert keys == ["num_flips=1#00", "num_flips=4#00", "baseline#001", "num_flips=1#01", "num_flips=4#01", "baseline#002"]


def test_an_arm_can_run_fewer_seeds_with_the_keys_it_would_have_had(fakes, sim_file):
    arms = {"main": {"measures.fake_score.scale": 1}, "few": {"measures.fake_score.scale": 2, "seeds": 1}}
    r = simulation.load(sim_file(sweep={"attack.num_flips": [1, 4], "seeds": 3, "arms": arms}))
    keys = [row["sample_key"] for row in sweep.expand(r)]
    assert Counter(k.split(",")[0] for k in keys) == {"arm=main": 6, "arm=few": 2}
    assert keys[:4] == ["arm=main,num_flips=1#00", "arm=main,num_flips=4#00", "arm=few,num_flips=1#00", "arm=few,num_flips=4#00"]
    assert "seeds" not in sweep.columns(r)                         # not a parameter path: no plan column


@pytest.mark.parametrize("arm, extra, msg", [
    ({"attack.num_flips": 1, "seeds": 5}, {}, "seeds must be a whole number from 1 to sweep.seeds"),
    ({"attack.num_flips": 1, "seeds": 1}, {"baseline_every": "round"}, "rounds of different sizes"),
])
def test_an_arms_seeds_must_fit_the_sweep(fakes, sim_file, arm, extra, msg):
    with pytest.raises(simulation.SimulationError, match=msg):
        simulation.load(sim_file(sweep={"seeds": 2, "arms": {"a": arm}, **extra}))


def test_where_takes_parameters_and_config_yaml_keeps_a_bare_name(fakes, sim_file):
    r = simulation.load(sim_file(attack={"type": "random_bits", "where": {"type": "stored", "codec": "aes_xts"}}))
    assert (r.where.name, r.where.params.codec) == ("stored", "aes_xts")
    assert r.dump()["attack"]["where"] == {"type": "stored", "codec": "aes_xts"}
    assert simulation.load(sim_file()).dump()["attack"]["where"] == "fake"
    with pytest.raises(simulation.SimulationError, match="attack.where: where stored: codec"):
        simulation.load(sim_file(attack={"type": "random_bits", "where": {"type": "stored", "codec": "rot13"}}))


def test_no_axes_is_one_condition_per_seed(fakes, sim_file):
    rows = sweep.expand(simulation.load(sim_file(sweep={"seeds": 3})))
    assert [row["sample_key"] for row in rows] == ["all#00", "all#01", "all#02"]


def test_condition_key_uses_full_paths_only_when_names_clash():
    assert sweep.condition_key({"attack.bit": 1, "method.bit": 2}) == "attack.bit=1,method.bit=2"
    assert sweep.condition_key({"attack.fields": ["d", "dmin"]}) == 'fields=["d", "dmin"]'


def test_draws_depend_only_on_seed_and_key(fakes, sim_file):
    r = simulation.load(sim_file())
    row = sweep.expand(r)[0]
    assert sweep.rng(r, row).random() == sweep.rng(r, dict(row)).random()
    assert sweep.rng(r, row).random() != sweep.rng(r, sweep.expand(r)[1]).random()


def test_safe_name_is_storable_on_windows():
    name = sweep.safe_name('tensors=blk\\.1[0-9]|x:y*?"<>#03')
    assert not set(name) & set('\\/:*?"<>|')


ARMS = {"random": {"attack.num_flips": [1, 8]},
        "targeted": {"attack.type": "block_field", "attack.field": "d", "attack.bit": 14, "attack.num_flips": [2]}}


def test_arms_run_side_by_side_each_round(fakes, sim_file):
    r = simulation.load(sim_file(sweep={"arms": ARMS, "seeds": 2, "baseline_every": "round"}))
    rows = sweep.expand(r)
    assert [row["sample_key"] for row in rows] == [
        "arm=random,num_flips=1#00", "arm=random,num_flips=8#00", "arm=targeted,num_flips=2#00", "baseline#001",
        "arm=random,num_flips=1#01", "arm=random,num_flips=8#01", "arm=targeted,num_flips=2#01", "baseline#002"]
    assert sweep.columns(r) == sweep.FIXED + ["arm", "attack.num_flips", "attack.type", "attack.field", "attack.bit"]
    targeted = rows[2]
    assert targeted["arm"] == "targeted" and targeted["attack.bit"] == 14 and rows[0].get("attack.type") is None
    rc = r.for_condition(targeted)                      # the arm's fixed values switch the attack
    assert rc.attack.name == "block_field" and rc.attack.params.bit == 14 and rc.attack.params.num_flips == 2
    assert r.for_condition(rows[1]).attack.name == "fake_bits"
    assert r.for_condition(rows[3]).attack.params.num_flips == 1   # a baseline keeps the file's values


def test_set_narrows_inside_arms_and_picks_arms(fakes, sim_file):
    path = sim_file(sweep={"arms": ARMS})
    keys = lambda sets: [row["sample_key"] for row in sweep.expand(simulation.load(path, sets))]
    assert keys(["attack.num_flips=8"]) == ["arm=random,num_flips=8#00", "arm=targeted,num_flips=8#00"]
    assert keys(["arm=targeted"]) == ["arm=targeted,num_flips=2#00"]
    assert keys(["arm=[random]", "attack.num_flips=1"]) == ["arm=random,num_flips=1#00"]
    with pytest.raises(simulation.SimulationError, match="no arm nope"):
        simulation.load(path, ["arm=nope"])


@pytest.mark.parametrize("over, msg", [
    ({"arms": {"a b": {"attack.num_flips": [1]}}}, "letters, digits"),
    ({"arms": {"a": {"num_flips": [1]}}}, "not a parameter path"),
    ({"arms": {"a": {"attack.num_flips": [1]}}, "attack.num_flips": [2]}, "already swept for every arm"),
    ({"arms": {"a": {"attack.num_flips": []}}}, "empty list"),
    ({"design": "sampled", "cells": {"field": ["d"]}, "arms": {"a": {"attack.bit": [1]}}}, "no sweep axes or arms"),
    ({"design": "sampled", "cells": {"field": ["d"]}, "baseline_every": "round"}, "needs `design: grid`"),
    ({"design": "sampled", "cells": {"field": ["d"]}, "strata": "depth"}, "use one of location, role, layer"),
])
def test_bad_sweeps_are_refused(fakes, sim_file, over, msg):
    with pytest.raises(simulation.SimulationError, match=msg):
        simulation.load(sim_file(sweep=over))


def test_plan_csv_round_trip(fakes, sim_file, tmp_path):
    r = simulation.load(sim_file(sweep={"attack.num_flips": [1], "seeds": 1, "baseline_every": 1}))
    sweep.write(sweep.expand(r), sweep.columns(r), tmp_path / "plan.csv")
    assert (tmp_path / "plan.csv").read_text().splitlines() == [
        "sample_key,condition,seed,baseline,attack.num_flips", "num_flips=1#00,num_flips=1,0,False,1",
        "baseline#001,baseline,1,True,"]


# ---- sampled (v1's balanced plan) ---------------------------------------------------------------

def sampled(sim_file, *, k=12, seed=5, strata="location", cells=None, controls=None, locations=None):
    over = {"design": "sampled", "cells": cells or {"field": ["d", "dmin"], "bit": "all"},
            "k": k, "seed": seed, "strata": strata}
    if controls is not None:
        over["controls"] = controls
    if locations is not None:
        over["locations"] = locations
    r = simulation.load(sim_file(model="tiny-q4k", attack={"type": "block_field", "where": "file", "qtype": "Q4_K"},
                                 sweep=over))
    return r, GGUFMap.load(config.model_path("tiny-q4k"))


def test_sampled_draws_are_prefix_stable(fakes, sim_file):
    r10, g = sampled(sim_file, k=6)
    r20, _ = sampled(sim_file, k=18)
    a = {row["sample_key"]: row["abs_offset"] for row in sweep.expand(r10, g)}
    b = {row["sample_key"]: row["abs_offset"] for row in sweep.expand(r20, g)}
    assert a and set(a) < set(b)                       # raising k only adds keys
    assert all(b[k] == v for k, v in a.items())        # shared keys draw the same bit


def test_sampled_order_does_not_depend_on_k(fakes, sim_file):
    r6, g = sampled(sim_file, k=6)
    r18, _ = sampled(sim_file, k=18)
    small = [row["sample_key"] for row in sweep.expand(r6, g)]
    big = [row["sample_key"] for row in sweep.expand(r18, g) if row["sample_key"] in set(small)]
    assert small == big                                # a key's relative position is fixed


def test_sampled_balanced_deal_is_even_per_cell(fakes, sim_file):
    r, g = sampled(sim_file, k=12)                      # 6 attn/ffn buckets, no emb (seen_rows=None)
    rows = sweep.expand(r, g)
    locs = {row["location"] for row in rows}
    assert locs == {"attn_early", "attn_mid", "attn_late", "ffn_early", "ffn_mid", "ffn_late"}
    for cell in {row["condition"] for row in rows}:
        per = Counter(row["location"] for row in rows if row["condition"] == cell)
        assert max(per.values()) - min(per.values()) <= 1 and sum(per.values()) == 12


def test_sampled_controls_land_in_the_control_bucket(fakes, sim_file):
    r, g = sampled(sim_file, controls={"bucket": "emb_unseen", "cells": ["d.b14", "dmin.b14"], "k": 4})
    rows = sweep.expand(r, g, seen_rows={0, 1, 2, 3})   # rows 4..7 are emb_unseen
    controls = [row for row in rows if row["condition"].endswith("|control")]
    assert len(controls) == 8 and all(row["location"] == "emb_unseen" for row in controls)
    assert all(g[row["attack.tensor"]].role == "token_embd" for row in controls)


def test_sampled_keys_spell_fields_as_v1(fakes, sim_file):
    """Cell keys seed the draws and the run order, so they keep v1's sc/m/qs: with them, the sampler
    reproduces v1's plan_standard.csv and plan_headline.csv flip for flip (checked on the 1.5B model)."""
    r, g = sampled(sim_file, k=2, cells={"field": ["scales", "mins", "quants"], "bit": [3]},
                   controls={"bucket": "emb_unseen", "cells": ["sc.b5", "scales.b4"], "k": 1})
    rows = sweep.expand(r, g, seen_rows={0, 1, 2, 3})
    assert {row["condition"] for row in rows} == {"sc.b03", "m.b03", "qs.b03", "sc.b05|control", "sc.b04|control"}
    assert {row["attack.field"] for row in rows} == {"scales", "mins", "quants"}   # the params keep the public names


def test_sampled_strata_role_deals_over_roles(fakes, sim_file):
    r, g = sampled(sim_file, strata="role")
    locs = {row["location"] for row in sweep.expand(r, g)}
    assert locs == {"attn_q", "ffn_up"}                # the Q4_K weight roles in the fixture


def test_sampled_strata_layer_deals_over_layers(fakes, sim_file):
    """noise_floor.yaml: one bucket per layer, so k = 3 x layers gives exactly 3 blocks per layer (v1 EXP-0)."""
    r, g = sampled(sim_file, strata="layer", k=9, cells={"field": ["d"], "bit": [0]}, locations=["L00", "L01", "L02"])
    rows = sweep.expand(r, g)
    assert Counter(row["location"] for row in rows) == {"L00": 3, "L01": 3, "L02": 3}
    assert all(int(row["location"][1:]) == row["layer"] for row in rows)


def test_sampled_row_params_match_the_offset_maths(fakes, sim_file):
    from cdogsim.gguf import offsets
    r, g = sampled(sim_file, k=6)
    row = sweep.expand(r, g)[0]
    assert sweep.columns(r)[:4] == ["sample_key", "condition", "seed", "baseline"]
    assert "attack.field" in sweep.columns(r) and "direction" in sweep.columns(r)
    rc = r.for_condition(row)                           # the coords become block_field's params
    bits = rc.attack.cls().choose(g, rc.attack.params, 1, sweep.rng(r, row))
    assert len(bits) == 1 and bits[0].byte_offset == row["abs_offset"] and bits[0].bit_in_byte == row["bit_in_byte"]
    assert r.dump()["sweep"]["cells"] == {"field": ["d", "dmin"], "bit": "all"}   # config.yaml serialises


def test_sampled_refuses_a_named_location_it_cant_sample(fakes, sim_file):
    """emb_seen needs the eval text's tokens; without them it used to vanish from the plan without a word."""
    r, g = sampled(sim_file, locations=["attn_early", "emb_seen"])
    with pytest.raises(sweep.SweepError, match="no Q4_K blocks to sample in emb_seen; emb_seen/emb_unseen need"):
        sweep.expand(r, g, seen_rows=None)
    assert {row["location"] for row in sweep.expand(r, g, seen_rows={0, 1})} == {"attn_early", "emb_seen"}


def test_sampled_refuses_a_control_bucket_it_cant_sample(fakes, sim_file):
    r, g = sampled(sim_file, controls={"bucket": "emb_unseen", "cells": ["d.b14"], "k": 2})
    with pytest.raises(sweep.SweepError, match="no Q4_K blocks to sample in emb_unseen"):
        sweep.expand(r, g, seen_rows=None)


@pytest.mark.parametrize("cells, controls, msg", [
    ({"field": ["d"], "bit": [16]}, None, "Q4_K d has bits 0..15, not 16"),
    ({"field": ["scales"], "bit": [6]}, None, "Q4_K scales has bits 0..5, not 6"),
    ({"field": ["d"], "bit": [14]}, {"bucket": "emb_unseen", "cells": ["sc.b6"], "k": 1}, "Q4_K scales has bits 0..5, not 6"),
    ({"field": ["d"], "bit": [14]}, {"bucket": "emb_unseen", "cells": ["d.14"], "k": 1}, "write it as field.bNN"),
])
def test_sampled_refuses_bits_outside_the_field(fakes, sim_file, cells, controls, msg):
    """These used to escape `check` as an AssertionError or a ValueError: a traceback instead of a refusal."""
    r, g = sampled(sim_file, cells=cells, controls=controls)
    with pytest.raises(sweep.SweepError, match=msg):
        sweep.expand(r, g, seen_rows={0, 1, 2, 3})


def test_cells_bit_is_all_or_a_list_of_bits(fakes, sim_file):
    with pytest.raises(simulation.SimulationError, match="cells.bit"):
        sampled(sim_file, cells={"field": ["d"], "bit": "12-14"})


def test_sampled_records_the_inferred_qtype(fakes, sim_file):
    """Without `attack.qtype`, the plan still says which block type it sampled; the report needs it."""
    r = simulation.load(sim_file(model="tiny-q4k", attack={"type": "block_field", "where": "file"},
                                 sweep={"design": "sampled", "cells": {"field": ["d", "dmin"], "bit": [14]}, "k": 6}))
    rows = sweep.expand(r, GGUFMap.load(config.model_path("tiny-q4k")))
    assert r.dump()["attack"]["qtype"] is None and {row["qtype"] for row in rows} == {"Q4_K"}


def test_sampled_needs_the_model(fakes, sim_file):
    r, _ = sampled(sim_file)
    with pytest.raises(sweep.SweepError, match="fetch the model"):
        sweep.expand(r, None)
