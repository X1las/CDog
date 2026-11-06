"""`report` keeps sim v1's analysis (its analyze.py) exactly: run on v1's own
committed samples, it must give v1's own committed tables. Also the row verdict on rows.csv."""
import json

import numpy as np
import pandas as pd
import pytest

from cdogsim import config, report
from cdogsim.sweep import FROM_V1

V1 = config.REPO_DIR / "archive" / "sim-v1"
RESULTS = V1 / "exp1_sensitivity" / "results"
needs_v1 = pytest.mark.skipif(not (RESULTS / "samples_standard.csv").exists(), reason="archive/sim-v1 not in this checkout")


def v1_samples(name: str) -> pd.DataFrame:
    """v1's samples_<name>.csv as the frame report's analysis reads (report.v1_frame does this for rows.csv)."""
    s = pd.read_csv(RESULTS / f"samples_{name}.csv")
    return pd.DataFrame({"field": s.field.map(lambda f: FROM_V1.get(f, f)), "bit": s.bit, "layer": s.layer,
                         "location": s.location, "role": s.role, "control": s.cell.str.endswith("|control"),
                         "fatal": s.status.isin(report.FATAL), "mean_kld": s.mean_kld, "gib": s.gibberish.fillna(0).astype(bool),
                         "audit": s.audit, "diverges": s.diverges, "dw_rel": s.dw_rel, "dppl": s.dppl,
                         "same_top_p": s.same_top_p, "j": s.j, "qs_byte": s.qs_byte, "qs_hi": s.qs_hi})


def v1_table(name: str, table: str) -> pd.DataFrame:
    t = pd.read_csv(RESULTS / f"analysis_{name}" / f"table_{table}.csv")
    for col in ("field", "klass"):
        if col in t:
            t[col] = t[col].map(lambda f: FROM_V1.get(f, f))
    return t


def judged(name: str):
    floor0 = pd.read_csv(V1 / "exp0_harness" / "results" / "floor_by_layer.csv")   # EXP-0's null samples
    return report.judge(v1_samples(name), floor0)


@needs_v1
@pytest.mark.parametrize("name", ["standard", "headline"])
def test_cells_match_v1(name):
    d, main, layers, fl, nul = judged(name)
    ours = report.cell_table(main)
    theirs = v1_table(name, "cells")
    assert list(ours.field.astype(str)) == list(theirs.field) and list(ours.bit) == list(theirs.bit)
    for col in ("n", "median_kld", "median_log10kld", "ci_lo_log10", "ci_hi_log10", "p_above_floor", "p_above_lo", "p_above_hi",
                "p_catastrophic", "p_cata_lo", "p_cata_hi", "p_quiet", "p_gibberish", "median_dw_rel", "median_top1_pct", "n_fatal"):
        np.testing.assert_allclose(ours[col].to_numpy(float), theirs[col].to_numpy(float), rtol=1e-9, atol=1e-12, err_msg=col)
    summary = json.loads((RESULTS / f"analysis_{name}" / "summary.json").read_text())
    fs = report.floor_summary(fl, nul)
    for k in ("floor_early", "floor_late_median", "floor_last_layer"):
        assert fs[k] == pytest.approx(summary[k], rel=1e-9)
    assert [f"{r.field}.b{r.bit}" for r in ours.itertuples() if r.p_catastrophic >= .5] == [
        c.replace("sc.", "scales.") for c in summary["cells_catastrophic_ge_50pct"]]


@needs_v1
@pytest.mark.parametrize("name", ["standard", "headline"])
def test_location_and_role_tables_match_v1(name):
    d, main, *_ = judged(name)
    for ours, theirs, keys in ((report.location_table(main), v1_table(name, "location"), ["klass", "location"]),
                               (report.role_top2_table(main), v1_table(name, "role_top2"), ["role"])):
        ours, theirs = ours.sort_values(keys).reset_index(drop=True), theirs.sort_values(keys).reset_index(drop=True)
        assert ours[keys].equals(theirs[keys])
        for col in theirs.columns.drop(keys):
            np.testing.assert_allclose(ours[col].to_numpy(float), theirs[col].to_numpy(float), rtol=1e-9, err_msg=col)


@needs_v1
def test_controls_and_catastrophic_bytes_match_v1():
    d, main, *_ = judged("standard")
    ctl = report.control_table(d).sort_values("field").reset_index(drop=True)
    theirs = v1_table("standard", "control_emb_unseen").sort_values("field").reset_index(drop=True)
    assert list(ctl.field) == list(theirs.field) and list(ctl.n) == list(theirs.n)
    assert (ctl.max_kld <= 0).all() and (ctl.min_top1 == 100).all()
    b = report.byte_table(main, "Q4_K")
    assert set(b[b.n_catastrophic > 0].byte) == {1, 3}   # as in v1: catastrophic only in bytes 1 and 3


def test_the_block_section_uses_the_qtype_the_plan_resolved():
    """A simulation that leaves `qtype` out has `qtype: null` in config.yaml; the plan's column has the inferred one."""
    assert report.sampled_qtype(pd.DataFrame({"qtype": [None, "Q4_K"]}), {"attack": {"qtype": None}}) == "Q4_K"
    assert report.sampled_qtype(pd.DataFrame({"mean_kld": [0.1]}), {"attack": {"qtype": "Q8_0"}}) == "Q8_0"   # an older plan


def test_the_floor_needs_three_points_and_interpolates():
    main = pd.DataFrame({"field": ["d"] * 7, "bit": [0] * 7, "layer": [0, 0, 0, 9, 9, 9, 5], "control": False, "fatal": False,
                         "location": "ffn_early", "mean_kld": [1e-3, 2e-3, 3e-3, 1e-4, 1e-4, 1e-4, 5.0]})
    layers, fl, nul = report.fit_floor(main)
    assert len(layers) == 10 and fl[0] == pytest.approx(2e-3) and fl[9] == pytest.approx(1e-4)
    assert fl[0] > fl[4] > fl[9]                          # layers 3-6 have < 3 null points: interpolated


def test_row_verdict_counts_not_run_as_not_gibberish():
    rows = pd.DataFrame({"gibberish": ["True", "", "False", "1"]})
    assert list(report.as_bool(rows.gibberish)) == [True, False, False, True]
