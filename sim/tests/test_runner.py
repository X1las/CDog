"""The runner writes the run folder, resumes, and records failures as rows."""
import csv
import gzip
import json

import pandas as pd
import pytest
import yaml

from cdogsim import notify, report, runner, sweep


class _Resp204:
    """Stand-in for urllib's response: a context manager exposing the 204 the notifier reads."""
    status = 204

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _capture(req, sent):
    sent.append(json.loads(req.data.decode("utf-8"))["content"])
    return _Resp204()


def rows_of(run_dir):
    with open(run_dir / "rows.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_run_writes_the_run_folder(fakes, sim_file):
    out = runner.run(sim_file(), [], "standard", log=lambda s: None)
    d = out.run_dir
    assert out.ran == 4 and out.failed == 0 and not out.stopped
    assert {p.name for p in d.iterdir()} >= {"config.yaml", "environment.json", "plan.csv", "rows.csv", "manifests"}
    rows = rows_of(d)
    assert sorted(r["sample_key"] for r in rows) == ["num_flips=1#00", "num_flips=1#01", "num_flips=4#00", "num_flips=4#01"]
    assert all(r["status"] == "ok" for r in rows)
    assert {r["sample_key"]: r["n_flips"] for r in rows}["num_flips=4#01"] == "4"
    assert {r["worker"] for r in rows} == {"0", "1"}  # standard: 2 workers
    env = json.loads((d / "environment.json").read_text())
    assert env[0]["model"]["sha256_ok"] and env[0]["conditions_run"] == 4 and env[0]["profile"]["name"] == "standard"
    with gzip.open(d / "manifests" / "num_flips=4#00.jsonl.gz", "rt") as f:
        assert len(f.read().splitlines()) == 4


def test_draws_repeat_across_runs(fakes, sim_file):
    a = runner.run(sim_file(), [], "standard", log=lambda s: None)
    b = runner.run(sim_file(), [], "standard", new=True, log=lambda s: None)
    assert a.run_dir != b.run_dir
    key = lambda d: {r["sample_key"]: r["first_offset"] for r in rows_of(d)}
    assert key(a.run_dir) == key(b.run_dir)


def test_resume_skips_finished_conditions(fakes, sim_file):
    first = runner.run(sim_file(), [], "low", limit=1, log=lambda s: None)
    assert first.ran == 1
    second = runner.run(sim_file(), [], "low", log=lambda s: None)
    assert second.run_dir == first.run_dir and second.already_done == 1 and second.ran == 3
    third = runner.run(sim_file(), [], "low", log=lambda s: None)
    assert third.ran == 0
    assert len(rows_of(first.run_dir)) == 4
    assert len(json.loads((first.run_dir / "environment.json").read_text())) == 3  # one record per session


def sampled_sim(sim_file, k=8):
    return sim_file(model="tiny-q4k", attack={"type": "block_field", "where": "fake", "qtype": "Q4_K"},
                    sweep={"design": "sampled", "cells": {"field": ["d"], "bit": [14]}, "k": k})


def test_raising_k_resumes_and_config_yaml_follows(fakes, sim_file, monkeypatch):
    monkeypatch.setattr(sweep, "seen_rows", lambda r, gmap: None)
    first = runner.run(sampled_sim(sim_file, k=4), [], "low", log=lambda s: None)
    second = runner.run(sampled_sim(sim_file, k=8), [], "low", log=lambda s: None)
    assert second.run_dir == first.run_dir and second.already_done == 4 and second.ran == 4
    assert yaml.safe_load((first.run_dir / "config.yaml").read_text())["sweep"]["k"] == 8   # it describes plan.csv


def test_resume_refuses_a_plan_whose_draws_changed(fakes, sim_file, monkeypatch):
    """Same keys, other flips: without the embedding buckets the balanced deal spreads a cell over 6 locations
    instead of 8, so `d.b14#003` names another flip, and resuming would mix two experiments in rows.csv."""
    monkeypatch.setattr(sweep, "seen_rows", lambda r, gmap: {0, 1, 2, 3})
    first = runner.run(sampled_sim(sim_file), [], "low", limit=2, log=lambda s: None)
    monkeypatch.setattr(sweep, "seen_rows", lambda r, gmap: None)   # e.g. llama-tokenize failed this time
    with pytest.raises(runner.RunError, match="differently or not at all"):
        runner.run(sampled_sim(sim_file), [], "low", log=lambda s: None)
    assert len(rows_of(first.run_dir)) == 2 and not (first.run_dir / "plan.csv.new").exists()


def test_a_different_config_gets_a_new_folder(fakes, sim_file):
    a = runner.run(sim_file(), [], "low", log=lambda s: None)
    b = runner.run(sim_file(), ["measures.fake_score.scale=2"], "low", log=lambda s: None)
    assert a.run_dir != b.run_dir


def test_errors_are_rows_and_retry_failed_reruns_them(fakes, sim_file):
    out = runner.run(sim_file(method={"type": "fake_method", "fail": ["num_flips=4#00"]}), [], "low", log=lambda s: None)
    assert out.ran == 4 and out.failed == 1 and not out.stopped
    failed = [r for r in rows_of(out.run_dir) if r["status"] == "error"]
    assert len(failed) == 1 and failed[0]["error"] == "RuntimeError: asked to fail"
    again = runner.run(sim_file(method={"type": "fake_method", "fail": ["num_flips=4#00"]}), [], "low",
                       retry_failed=True, log=lambda s: None)
    assert again.ran == 1 and len(rows_of(out.run_dir)) == 5  # append-only: the retry adds a row


def test_redo_reruns_named_conditions(fakes, sim_file):
    out = runner.run(sim_file(), [], "low", log=lambda s: None)
    again = runner.run(sim_file(), [], "low", redo=["num_flips=1#01"], log=lambda s: None)
    assert again.run_dir == out.run_dir and again.ran == 1 and again.already_done == 3
    keys = [r["sample_key"] for r in rows_of(out.run_dir)]
    assert len(keys) == 5 and keys[-1] == "num_flips=1#01"   # appended; the report keeps the last row of a key
    with pytest.raises(runner.RunError, match="not in this run's plan"):
        runner.run(sim_file(), [], "low", redo=["num_flips=9#00"], log=lambda s: None)


def test_three_errors_in_a_row_stop_the_run(fakes, sim_file):
    out = runner.run(sim_file(method={"type": "fake_method", "fail": ["#"]}), [], "low", log=lambda s: None)
    assert out.ran == 3 and "3 conditions in a row" in out.stopped


def test_a_new_column_widens_the_header(fakes, sim_file):
    out = runner.run(sim_file(method={"type": "fake_method", "extra_column": True}), [], "low", log=lambda s: None)
    df = pd.read_csv(out.run_dir / "rows.csv")
    assert len(df) == 4 and "late_column" in df.columns
    assert df.late_column.notna().sum() == 2


def test_baselines_run_without_flips(fakes, sim_file):
    out = runner.run(sim_file(sweep={"attack.num_flips": [2], "seeds": 2, "baseline_every": 1}), [], "low", log=lambda s: None)
    rows = {r["sample_key"]: r for r in rows_of(out.run_dir)}
    assert rows["baseline#001"]["n_flips"] == "0" and rows["num_flips=2#00"]["n_flips"] == "2"


def test_check_refusal_stops_run(fakes, sim_file):
    with pytest.raises(runner.RunError, match="no attack named"):
        runner.run(sim_file(attack={"type": "nope", "where": "fake"}), [], "low", log=lambda s: None)


def test_report_and_latest(fakes, sim_file):
    out = runner.run(sim_file(), [], "tiny", log=lambda s: None)
    text = report.summarise(runner.resolve_run_dir(out.run_dir.parent / "latest"))
    assert "4 of 4 conditions done: 4 ok" in text and "Smoke-only" in text
    assert "| num_flips=4 | 2 | 2 |" in text  # condition, n, ok
    assert report.report("fake_sim").name == "summary.md"


def test_run_level_progress_pings_obey_notify_minutes(fakes, sim_file, monkeypatch):
    """A near-zero interval sends a ⏳ run-level progress ping to Discord; notify_minutes=0 sends none."""
    monkeypatch.setenv("CDOG_DISCORD_WEBHOOK", "https://discord.test/webhooks/1/tok")
    sent = []
    monkeypatch.setattr(notify.urllib.request, "urlopen",
                        lambda req, timeout=0: _capture(req, sent))
    runner.run(sim_file(), [], "standard", notify_minutes=1e-9, log=lambda s: None)
    assert any("conditions done" in m for m in sent)   # the progress ping reached Discord
    sent.clear()
    runner.run(sim_file(), [], "standard", new=True, notify_minutes=0, log=lambda s: None)
    assert sent and not any("conditions done" in m for m in sent)   # start/finish only, no progress ping
