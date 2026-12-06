from __future__ import annotations

import gzip

import pandas as pd

from cdogsim import report


def test_encryption_section_uses_method_output_columns_without_fake_gcm_accuracy():
    rows = pd.DataFrame(
        [
            {
                "sample_key": "condition-1",
                "condition": "zero-flip",
                "n_flips": 0,
                "gcm_decrypt_status": "auth_failed",
                "gcm_changed_bytes": None,
                "gcm_changed_bits": None,
                "gcm_measure_status": "skipped_auth_failed",
                "ctr_decrypt_status": "ok",
                "ctr_changed_bytes": 1,
                "ctr_changed_bits": 1,
                "ctr_measure_status": "completed",
                "ctr_prompt_bank_n_correct": 2,
                "ctr_prompt_bank_n_total": 5,
            }
        ]
    )

    text = "\n".join(report.section_encryption(rows))

    assert "GCM" in text and "auth_failed" in text
    assert "skipped_auth_failed" in text
    assert "CTR" in text and "2/5" in text
    assert "gcm_prompt_bank_accuracy" not in text
    assert report.section_clean(rows, pd.DataFrame({"condition": ["zero-flip"]})) == []


def test_clean_controls_keep_answers_attributed_to_both_modes(tmp_path, monkeypatch):
    answers = [
        {"sample_key": "condition-1::gcm", "prompt": "q1", "correct": True},
        {"sample_key": "condition-1::ctr", "prompt": "q1", "correct": False},
    ]
    with gzip.open(tmp_path / "answers.csv.gz", "wt", encoding="utf-8") as file:
        pd.DataFrame(answers).to_csv(file, index=False)
    rows = pd.DataFrame(
        [
            {
                "sample_key": "condition-1",
                "condition": "one-flip",
                "status": "ok",
                "baseline": True,
                "gcm_prompt_bank_n_total": 1,
                "gcm_prompt_bank_n_correct": 1,
                "gcm_prompt_bank_mean_tokens_per_s": 1.0,
                "ctr_prompt_bank_n_total": 1,
                "ctr_prompt_bank_n_correct": 0,
                "ctr_prompt_bank_mean_tokens_per_s": 1.0,
                "gcm_answer_sample_key": "condition-1::gcm",
                "ctr_answer_sample_key": "condition-1::ctr",
                "attack.num_flips": 1,
            }
        ]
    )
    plan = pd.DataFrame({"condition": ["one-flip"]})
    captured = {}

    def capture_figure(lines, run_dir, name, draw, *args):
        if name == "answers_heatmap.png":
            captured["answers"] = args[0]

    monkeypatch.setattr(report, "_figure", capture_figure)
    report.section_cdog(
        rows,
        {"attack": {"type": "random_bits"}},
        tmp_path,
        plan,
    )

    assert list(captured["answers"].index) == ["one-flip [gcm]", "one-flip [ctr]"]
    assert captured["answers"].loc["one-flip [gcm]", "q1"] == 1
    assert captured["answers"].loc["one-flip [ctr]", "q1"] == 0


def test_authentication_rejection_does_not_create_gcm_answers(tmp_path, monkeypatch):
    with gzip.open(tmp_path / "answers.csv.gz", "wt", encoding="utf-8") as file:
        pd.DataFrame(
            [{"sample_key": "condition-1::ctr", "prompt": "q1", "correct": True}]
        ).to_csv(file, index=False)
    rows = pd.DataFrame(
        [
            {
                "sample_key": "condition-1",
                "condition": "one-flip",
                "status": "ok",
                "baseline": False,
                "gcm_decrypt_status": "auth_failed",
                "gcm_answer_sample_key": "condition-1::gcm",
                "ctr_decrypt_status": "ok",
                "ctr_answer_sample_key": "condition-1::ctr",
                "ctr_prompt_bank_n_total": 1,
                "ctr_prompt_bank_n_correct": 1,
                "ctr_prompt_bank_n_same_as_clean": 0,
                "ctr_prompt_bank_n_errors": 0,
                "ctr_prompt_bank_mean_tokens_per_s": 1.0,
                "attack.num_flips": 1,
            }
        ]
    )
    captured = {}

    def capture_figure(lines, run_dir, name, draw, *args):
        if name == "answers_heatmap.png":
            captured["answers"] = args[0]

    monkeypatch.setattr(report, "_figure", capture_figure)
    report.section_cdog(
        rows,
        {"attack": {"type": "random_bits"}},
        tmp_path,
        pd.DataFrame({"condition": ["one-flip"]}),
    )

    assert list(captured["answers"].index) == ["one-flip [ctr]"]


def test_ordinary_prompt_bank_reporting_keeps_its_existing_clean_reference(tmp_path):
    rows = pd.DataFrame(
        [
            {
                "sample_key": "condition-1",
                "condition": "clean-control",
                "status": "ok",
                "baseline": True,
                "n_total": 2,
                "n_correct": 1,
                "n_same_as_clean": 2,
                "n_errors": 0,
                "mean_tokens_per_s": 3.0,
            }
        ]
    )

    text = "\n".join(
        report.section_cdog(
            rows,
            {"attack": {"type": "random_bits"}},
            tmp_path,
            pd.DataFrame({"condition": ["clean-control"]}),
        )
    )

    assert "baselines (n=1), accuracy 50%" in text
    assert "[gcm]" not in text and "[ctr]" not in text
