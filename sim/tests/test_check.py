"""`check` refuses and warns on crafted files. The refusals that belong to a block, such as block_field on
a model without those blocks, are tested with the block."""
import pytest

from cdogsim import check, config


def findings(rep, level):
    return [f.text for f in rep.findings if f.level == level]


def test_a_good_simulation_passes_with_an_estimate(fakes, sim_file):
    rep = check.check(sim_file(), [], "standard")
    assert rep.ok, rep.findings
    assert len(rep.rows) == 4 and rep.estimate_s == pytest.approx((4 / 2 + 1) * 2.0)  # 4 conditions / 2 workers + the reference, 2 s each
    assert any("needs ~" in t for t in findings(rep, "info"))


def test_model_llamacpp_cannot_load(fakes, sim_file):
    rep = check.check(sim_file(model="qwen3.5-0.8b-vision"), [], "standard")
    assert any("can't load it" in t for t in findings(rep, "refuse"))


def test_backend_without_a_capability(fakes, sim_file):
    rep = check.check(sim_file(measures={"needs_magic": {}}), [], "standard")
    assert "measure needs_magic needs magic, which backend noop can't do" in findings(rep, "refuse")


def test_live_flips_need_a_pid_and_no_repack(fakes, sim_file):
    rep = check.check(sim_file(attack={"type": "fake_bits", "where": "fake_live"}), [], "standard")
    assert any("flips the running process" in t for t in findings(rep, "refuse"))


def test_where_live_is_a_real_block(fakes, sim_file):
    """`live` was planned (P8a); it is a real registered `where` now, resolved and checked like any
    other - refused here only because the fake `noop` backend lacks a pid, the same rule `fake_live`
    is checked against above."""
    rep = check.check(sim_file(attack={"type": "fake_bits", "where": "live"}), [], "standard")
    assert any("flips the running process" in t for t in findings(rep, "refuse"))


def test_live_flips_refuse_measures_that_run_on_the_file(fakes, sim_file):
    """llama-perplexity is a separate process on the unflipped file: kld/perplexity/hellaswag under
    `where: live` would measure a clean model."""
    rep = check.check(sim_file(attack={"type": "fake_bits", "where": "fake_live"}, measures={"kld": {}}), [], "standard")
    assert any("separate llama-perplexity process" in t for t in findings(rep, "refuse"))


def test_swept_live_measure_capabilities_are_checked(fakes, sim_file):
    rep = check.check(sim_file(method="live_before_after",
                               attack={"type": "fake_bits", "where": "fake_live"},
                               sweep={"measures.kld.ctx": [512], "seeds": 1}), [], "standard")
    assert any("separate llama-perplexity process" in t for t in findings(rep, "refuse"))


def test_live_refuses_the_default_non_live_aware_method(fakes, sim_file):
    rep = check.check(sim_file(attack={"type": "fake_bits", "where": "fake_live"}), [], "standard")
    assert any("incompatible with method fake_method" in t for t in findings(rep, "refuse"))


def test_removing_the_runtime_flags_warns(fakes, sim_file):
    rep = check.check(sim_file(backend={"type": "noop", "flags": []}), [], "standard")
    warns = " ".join(findings(rep, "warn"))
    assert "-lm none" in warns and "--no-repack" in warns and rep.ok


def test_smoke_only_profile_warns(fakes, sim_file):
    assert any("smoke-only" in t for t in findings(check.check(sim_file(), [], "tiny"), "warn"))


def test_block_refusals_are_collected(fakes, sim_file):
    rep = check.check(sim_file(attack={"type": "refusing", "where": "fake"}), [], "standard")
    assert "refusing: no blocks of that type in this model" in findings(rep, "refuse")


def test_an_arms_attack_is_checked_as_it_will_run(fakes, sim_file):
    arms = {"random": {"attack.num_flips": [1]},
            "q4k": {"attack.type": "block_field", "attack.qtype": "Q4_K", "attack.bit": 3}}   # the tiny model is Q8_0
    rep = check.check(sim_file(sweep={"arms": arms}), [], "standard")
    assert any(t.startswith("block_field: Q4_K on a selection with no Q4_K blocks") for t in findings(rep, "refuse"))


def test_a_bad_swept_value_is_refused(fakes, sim_file):
    rep = check.check(sim_file(sweep={"attack.num_flips": [1, "many"]}), [], "standard")
    assert any(t.startswith("sweep num_flips=many: attack fake_bits: num_flips") for t in findings(rep, "refuse"))


def test_unknown_profile(fakes, sim_file):
    assert any("no profile 'huge'" in t for t in findings(check.check(sim_file(), [], "huge"), "refuse"))


@pytest.mark.parametrize("model, n_vocab, perplexity_gib, server_gib, hellaswag_gib", [
    # peaks measured on b11516: saving clean logits at 512 tokens; llama-server, ctx 2048,
    # 220 tokens; llama-perplexity --hellaswag with its default context
    ("qwen2.5-0.5b-q4km", 151_936, 0.985, 0.549, 1.959),
    ("qwen2.5-1.5b-q4km", 151_936, 1.605, 1.167, 2.577),
    ("qwen3.5-0.8b", 248_320, 1.670, 0.975, 3.187),
])
def test_ram_rule_covers_the_measured_peaks(model, n_vocab, perplexity_gib, server_gib, hellaswag_gib):
    m = config.load_models()[model]
    ppl, _ = check.ram_need_gb(m, n_vocab, {"perplexity"}, 1)
    gen, _ = check.ram_need_gb(m, n_vocab, {"generate"}, 1)
    hs, _ = check.ram_need_gb(m, n_vocab, {"perplexity", "hellaswag"}, 1)
    assert perplexity_gib < ppl - check.OS_GB < perplexity_gib + 0.2
    assert server_gib < gen - check.OS_GB < server_gib + 0.25
    assert hellaswag_gib < hs - check.OS_GB < hellaswag_gib + 0.2
    two, _ = check.ram_need_gb(m, n_vocab, {"generate", "perplexity"}, 2)
    assert two == pytest.approx(2 * (ppl - check.OS_GB) + check.OS_GB)


def test_disk_rule_counts_scratch_copies_and_clean_logits(fakes, sim_file, monkeypatch):
    m = config.load_models()["qwen2.5-1.5b-q4km"]
    assert check.disk_need_gb(m, 151_936, {"perplexity"}, 2) == pytest.approx((2 * m.size + 77_791_232) / 2**30 + 0.1)
    assert check.disk_need_gb(m, 151_936, {"generate"}, 1) == pytest.approx(m.size / 2**30 + 0.1)
    monkeypatch.setattr(check, "_free_gb", lambda path: 0.5)
    rep = check.check(sim_file(model="qwen2.5-1.5b-q4km"), [], "low")
    assert any("needs ~1.1 GB of disk" in t and "0.5 GB free" in t for t in findings(rep, "refuse"))


def test_encrypted_method_refuses_non_file_where(fakes, sim_file):
    rep = check.check(
        sim_file(
            method="encrypted_flip_compare",
            attack={"type": "fake_bits", "where": "fake"},
        ),
        [],
        "standard",
    )
    assert any("attack.where: file" in f for f in findings(rep, "refuse"))


def test_encrypted_method_disk_estimate_adds_two_models_per_worker(fakes, sim_file, monkeypatch):
    model = config.load_models()["qwen2.5-1.5b-q4km"]
    profile = config.load_profile("standard")
    ordinary = check.disk_need_gb(model, None, set(), profile.workers)
    encrypted_extra = 2 * profile.workers * model.size / check.GiB
    monkeypatch.setattr(check, "_free_gb", lambda path: ordinary + encrypted_extra / 2)

    ordinary_rep = check.check(
        sim_file(
            model="qwen2.5-1.5b-q4km",
            attack={"type": "fake_bits", "where": "file"},
            measures={"fake_score": {}},
            sweep={"seeds": 1},
        ),
        [],
        "standard",
    )
    encrypted_rep = check.check(
        sim_file(
            model="qwen2.5-1.5b-q4km",
            method="encrypted_flip_compare",
            attack={"type": "fake_bits", "where": "file"},
            measures={"fake_score": {}},
            sweep={"seeds": 1},
        ),
        [],
        "standard",
    )

    assert ordinary_rep.ok
    assert any(
        "plus one ciphertext and one decrypted model per worker" in text
        for text in findings(encrypted_rep, "refuse")
    )


def test_ram_and_disk_rules_follow_the_scored_text(fakes, sim_file):
    """kld at ctx 2048 x 4 chunks keeps 16 times the logits of the default 512 tokens, also when a sweep sets it."""
    m = config.load_models()["qwen2.5-1.5b-q4km"]
    assert check.disk_need_gb(m, 151_936, {"perplexity"}, 2, 8192) == pytest.approx((2 * m.size + 16 * 77_791_232) / 2**30 + 0.1)
    small = check.check(sim_file(model="qwen3.5-0.8b", measures={"kld": {}}), [], "standard")
    big = check.check(sim_file(model="qwen3.5-0.8b", measures={"kld": {"ctx": 2048, "chunks": 4}}), [], "standard")
    workers = config.load_profile("standard").workers                # the model isn't fetched: vocabulary 250,000
    assert big.ram_gb - small.ram_gb == pytest.approx(workers * 2 * (8192 - 512) * check.VOCAB_IF_UNKNOWN * 4 / 2**30)
    assert any("the logits of 8,192 tokens" in t for t in findings(big, "refuse"))
    swept = check.check(sim_file(model="qwen3.5-0.8b", measures={"kld": {}}, sweep={"measures.kld.ctx": [512, 2048]}),
                        [], "standard")
    assert any("the logits of 2,048 tokens" in f.text for f in swept.findings)


@pytest.mark.parametrize("method", ["fake_method", "encrypted_flip_compare"])
def test_disk_check_counts_swept_logits_and_encrypted_copies(fakes, sim_file, monkeypatch, method):
    model = config.load_models()["qwen2.5-1.5b-q4km"]
    workers = config.load_profile("standard").workers
    extra = 2 * workers * model.size / check.GiB if method == "encrypted_flip_compare" else 0
    small = check.disk_need_gb(model, None, {"perplexity"}, workers, 512) + extra
    big = check.disk_need_gb(model, None, {"perplexity"}, workers, 8192) + extra
    monkeypatch.setattr(check, "_free_gb", lambda path: (small + big) / 2)
    rep = check.check(sim_file(model="qwen2.5-1.5b-q4km", method=method,
                               attack={"type": "fake_bits", "where": "file"},
                               measures={"kld": {"chunks": 4}},
                               sweep={"measures.kld.ctx": [128, 2048]}), [], "standard")
    assert any(f"needs ~{big:.1f} GB of disk" in t for t in findings(rep, "refuse"))


def test_a_bit_outside_its_field_is_refused_not_raised(fakes, sim_file):
    rep = check.check(sim_file(model="tiny-q4k", attack={"type": "block_field", "where": "fake", "qtype": "Q4_K"},
                               sweep={"design": "sampled", "cells": {"field": ["d"], "bit": [16]}}), [], "standard")
    assert "Q4_K d has bits 0..15, not 16" in findings(rep, "refuse")


def test_too_little_ram_refuses_unless_smoke_only_with_swap(fakes, sim_file, monkeypatch):
    monkeypatch.setattr(config, "load_profile", lambda name: config.Profile(vm_cores=1, vm_ram_gb=0.2, workers=1, threads=1))
    rep = check.check(sim_file(model="qwen2.5-1.5b-q4km", measures={"fake_gen": {}}), [], "small")
    assert any("needs ~1.6 GB of RAM (llama-server peak" in t and "profile small has 0.2 GB" in t
               for t in findings(rep, "refuse"))
    monkeypatch.setattr(config, "load_profile",
                        lambda name: config.Profile(vm_cores=1, vm_ram_gb=1, workers=1, threads=1, smoke_only=True))
    rep = check.check(sim_file(model="qwen2.5-1.5b-q4km", measures={"fake_gen": {}}), [], "tiny-ish")
    assert any("it will swap" in t for t in findings(rep, "warn"))
