"""03 §10 item 9: every shipped config loads, and an unknown key is rejected."""
import re

import pytest
from pydantic import ValidationError

from cdogsim import config
from cdogsim.fetch import sha256


def test_every_shipped_config_loads():
    assert {"standard", "low", "tiny"} <= set(config.profile_names())
    for name in config.profile_names():
        config.load_profile(name)
    assert "llamacpp" in config.load_backends()
    assert config.load_models()
    assert config.load_datasets()


def test_every_pin_is_a_sha256():
    pins = ([m.sha256 for m in config.load_models().values()] + [d.sha256 for d in config.load_datasets().values()]
            + [b.sha256 for b in config.load_backends().values()])
    assert all(re.fullmatch(r"[0-9a-f]{64}", p) for p in pins)


def test_unknown_key_is_rejected():
    with pytest.raises(ValidationError):
        config.Profile(vm_cores=1, vm_ram_gb=1, workers=1, threads=1, thread=2)


def test_dataset_needs_exactly_one_of_url_or_path():
    with pytest.raises(ValidationError):
        config.Dataset(sha256="0" * 64, licence="x")
    with pytest.raises(ValidationError):
        config.Dataset(url="https://x", path="data/x", sha256="0" * 64, licence="x")


def test_committed_dataset_matches_its_pin():
    d = config.load_datasets()["wikitext_512"]
    assert sha256(config.dataset_path(d)) == d.sha256


def test_unknown_profile_names_the_known_ones():
    with pytest.raises(ValueError, match="standard"):
        config.load_profile("huge")
