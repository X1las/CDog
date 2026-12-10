"""`cdogsim export` writes the clean model with a run's manifest applied to a copy, and never touches the clean file."""
import gzip
import json

import pytest
import yaml

from cdogsim import config, export, runner
from conftest import TINY


def make_run(tmp_path, flips_by_key):
    run_dir = tmp_path / "results" / "mysim" / "2026-01-01_0000"
    (run_dir / "manifests").mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"model": TINY}))
    for key, flips in flips_by_key.items():
        with gzip.open(run_dir / "manifests" / f"{key}.jsonl.gz", "wt") as f:
            for off, bit in flips:
                f.write(json.dumps({"step": 1, "tensor": "t", "byte_offset": off, "bit_in_byte": bit}) + "\n")
    return run_dir


def diff(a: bytes, b: bytes):
    return [(i, x ^ y) for i, (x, y) in enumerate(zip(a, b)) if x != y]


def test_export_flips_exactly_the_manifest_bits(home, tmp_path):
    run_dir = make_run(tmp_path, {"only": [(100, 6), (200, 0)]})
    clean = config.model_path(TINY).read_bytes()
    out, n = export.export(run_dir, tmp_path / "flipped.gguf")
    assert n == 2 and diff(clean, out.read_bytes()) == [(100, 1 << 6), (200, 1)]
    assert config.model_path(TINY).read_bytes() == clean
    assert not list(tmp_path.glob("*.part"))


def test_default_output_is_under_home_flipped(home, tmp_path):
    out, _ = export.export(make_run(tmp_path, {"only": [(5, 3)]}))
    assert out == home / "flipped" / "mysim_2026-01-01_0000.gguf" and out.exists()


def test_a_byte_flipped_twice_goes_back(home, tmp_path):
    out, _ = export.export(make_run(tmp_path, {"only": [(7, 2), (7, 2)]}), tmp_path / "f.gguf")
    assert out.read_bytes() == config.model_path(TINY).read_bytes()


def test_several_manifests_need_a_condition(home, tmp_path):
    run_dir = make_run(tmp_path, {"a=1#00": [(10, 1)], "a=2#00": [(20, 2)]})
    with pytest.raises(runner.RunError, match="--condition"):
        export.export(run_dir, tmp_path / "f.gguf")
    out, n = export.export(run_dir, tmp_path / "f.gguf", condition="a=2#00")
    assert n == 1 and diff(config.model_path(TINY).read_bytes(), out.read_bytes()) == [(20, 4)]
    with pytest.raises(runner.RunError, match="no manifest"):
        export.export(run_dir, tmp_path / "g.gguf", condition="nope")


def test_refuses_an_existing_output_unless_forced(home, tmp_path):
    run_dir = make_run(tmp_path, {"only": [(10, 1)]})
    target = tmp_path / "f.gguf"
    target.write_bytes(b"keep me")
    with pytest.raises(runner.RunError, match="already exists"):
        export.export(run_dir, target)
    assert target.read_bytes() == b"keep me"
    export.export(run_dir, target, force=True)
    assert target.read_bytes() != b"keep me"


def test_refuses_to_overwrite_the_clean_model(home, tmp_path):
    clean = config.model_path(TINY)
    before = clean.read_bytes()
    with pytest.raises(runner.RunError, match="clean model"):
        export.export(make_run(tmp_path, {"only": [(10, 1)]}), clean, force=True)
    assert clean.read_bytes() == before


def test_an_offset_outside_the_file_is_refused_and_writes_nothing(home, tmp_path):
    size = config.model_path(TINY).stat().st_size
    out = tmp_path / "f.gguf"
    with pytest.raises(runner.RunError, match="doesn't fit"):
        export.export(make_run(tmp_path, {"only": [(size, 0)]}), out)
    assert not out.exists() and not list(tmp_path.glob("*.part"))


def test_a_run_without_manifests_is_refused(home, tmp_path):
    run_dir = make_run(tmp_path, {})
    with pytest.raises(runner.RunError, match="no manifests"):
        export.export(run_dir, tmp_path / "f.gguf")


def test_an_encryption_run_manifest_is_refused_and_writes_nothing(home, tmp_path):
    # encrypted_flip_compare writes each flip once per cipher mode: applied blindly, they would cancel out
    run_dir = make_run(tmp_path, {})
    with gzip.open(run_dir / "manifests" / "num_flips=1#00.jsonl.gz", "wt") as f:
        for mode in ("gcm", "ctr"):
            f.write(json.dumps({"mode": mode, "step": 1, "tensor": "t", "byte_offset": 10, "bit_in_byte": 1}) + "\n")
    out = tmp_path / "f.gguf"
    with pytest.raises(runner.RunError, match="encryption run"):
        export.export(run_dir, out)
    assert not out.exists() and not list(tmp_path.glob("*.part"))


def test_each_export_stages_in_its_own_file(home, tmp_path, monkeypatch):
    # two exports to the same --out must not share a staging file: one could publish the other's half-written copy
    staged, copy = [], export.shutil.copyfile
    monkeypatch.setattr(export.shutil, "copyfile", lambda src, dst: (staged.append(dst), copy(src, dst))[1])
    run_dir, out = make_run(tmp_path, {"only": [(10, 1)]}), tmp_path / "f.gguf"
    export.export(run_dir, out)
    export.export(run_dir, out, force=True)
    assert len(set(staged)) == 2 and all(p.parent == tmp_path and p.name.endswith(".part") for p in staged)
    assert not list(tmp_path.glob("*.part"))


def test_the_export_gets_a_plain_new_file_s_permissions(home, tmp_path):
    out, _ = export.export(make_run(tmp_path, {"only": [(10, 1)]}), tmp_path / "f.gguf")
    assert out.stat().st_mode & 0o777 == 0o666 & ~export._umask()
