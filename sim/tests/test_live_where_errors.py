from types import SimpleNamespace

import pytest

from cdogsim.blocks import BitSpec
from cdogsim.where import live as live_module
from cdogsim.where.live import LiveWhere, TensorNotLocated


class LiveBackend:
    def pid(self):
        return 123


def test_missing_tensor_signature_is_not_reported_as_a_dead_process(tmp_path, monkeypatch):
    pristine = tmp_path / "model.gguf"
    pristine.write_bytes(b"x" * 128)
    tensor = SimpleNamespace(data_offset=0, n_bytes=128)
    w = LiveWhere(pristine, tmp_path / "scratch.gguf", LiveBackend(), {"tensor": tensor})
    monkeypatch.setattr(live_module, "locate_signatures", lambda pid, signatures: {})

    with pytest.raises(TensorNotLocated, match="not found in memory"):
        w.apply([BitSpec("tensor", 0, 0)])

