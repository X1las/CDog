"""The tensor map, on a small real GGUF file: roles, offsets, and which tensors text measures run."""
import numpy as np
import pytest

from cdogsim.gguf import GGUFMap, classify
from conftest import write_tiny_gguf


@pytest.fixture
def gmap(tmp_path):
    return GGUFMap.load(write_tiny_gguf(tmp_path / "tiny.gguf"))


def test_roles_like_sim_v1_and_for_the_team_model():
    assert classify("blk.14.ffn_up.weight") == (14, "ffn_up")
    assert classify("blk.3.ssm_dt.bias") == (3, "ssm_dt")
    assert classify("blk.0.ssm_a") == (0, "ssm_a")
    assert classify("token_embd.weight") == (None, "token_embd")
    assert classify("output.weight") == (None, "output")
    assert classify("v.blk.0.attn_q.weight") == (None, "vision")
    assert classify("mtp.layers.0.attn_q.weight") == (None, "mtp")


def test_map_reads_types_offsets_and_vocabulary(gmap):
    assert gmap.arch == "llama" and gmap.n_layers == 2 and gmap.n_vocab == 16
    q = gmap["blk.1.ffn_down.weight"]
    assert q.qtype == "Q8_0" and q.n_blocks == 8 and q.n_bytes == 8 * 34  # 4 x 64 weights, 32 per block
    t = gmap["blk.0.attn_q.weight"]
    assert t.qtype == "F32" and t.n_blocks == 0 and t.group == "attention"
    raw = gmap.path.read_bytes()[t.data_offset:t.data_offset + t.n_bytes]
    assert np.frombuffer(raw, np.float32).shape == (32 * 32,)  # data_offset is absolute in the file


def test_vision_and_mtp_are_not_exercised(gmap):
    assert {t.name for t in gmap.tensors if not t.exercised} == {"v.blk.0.attn_q.weight", "mtp.fc.weight"}
    assert all(t.exercised for t in gmap.select(exercised_only=True))
    assert [t.name for t in gmap.select("ffn")] == ["blk.1.ffn_up.weight", "blk.1.ffn_down.weight"]


def test_quant_mix(gmap):
    mix = gmap.quant_mix()
    assert set(mix) == {"F32", "F16", "Q8_0"}
    assert mix["Q8_0"]["blocks"] == 8 and mix["Q8_0"]["tensors"] == 1
    assert abs(sum(m["share"] for m in mix.values()) - 1) < 1e-3
    assert gmap.summary()["not_exercised_tensors"] == 2
