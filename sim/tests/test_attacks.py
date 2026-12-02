"""The attacks choose bits deterministically, spread by size, respect the selection, and put each flip
where the offset maths says. Refusals go through `cdogsim check`."""
import random
from collections import Counter

import pytest

from cdogsim import check as check_, config
from cdogsim.gguf import GGUFMap, offsets
from cdogsim.registry import get
from conftest import write_q4k_gguf, write_tiny_gguf


def attack(name, spec_over=None, **params):
    """A bound attack instance and its validated Params (as the method builds them)."""
    spec = config.AttackSpec(type=name, **(spec_over or {}))
    cls = get("attack", name)
    return cls().for_spec(spec), cls.Params(**params)


def in_tensor(bit, t) -> bool:
    return t.data_offset <= bit.byte_offset < t.data_offset + t.n_bytes


# ---- random_bits --------------------------------------------------------------------------------

def test_random_bits_is_deterministic_and_exercised_only(tmp_path):
    gmap = GGUFMap.load(write_tiny_gguf(tmp_path / "m.gguf"))
    a, p = attack("random_bits", num_flips=50)
    first = a.choose(gmap, p, 50, random.Random(7))
    assert [(b.tensor, b.byte_offset, b.bit_in_byte) for b in first] == \
           [(b.tensor, b.byte_offset, b.bit_in_byte) for b in a.choose(gmap, p, 50, random.Random(7))]
    assert all(not b.tensor.startswith(("v.", "mtp.")) for b in first)   # exercised_only default
    assert all(0 <= b.bit_in_byte < 8 for b in first)


def test_random_bits_spreads_by_tensor_size(tmp_path):
    gmap = GGUFMap.load(write_tiny_gguf(tmp_path / "m.gguf"))
    a, p = attack("random_bits")
    cands = {t.name: t for t in a.candidates(gmap)}
    total = sum(t.n_bytes for t in cands.values())
    hits = Counter(b.tensor for b in a.choose(gmap, p, 3000, random.Random(1)))
    big = "blk.0.attn_q.weight"
    assert abs(hits[big] / 3000 - cands[big].n_bytes / total) < 0.05   # share ~ size


def test_random_bits_respects_the_tensors_regex(tmp_path):
    gmap = GGUFMap.load(write_tiny_gguf(tmp_path / "m.gguf"))
    a, p = attack("random_bits", spec_over={"tensors": r"ffn"}, num_flips=20)
    assert {b.tensor for b in a.choose(gmap, p, 20, random.Random(0))} == {"blk.1.ffn_up.weight", "blk.1.ffn_down.weight"}


# ---- float_field --------------------------------------------------------------------------------

def test_float_field_only_picks_float_tensors(tmp_path):
    gmap = GGUFMap.load(write_q4k_gguf(tmp_path / "m.gguf"))   # output.weight is the only F32 tensor
    a, p = attack("float_field", field="exponent", num_flips=30)
    bits = a.choose(gmap, p, 30, random.Random(3))
    assert bits and all(b.tensor == "output.weight" and b.field == "exponent" for b in bits)
    assert all(in_tensor(b, gmap["output.weight"]) for b in bits)


# ---- block_field --------------------------------------------------------------------------------

def test_block_field_q4k_grid(tmp_path):
    gmap = GGUFMap.load(write_q4k_gguf(tmp_path / "m.gguf"))
    a, p = attack("block_field", field="dmin", bit=14, qtype="Q4_K", num_flips=8)
    bits = a.choose(gmap, p, 8, random.Random(5))
    assert len(bits) == 8
    for b in bits:
        t = gmap[b.tensor]
        assert t.qtype == "Q4_K" and b.field == "dmin" and b.bit == 14 and in_tensor(b, t)
        rel, bib = offsets.tensor_relative_offset(b.block, offsets.FlipSpec("Q4_K", "dmin", 14))
        assert b.byte_offset == t.data_offset + rel and b.bit_in_byte == bib


def test_block_field_q8_0_grid_is_the_targeted_arm(tmp_path):
    gmap = GGUFMap.load(write_q4k_gguf(tmp_path / "m.gguf"))   # blk.0.ffn_down.weight is Q8_0
    a, p = attack("block_field", field="d", bit=12, qtype="Q8_0", num_flips=4)
    bits = a.choose(gmap, p, 4, random.Random(5))
    assert bits and all(gmap[b.tensor].qtype == "Q8_0" and b.field == "d" and b.bit == 12 for b in bits)


def test_block_field_sampled_draw_is_one_exact_flip(tmp_path):
    gmap = GGUFMap.load(write_q4k_gguf(tmp_path / "m.gguf"))
    a, p = attack("block_field", field="quants", bit=2, qtype="Q4_K", tensor="blk.1.ffn_up.weight",
                  block=1, qs_byte=40, qs_hi=1)
    bits = a.choose(gmap, p, 1, random.Random(0))
    assert len(bits) == 1
    b = bits[0]
    rel, bib = offsets.tensor_relative_offset(1, offsets.FlipSpec("Q4_K", "quants", 2, qs_byte=40, qs_hi=1))
    assert b.tensor == "blk.1.ffn_up.weight" and b.byte_offset == gmap["blk.1.ffn_up.weight"].data_offset + rel
    assert b.bit_in_byte == bib and b.coords == {"qs_byte": 40, "qs_hi": 1}


# ---- refusals (through cdogsim check) -----------------------------------------------------------

def refusals(rep):
    return [f.text for f in rep.findings if f.level == "refuse"]


def test_block_field_refuses_q4k_on_a_q8_only_model(fakes, sim_file):
    rep = check_.check(sim_file(attack={"type": "block_field", "where": "file", "field": "scales", "bit": 3, "qtype": "Q4_K"}), [], "standard")
    assert any("no Q4_K blocks" in t for t in refusals(rep))


def test_block_field_refuses_an_ambiguous_quant_type(fakes, sim_file):
    # tiny-q4k has both Q4_K and Q8_0, so field `d` (both have it) needs an explicit qtype
    rep = check_.check(sim_file(model="tiny-q4k", attack={"type": "block_field", "where": "file", "field": "d", "bit": 14}), [], "standard")
    assert any("can't pick a quant type" in t for t in refusals(rep))


def test_block_field_refuses_a_bit_out_of_range(fakes, sim_file):
    rep = check_.check(sim_file(model="tiny-q4k",
                                attack={"type": "block_field", "where": "file", "field": "scales", "bit": 9, "qtype": "Q4_K"}), [], "standard")
    assert any("bit 9 is out of 0..5" in t for t in refusals(rep))


def test_grid_block_field_needs_a_bit(fakes, sim_file):
    rep = check_.check(sim_file(model="tiny-q4k",
                                attack={"type": "block_field", "where": "file", "field": "scales", "qtype": "Q4_K"}), [], "standard")
    assert any("needs a `bit`" in t for t in refusals(rep))


def test_float_field_refuses_when_no_float_tensors(fakes, sim_file):
    rep = check_.check(sim_file(attack={"type": "float_field", "where": "file", "field": "sign",
                                        "tensors": r"ffn_down"}), [], "standard")   # that tensor is Q8_0
    assert any("no F32/F16 tensors" in t for t in refusals(rep))


# ---- target_row (OneFlip-style amplification of one vocabulary row) ------------------------------
def test_target_row_q4k_amplifies_the_token_embd_super_block(tmp_path):
    """The Q4_K path added for the multi-model campaign: flip bit 12 (x16) of the fp16 super-block
    scale `d` in the target token's row of a Q4_K token_embd tensor (256 weights/block)."""
    gmap = GGUFMap.load(write_q4k_gguf(tmp_path / "m.gguf"))     # token_embd.weight is Q4_K, 8 rows x 1 block
    t = gmap["token_embd.weight"]
    assert t.qtype == "Q4_K"
    a, p = attack("target_row", spec_over={"tensors": r"token_embd"}, token_id=3, field="d", bit=12)
    bits = a.choose(gmap, p, 1, random.Random(0))
    assert len(bits) == 1
    b = bits[0]
    assert b.tensor == "token_embd.weight" and b.field == "d" and b.bit == 12 and b.block == 3
    assert in_tensor(b, t)
    rel, bib = offsets.tensor_relative_offset(3, offsets.FlipSpec("Q4_K", "d", 12))
    assert b.byte_offset == t.data_offset + rel and b.bit_in_byte == bib


def test_target_row_refuses_a_float_output_tensor(fakes, sim_file):
    """tiny-q4k's output.weight is F32 (not a quant with an fp16 block scale), so target_row refuses."""
    rep = check_.check(sim_file(model="tiny-q4k",
                                attack={"type": "target_row", "where": "file", "token_id": 0, "field": "d", "bit": 12}),
                       [], "standard")
    assert any("F32" in t and "target_row" in t for t in refusals(rep))
