"""Prove the block bit-addressing, as sim v1's offset test did. For real Q4_K and Q8_0 blocks, flip every
addressable bit and check against gguf-py's independent dequantiser that
  (1) exactly one bit of the block changed,
  (2) the weights that changed are among those `weights_affected` claims,
  (3) the dequantised values equal the formula computed from the *flipped fields* (independent of the
      dequantiser), and the flip hit the intended logical quantity and nothing else.
A deliberately broken map must fail the same check (the negative test).
"""
import gguf
import numpy as np
import pytest

from cdogsim.gguf import GGUFMap, offsets
from cdogsim.gguf.offsets import FlipSpec, byte_bit, weights_affected
from conftest import write_q4k_gguf

Q4_K = gguf.GGMLQuantizationType.Q4_K
Q8_0 = gguf.GGMLQuantizationType.Q8_0


def q4k_deq(block):
    return gguf.quants.dequantize(block.reshape(1, 144), Q4_K).reshape(256)


def q4k_fields(block):
    d = block[0:2].copy().view(np.float16)[0].astype(np.float32)
    dmin = block[2:4].copy().view(np.float16)[0].astype(np.float32)
    sc, m = gguf.quants.Q4_K.get_scale_min(block[4:16].reshape(1, 12))
    qs = block[16:].reshape(4, 32)
    q = np.concatenate([np.stack([qs[i] & 15, qs[i] >> 4]) for i in range(4)]).reshape(256).astype(np.float32)
    return d, dmin, sc.reshape(8).astype(np.float32), m.reshape(8).astype(np.float32), q


def q8_deq(block):
    return gguf.quants.dequantize(block.reshape(1, 34), Q8_0).reshape(32)


def q8_fields(block):
    d = block[0:2].copy().view(np.float16)[0].astype(np.float32)
    q = block[2:].view(np.int8).astype(np.float32)
    return d, q


def specs(qtype):
    for field, nbits in offsets.SPECS[qtype]["fields"].items():
        for bit in range(nbits):
            if field in ("scales", "mins"):
                for j in range(8):
                    yield FlipSpec(qtype, field, bit, j=j)
            elif field == "quants":
                hi_range = (0, 1) if qtype == "Q4_K" else (0,)
                for by in range(offsets.SPECS[qtype]["block_bytes"] - (16 if qtype == "Q4_K" else 2)):
                    for hi in hi_range:
                        yield FlipSpec(qtype, field, bit, qs_byte=by, qs_hi=hi)
            else:
                yield FlipSpec(qtype, field, bit)


def _intended_ok(base, s, bb) -> bool:
    """Flip the bit `bb` claims for spec `s`, and verify every invariant. `bb` is injected so the negative
    test can pass a wrong map."""
    by, bit = bb(s)
    blk = base.copy()
    blk[by] ^= np.uint8(1 << bit)
    if int(np.unpackbits(blk ^ base).sum()) != 1:          # (1) exactly one bit
        return False
    deq, fields = (q4k_deq, q4k_fields) if s.qtype == "Q4_K" else (q8_deq, q8_fields)
    with np.errstate(all="ignore"):
        w0, w1 = deq(base), deq(blk)
    changed = set(np.flatnonzero(~((w1 == w0) | (np.isnan(w1) & np.isnan(w0)))).tolist())
    claimed = set(weights_affected(s))
    if not changed <= claimed:                             # (2) subset of the claim
        return False
    errstate = np.errstate(all="ignore")
    if s.qtype == "Q4_K":
        d1, dmin1, sc1, m1, q1 = fields(blk)
        sub = np.arange(256) // 32
        with errstate:
            expect = (d1 * sc1[sub]) * q1[:256] - (dmin1 * m1[sub])
        d0, dmin0, sc0, m0, q0 = fields(base)
        if s.field == "scales" and not (sc1[s.j] == (int(sc0[s.j]) ^ (1 << s.bit)) and (np.delete(sc1, s.j) == np.delete(sc0, s.j)).all() and (m1 == m0).all()):
            return False
        if s.field == "mins" and not (m1[s.j] == (int(m0[s.j]) ^ (1 << s.bit)) and (np.delete(m1, s.j) == np.delete(m0, s.j)).all() and (sc1 == sc0).all()):
            return False
        if s.field == "quants":
            wi = weights_affected(s)[0]
            if not (q1[wi] == (int(q0[wi]) ^ (1 << s.bit)) and (np.delete(q1, wi) == np.delete(q0, wi)).all()):
                return False
        if s.field in ("d", "dmin"):
            h = np.array(base[0:4]).view(np.uint16) ^ np.array(blk[0:4]).view(np.uint16)
            if int(h[0 if s.field == "d" else 1]) != (1 << s.bit) or int(h[1 if s.field == "d" else 0]) != 0:
                return False
    else:  # Q8_0: w = d * q, q a signed int8
        d1, q1 = fields(blk)
        with errstate:
            expect = d1 * q1
        d0, q0 = fields(base)
        if s.field == "quants":
            wi = s.qs_byte
            exp_q = np.frombuffer(bytes([int(base[2 + wi]) ^ (1 << s.bit)]), np.int8)[0]  # byte flip, reinterpreted
            if not (q1[wi] == exp_q and (np.delete(q1, wi) == np.delete(q0, wi)).all()):
                return False
        if s.field == "d" and int(base[0:2].view(np.uint16)[0] ^ blk[0:2].view(np.uint16)[0]) != (1 << s.bit):
            return False
    with np.errstate(all="ignore"):
        ok = np.allclose(w1, expect, rtol=1e-5, atol=1e-6, equal_nan=True)   # (3) value formula
    if not ok:
        return False
    predicted = {i for i in claimed if not np.isclose(expect[i], w0[i], rtol=0, atol=0)}
    return predicted <= changed


def _blocks(tmp_path, qtype, tool_tensor, n):
    gmap = GGUFMap.load(write_q4k_gguf(tmp_path / "m.gguf"))
    t = gmap[tool_tensor]
    size = offsets.SPECS[qtype]["block_bytes"]
    raw = np.frombuffer(gmap.path.read_bytes()[t.data_offset:t.data_offset + t.n_bytes], dtype=np.uint8)
    out = []
    for b in range(min(n, t.n_blocks)):
        blk = raw[b * size:(b + 1) * size].copy()
        if qtype == "Q4_K":   # random bytes could make the fp16 scales inf/NaN; a real block never does
            blk[0:2] = np.array([1.0], np.float16).view(np.uint8)
            blk[2:4] = np.array([0.5], np.float16).view(np.uint8)
        out.append(blk)
    return out


@pytest.mark.parametrize("qtype, tensor", [("Q4_K", "token_embd.weight"), ("Q8_0", "blk.0.ffn_down.weight")])
def test_every_addressable_bit_matches_the_dequantiser(tmp_path, qtype, tensor):
    allspecs = list(specs(qtype))
    assert len(allspecs) > (1000 if qtype == "Q4_K" else 250)
    checked = bad = 0
    for base in _blocks(tmp_path, qtype, tensor, 3):
        for s in allspecs:
            checked += 1
            bad += not _intended_ok(base, s, byte_bit)
    assert bad == 0, f"{bad} of {checked} {qtype} flips disagreed with the dequantiser"


def test_a_broken_map_is_caught(tmp_path):
    """The same check must fail when the address is wrong, or it proves nothing (v1's negative test)."""
    base = _blocks(tmp_path, "Q4_K", "token_embd.weight", 1)[0]
    wrong = lambda s: (b + 1, bit) if (b := byte_bit(s)[0]) is not None and (bit := byte_bit(s)[1]) is not None else None
    failures = sum(not _intended_ok(base, s, wrong) for s in list(specs("Q4_K"))[:200])
    assert failures > 0
