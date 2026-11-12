"""`where: stored` (docs/at-rest/PLAN.md step 3; the acceptance tests of its section 6): flips of the model as
stored, encrypted or compressed, decoded for the backend. Each case runs on a tiny Q4_K GGUF, so CI covers it,
and on the 0.5B smoke model when it is fetched."""
import csv
import random
from pathlib import Path

import numpy as np
import pytest

from cdogsim import check, config, registry, runner
from cdogsim.attacks.random_bits import RandomBits
from cdogsim.backends.base import Backend
from cdogsim.blocks import BitSpec, MeasureContext
from cdogsim.gguf import GGUFMap
from cdogsim.measures.decode_status import DecodeStatus, label, _from_bits
from cdogsim.where.stored import SENTINEL, STORED_TENSOR, StoredWhere
from conftest import TINY_Q4K, write_q4k_gguf

FileWhere = registry.get("where", "file")
SMOKE = config.model_path("qwen2.5-0.5b-q4km")
CODECS = ["plain", "aes_ctr", "aes_xts", "aes_gcm", "zstd", "zstd_check"]


@pytest.fixture(scope="module", params=["tiny", pytest.param("smoke", marks=pytest.mark.skipif(
    not SMOKE.exists(), reason="needs `cdogsim fetch qwen2.5-0.5b-q4km`"))])
def model(request, tmp_path_factory):
    return write_q4k_gguf(tmp_path_factory.mktemp("model") / "tiny.gguf") if request.param == "tiny" else SMOKE


@pytest.fixture(scope="module")
def sessions(model, tmp_path_factory):
    """One open session per codec, shared by the module's tests on this model (opening one encodes the file)."""
    work = tmp_path_factory.mktemp("work")
    opened = {}

    def get(codec):
        if codec not in opened:
            opened[codec] = StoredWhere(model, work / "m_w0.gguf", None, StoredWhere.Params(codec=codec))
        return opened[codec]
    yield get
    for s in opened.values():
        s.close()
        s.scratch.unlink(missing_ok=True)   # a decoded copy is model-sized


def changes(a: Path, b: Path) -> tuple[np.ndarray, np.ndarray]:
    """Offsets where two equal-sized files differ, and the XOR of their bytes there."""
    x, y = np.memmap(a, np.uint8, mode="r"), np.memmap(b, np.uint8, mode="r")
    assert len(x) == len(y)
    pos = [np.flatnonzero(x[i:i + (1 << 24)] != y[i:i + (1 << 24)]) + i for i in range(0, len(x), 1 << 24)]
    pos = np.concatenate(pos)
    return pos, np.asarray(x[pos] ^ y[pos])


def offsets(s, n, seed, *extra):
    """n byte offsets drawn over the stored file, plus the given ones (negative: from its end)."""
    rng = random.Random(seed)
    return sorted({*(rng.randrange(s.blob_size) for _ in range(n)), *(e % s.blob_size for e in extra)})


# ---- section 6 -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("codec", CODECS)
def test_every_codec_decodes_its_clean_blob_to_the_pristine_file(sessions, codec):
    """6.5: encode, then decode with no flip, gives the pristine file back (a session refuses to open otherwise)."""
    s = sessions(codec)
    d = s.decode_all()
    assert (d.status, d.n_changed, d.length) == ("ok", 0, s.size)
    assert s.verify_clean() and s.path == s.scratch


def test_an_aes_ctr_flip_changes_exactly_the_flipped_bit(sessions, model):
    """6.1 (P2): the decoded copy differs from the pristine file in exactly the flipped bits, header included."""
    s = sessions("aes_ctr")
    offs = offsets(s, 6, 1, 0, 100, -1)
    bits = [BitSpec(STORED_TENSOR, o, o % 8) for o in offs]
    patch = s.apply(bits)
    pos, xor = changes(s.path, model)
    assert pos.tolist() == offs and xor.tolist() == [1 << (o % 8) for o in offs]
    assert s.last_decode["positions"].tolist() == offs           # what decode_status labels
    full = s.decode_all()                                         # the unit decode agrees with a whole decode
    assert full.positions.tolist() == offs and full.new.tolist() == s.last_decode["new"].tolist()
    s.restore(patch)
    assert s.verify_clean()


def test_an_aes_xts_flip_scrambles_one_aligned_16_byte_block(sessions, model):
    """6.2 (P3): one flip changes bytes only inside the 16-byte block holding it; a flip in the sector padding
    past the end of the file changes nothing."""
    s = sessions("aes_xts")
    whole = s.size // 16 * 16                                     # blocks wholly inside the file
    for o in sorted({0, 5000 % whole, *(random.Random(2).randrange(whole) for _ in range(4))}):
        patch = s.apply([BitSpec(STORED_TENSOR, o, 3)])
        pos, _ = changes(s.path, model)
        assert len(pos) >= 12 and set((pos // 16).tolist()) == {o // 16}   # ~16 random bytes, 1/256 may match
        full = s.decode_all()
        assert full.positions.tolist() == pos.tolist() == s.last_decode["positions"].tolist()
        s.restore(patch)
    if s.blob_size > s.size:
        patch = s.apply([BitSpec(STORED_TENSOR, s.blob_size - 1, 0)])
        assert s.last_decode["n_changed"] == 0
        s.restore(patch)
    assert s.verify_clean()


@pytest.mark.parametrize("codec", ["aes_gcm", "zstd_check"])
def test_an_authenticated_or_checksummed_file_refuses_every_flip(sessions, model, codec):
    """6.3 (P1): the decoder refuses, the backend is handed a file it can't load, decode_status says `refused`,
    and restore leaves both the blob and the decoded copy clean. The flips avoid the zstd frame header, where
    one flag bit turns the checksum off (step 1 never drew it: 1 bit in 230 million)."""
    s = sessions(codec)
    gmap = GGUFMap.load(model)
    for o in offsets(s, 4, 3, 64, -1):
        patch = s.apply([BitSpec(STORED_TENSOR, o, 6)])
        assert s.last_decode["status"] == "refused" and s.path == s.sentinel
        assert s.sentinel.read_bytes() == SENTINEL and not s.sentinel.read_bytes().startswith(b"GGUF")
        assert not len(changes(s.scratch, model)[0])               # nothing of the refused decode was written
        assert label(gmap, s.last_decode)["decode_status"] == "refused"
        s.restore(patch)
        assert s.path == s.scratch
    assert s.verify_clean()


def test_the_plain_codec_reproduces_where_file_byte_for_byte(sessions, model, tmp_path):
    """6.4, the regression guard: the same bits through `stored` with codec plain and through `file` give the
    same file to load, and both restore to the pristine one."""
    s = sessions("plain")
    f = FileWhere(model, tmp_path / "f_w0.gguf")
    try:
        bits = [BitSpec(STORED_TENSOR, o, o % 8) for o in offsets(s, 8, 4, 7, -2)]
        bits.append(bits[0])                                       # a bit flipped twice cancels in both
        ps, pf = s.apply(bits), f.apply([BitSpec("t", b.byte_offset, b.bit_in_byte) for b in bits])
        assert not len(changes(s.path, f.path)[0])
        assert ps == pf                                            # the same old bytes for the manifest
        s.restore(ps)
        f.restore(pf)
        assert s.verify_clean() and f.verify_clean()
    finally:
        f.close()
        (tmp_path / "f_w0.gguf").unlink(missing_ok=True)


# ---- D1 and D2 -----------------------------------------------------------------------------------------------

def test_the_attack_draws_over_the_stored_bytes(sessions, model):
    """D1: random_bits gets one pseudo-tensor spanning the stored file, so a compressed file's offsets stay
    inside its (smaller) blob and can land in its header and frame bytes."""
    gmap = GGUFMap.load(model)
    for codec in ("zstd", "aes_gcm"):
        s = sessions(codec)
        m = s.attack_map(gmap)
        assert [(t.name, t.data_offset, t.n_bytes) for t in m.tensors] == [(STORED_TENSOR, 0, s.blob_size)]
        bits = RandomBits().for_spec(type("Spec", (), {"tensors": None, "exercised_only": True})).choose(
            m, RandomBits.Params(), 200, random.Random(5))
        assert all(0 <= b.byte_offset < s.blob_size and b.tensor == STORED_TENSOR for b in bits)
        assert min(b.byte_offset for b in bits) < s.blob_size // 10 and max(b.byte_offset for b in bits) > s.blob_size * 9 // 10


def test_decode_status_labels_a_flip_and_matches_the_plain_flip(home):
    """D2: the decoded change is labelled by region and weight change, and a `file` flip of the same bits gets
    the same labels from its bits, so the arms compare column for column."""
    model = config.model_path(TINY_Q4K)
    gmap = GGUFMap.load(model)
    t = gmap["blk.0.attn_q.weight"]
    s = StoredWhere(model, config.scratch_path(TINY_Q4K, 0), None, StoredWhere.Params(codec="plain"))
    try:
        cases = {"scale": [BitSpec("x", t.data_offset + 1, 6)], "quant": [BitSpec("x", t.data_offset + 40, 2)],
                 "header": [BitSpec("x", 30, 0)]}
        for cls, bits in cases.items():
            patch = s.apply(bits)
            got = DecodeStatus().run(None, MeasureContext({}, {"x": 1}, {}, None, None, bits, gmap, s), None)
            s.restore(patch)
            plain = label(gmap, _from_bits(gmap, bits))           # what the `file` arm records for the same bits
            assert got["decode_status"] == "ok" and got["decode_class"] == cls and got["decode_bytes_changed"] == 1
            assert {k: v for k, v in got.items() if k not in ("decode_codec", "decode_s")} == \
                   {k: v for k, v in plain.items() if k not in ("decode_codec", "decode_s")}
            assert (got["decode_dw_rel"] > 0) == (cls != "header") and got["decode_n_tensors"] == (cls != "header")
    finally:
        s.close()


# ---- end to end through the runner ---------------------------------------------------------------------------

class Loads(Backend):
    """Loads files the way llama.cpp does as far as these tests need: what isn't a GGUF fails to load, and a
    file that differs from the pristine one scores a KLD of 1."""
    capabilities = frozenset({"perplexity"})
    Params = config.Llamacpp

    def start(self, gguf):
        self.model = Path(gguf)

    def perplexity(self, text, *, ctx=512, chunks=1, base_logits=None, save_logits=None, hellaswag_tasks=None):
        data = self.model.read_bytes()
        if not data.startswith(b"GGUF"):
            return {"status": "load_failed", "wall_s": 0.0, "error": "gguf_init_from_file: invalid magic"}
        if save_logits:
            save_logits.write_bytes(b"clean logits")
            return {"status": "ok", "ppl": 7.0, "wall_s": 0.0}
        same = data == config.model_path(TINY_Q4K).read_bytes()
        return {"status": "ok", "wall_s": 0.0, "mean_kld": 0.0 if same else 1.0, "same_top_p": 100.0,
                "ppl_q": 7.0, "ppl_base": 7.0}


@pytest.fixture
def loads(fakes, monkeypatch):
    registry.register("backend", "loads")(Loads)
    real = config.load_backends
    monkeypatch.setattr(config, "load_backends", lambda: {**real(), "loads": real()["llamacpp"]})
    yield
    registry.unregister("backend", "loads")


def test_arms_switch_where_and_refusals_are_counted_not_errors(loads, sim_file):
    """A run whose arms use `file` and two stored codecs: each worker opens a session per codec, a refused decode
    is an `ok` row with decode_status=refused (the measure saw load_failed), an arm's own `seeds` runs fewer
    rounds, and every copy ends clean."""
    arms = {"plain": {"attack.where": "file"}, "xts": {"attack.where": {"type": "stored", "codec": "aes_xts"}},
            "gcm": {"attack.where": {"type": "stored", "codec": "aes_gcm"}, "seeds": 1}}
    path = sim_file("at_rest_t", model=TINY_Q4K, backend="loads", method="flip_measure_restore",
                    attack={"type": "random_bits", "where": "file"}, measures={"decode_status": {}, "kld": {}},
                    sweep={"attack.num_flips": [1, 4], "seeds": 2, "arms": arms})
    out = runner.run(path, [], "standard", log=lambda s: None)
    with open(out.run_dir / "rows.csv", newline="", encoding="utf-8") as f:
        rows = {r["sample_key"]: r for r in csv.DictReader(f)}
    assert out.failed == 0 and not out.stopped and len(rows) == 4 + 4 + 2
    assert {k for k in rows if k.startswith("arm=gcm")} == {"arm=gcm,num_flips=1#00", "arm=gcm,num_flips=4#00"}
    for k, r in rows.items():
        assert r["status"] == "ok"
        arm = k.split(",")[0].removeprefix("arm=")
        assert r["decode_codec"] == {"plain": "file", "xts": "aes_xts", "gcm": "aes_gcm"}[arm]
        if arm == "gcm":
            assert r["decode_status"] == "refused" and r["kld_status"] == "load_failed" and r["decode_bytes_changed"] == ""
        else:
            assert r["decode_status"] == "ok" and r["kld_status"] == "ok"
            assert (float(r["mean_kld"]) > 0) == (int(r["decode_bytes_changed"]) > 0)
    for w in (0, 1):
        scratch = config.scratch_path(TINY_Q4K, w)
        for codec in ("aes_xts", "aes_gcm"):
            decoded = scratch.with_name(f"{scratch.stem}_{codec}.gguf")
            assert decoded.read_bytes() == config.model_path(TINY_Q4K).read_bytes()
            assert not decoded.with_suffix(".stored").exists()     # the blob goes with its session


def test_check_refuses_a_field_attack_on_stored_bytes_and_counts_the_copies(fakes, sim_file):
    path = sim_file(model=TINY_Q4K, attack={"type": "block_field", "where": {"type": "stored", "codec": "aes_xts"},
                                            "qtype": "Q4_K"}, measures={"fake_score": {}})
    texts = [f.text for f in check.check(path, [], "standard").findings]
    assert any("draws over the stored bytes" in t for t in texts)
    assert any("without the decode_status measure" in t for t in texts)
    path = sim_file(model=TINY_Q4K, attack={"type": "random_bits", "where": "file"},
                    measures={"decode_status": {}, "fake_score": {}},
                    sweep={"attack.num_flips": [1], "arms": {"a": {"attack.where": "file"},
                                                             "b": {"attack.where": {"type": "stored", "codec": "zstd"}}}})
    rep = check.check(path, [], "standard")
    assert rep.ok and any("3 model-sized scratch files per worker for its 2 where setting(s)" in f.text for f in rep.findings)
    assert rep.estimate_s > 0
