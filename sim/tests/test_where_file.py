"""03 §10 item 3: `where: file` flips a scratch copy and restores it byte-for-byte, and rolls an
interrupted flip back from its journal the next time the copy is opened (sim v1 C4)."""
from cdogsim.blocks import BitSpec
from cdogsim.gguf import GGUFMap
from cdogsim.registry import get
from conftest import write_tiny_gguf

FileWhere = get("where", "file")


def setup(tmp_path):
    pristine = write_tiny_gguf(tmp_path / "model.gguf")
    off = GGUFMap.load(pristine)["blk.0.attn_q.weight"].data_offset
    return pristine, tmp_path / "scratch.gguf", off


def test_apply_then_restore_is_byte_identical(tmp_path):
    pristine, scratch, off = setup(tmp_path)
    w = FileWhere(pristine, scratch)
    assert w.verify_clean()                                   # the copy starts identical
    patch = w.apply([BitSpec("blk.0.attn_q.weight", off + 3, 1), BitSpec("blk.0.attn_q.weight", off + 9, 7)])
    assert scratch.read_bytes() != pristine.read_bytes() and not w.verify_clean()
    w.restore(patch)
    assert w.verify_clean()
    w.close()


def test_two_flips_in_one_byte_restore_to_the_original(tmp_path):
    pristine, scratch, off = setup(tmp_path)
    w = FileWhere(pristine, scratch)
    original = scratch.read_bytes()[off]
    patch = w.apply([BitSpec("t", off, 1), BitSpec("t", off, 4)])
    assert scratch.read_bytes()[off] == original ^ 0b10010   # both bits flipped
    w.restore(patch)
    assert scratch.read_bytes()[off] == original and w.verify_clean()
    w.close()


def test_a_crash_between_apply_and_restore_is_rolled_back(tmp_path):
    pristine, scratch, off = setup(tmp_path)
    w = FileWhere(pristine, scratch)
    w.apply([BitSpec("t", off + 1, 0), BitSpec("t", off + 20, 5)])   # flipped, not restored
    assert not w.verify_clean() and w.journal.exists()
    w.close()                                                        # "crash": the process dies here
    w2 = FileWhere(pristine, scratch)                                # next open rolls the journal back
    assert w2.verify_clean() and not w2.journal.exists()
    w2.close()


def test_a_baseline_applies_nothing(tmp_path):
    pristine, scratch, _ = setup(tmp_path)
    w = FileWhere(pristine, scratch)
    assert w.apply([]) == []
    w.restore([])
    assert w.verify_clean()
    w.close()
