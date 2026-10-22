import zipfile

from cdogsim import doctor


def test_derive_eval_wiki_cuts_back_to_a_line_end(tmp_path):
    raw = b"".join(b"line %05d of the test split\n" % i for i in range(3000))  # 87,000 bytes
    src = tmp_path / "wikitext.zip"
    with zipfile.ZipFile(src, "w") as z:
        z.writestr("wikitext-2-raw/wiki.test.raw", raw)
    out = doctor.derive_eval_wiki(src)
    assert raw.startswith(out) and out.endswith(b"\n")
    assert len(out) <= 60000 < len(out) + len(b"line 00000 of the test split\n")
