#!/usr/bin/env python3
"""EXP-0.6 smoke test of the flipper (protocol: "flip the exponent of d in one mid-network block, offset 0, bit 14").

Pass = the flip is (1) large, (2) repeatable bit-for-bit, (3) lands where the offset math says it should
(the flipped file differs from the original in exactly one bit, at the predicted address).

    python exp0_harness/smoke_flip.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import gguf_map as g  # noqa: E402
from lib.evalflip import SCRATCH, EvalConfig, ensure_clean_reference, eval_flip  # noqa: E402
from lib.flip import FlipSpec, ScratchModel, file_offset  # noqa: E402
from lib.paths import model_path  # noqa: E402

RES = Path(__file__).resolve().parent / "results"


def main():
    cfg = EvalConfig()
    ref = ensure_clean_reference(cfg)
    n_layers = g.model_meta(cfg.model)["n_layers"]
    t = {x.name: x for x in g.q4k_tensors(cfg.model)}[f"blk.{n_layers // 2}.ffn_up.weight"]
    blk = t.n_blocks // 2
    spec = FlipSpec("d", 14)
    off, bit = file_offset(t, blk, spec)
    sm = ScratchModel(cfg.model, SCRATCH / "main_smoke.gguf")

    # address check: flip, diff the files, restore
    sm.flip(off, bit)
    a, b = np.memmap(cfg.model, dtype=np.uint8, mode="r"), np.memmap(sm.dst, dtype=np.uint8, mode="r")
    diff = np.flatnonzero(a != b)
    nbits = int(np.unpackbits(np.array(a[diff] ^ b[diff])).sum())
    addr_ok = bool(len(diff) == 1 and int(diff[0]) == off and nbits == 1)
    del a, b
    sm.restore()

    runs = [eval_flip(cfg, ref, sm, off, bit) for _ in range(2)]
    keys = ("ppl_q", "mean_kld", "same_top_p")
    repeat_ok = all(runs[0][k] == runs[1][k] for k in keys)
    big_ok = runs[0]["mean_kld"] > 1.0 and runs[0]["same_top_p"] < 10
    res = dict(tensor=t.name, block=blk, field="d", bit=14, abs_offset=off, bit_in_byte=bit, byte_old=runs[0]["byte_old"], byte_new=runs[0]["byte_new"],
               clean_ppl=ref["ppl"], flipped_ppl=runs[0]["ppl_q"], mean_kld=runs[0]["mean_kld"], same_top_p=runs[0]["same_top_p"],
               generation=runs[0]["gen_text"][:120], gibberish=runs[0]["gibberish"], address_exactly_one_bit=addr_ok, repeatable_bit_for_bit=repeat_ok,
               large_effect=big_ok, PASS=addr_ok and repeat_ok and big_ok and sm.verify_clean())
    (RES / "smoke_flip.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["PASS"] else 1)


if __name__ == "__main__":
    main()
