#!/usr/bin/env python3
"""EXP-1 sampling plan: which exact bit is flipped in every sample. Deterministic given (model, args, seed).

Locations (buckets of Q4_K blocks):
    attn_{early,mid,late}  ffn_{early,mid,late}   layer-depth thirds x tensor group
    emb_seen               token_embd rows whose token occurs in the eval text   (flip can matter)
    emb_unseen             token_embd rows that do NOT occur in it               (control: flip cannot matter)
A sample draws one block uniformly from its bucket (so big tensors are hit in proportion to their size, like a random fault).

Designs:
    balanced  each (field,bit) cell gets K samples; locations are dealt round-robin from a seeded shuffle, so every location
              appears ~K/7 times per cell.  Field/bit marginals have K samples per cell, location marginals ~K*48/7.
    full      every (field,bit,location) cell gets K samples (the protocol's literal factorial design).

    python exp1_sensitivity/plan.py --design balanced --k 30 --out exp1_sensitivity/results/plan_standard.csv
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import gguf_map as g  # noqa: E402
from lib.flip import FIELD_BITS, FIELDS, FlipSpec, block_byte_bit, file_offset  # noqa: E402
from lib.paths import DATA, bin_path, model_path  # noqa: E402

SEEN_LOCS = ["attn_early", "attn_mid", "attn_late", "ffn_early", "ffn_mid", "ffn_late", "emb_seen"]
CONTROL_LOCS = ["emb_unseen"]
DEPTH = ["early", "mid", "late"]


def depth_bucket(layer: int, n_layers: int) -> str:
    return DEPTH[min(2, layer * 3 // n_layers)]


def eval_token_ids(model: Path, text: Path, n_tokens: int) -> list[int]:
    cache = DATA / f"eval_tokens_{model.stem}_{n_tokens}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    p = subprocess.run([str(bin_path("llama-tokenize")), "-m", str(model), "-f", str(text), "--ids", "--log-disable"],
                       capture_output=True, text=True, encoding="utf-8")
    ids = json.loads(p.stdout.strip().splitlines()[-1])[:n_tokens]
    cache.write_text(json.dumps(ids))
    return ids


def build_buckets(model: Path, seen_tokens: set[int]):
    """location -> list of (tensor, first_block, n_blocks) segments, plus helpers to draw a uniform block."""
    meta = g.model_meta(model)
    n_layers = meta["n_layers"]
    tensors = g.q4k_tensors(model)
    B: dict[str, list[tuple[g.TensorInfo, np.ndarray]]] = {}
    for t in tensors:
        if t.group in ("attention", "ffn"):
            loc = f"{'attn' if t.group == 'attention' else 'ffn'}_{depth_bucket(t.layer, n_layers)}"
            B.setdefault(loc, []).append((t, np.arange(t.n_blocks)))
        elif t.group == "embedding":
            blocks_per_row = t.shape[0] // 256            # ggml ne0 = row length
            rows = np.arange(t.n_blocks) // blocks_per_row
            seen = np.isin(rows, list(seen_tokens))
            allb = np.arange(t.n_blocks)
            B.setdefault("emb_seen", []).append((t, allb[seen]))
            B.setdefault("emb_unseen", []).append((t, allb[~seen]))
        else:
            B.setdefault(f"other_{t.group}", []).append((t, np.arange(t.n_blocks)))
    return B, meta


def draw_block(bucket, rng):
    sizes = np.array([len(b) for _, b in bucket])
    k = rng.integers(sizes.sum())
    i = int(np.searchsorted(np.cumsum(sizes), k, side="right"))
    t, blocks = bucket[i]
    return t, int(blocks[rng.integers(len(blocks))])


def cell_rng(seed: int, key: str):
    return np.random.default_rng([seed, zlib.crc32(key.encode())])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="main")
    ap.add_argument("--design", choices=["balanced", "full"], default="balanced")
    ap.add_argument("--k", type=int, default=30, help="samples per cell")
    ap.add_argument("--seed", type=int, default=20261009)
    ap.add_argument("--fields", default=",".join(FIELDS))
    ap.add_argument("--bits", default="", help="restrict, e.g. 'd:14,13;qs:3' (default: all bits of every selected field)")
    ap.add_argument("--locations", default=",".join(SEEN_LOCS))
    ap.add_argument("--control-k", type=int, default=0, help="samples per control cell in emb_unseen (d.b14, dmin.b14, sc.b5, m.b5, qs.b3)")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    model = model_path(a.model)
    ids = eval_token_ids(model, DATA / "eval_wiki.txt", a.ctx * a.chunks)
    buckets, meta = build_buckets(model, set(ids))
    locs = [l for l in a.locations.split(",") if l in buckets]
    only = {}
    for part in filter(None, a.bits.split(";")):
        f, bs = part.split(":")
        only[f] = [int(x) for x in bs.split(",")]

    raw = np.memmap(model, dtype=np.uint8, mode="r")
    rows = []

    def weight_delta(t, blk, s):
        """Analytic (inference-free) size of the perturbation: how much the dequantised weights of this block change."""
        o = t.data_offset + blk * g.BLOCK_BYTES
        base = np.array(raw[o:o + g.BLOCK_BYTES], dtype=np.uint8)
        by, bi = block_byte_bit(s)
        fl = base.copy()
        fl[by] ^= np.uint8(1 << bi)
        w0, w1 = g.dequant_block(base), g.dequant_block(fl)
        with np.errstate(all="ignore"):
            dw = w1.astype(np.float64) - w0
            same = (w1 == w0) | (np.isnan(w1) & np.isnan(w0))
            l2 = float(np.sqrt(np.sum(dw ** 2))) if np.isfinite(dw).all() else float("inf")
            return dict(dw_l2=l2, dw_rel=l2 / float(np.linalg.norm(w0)) if l2 != float("inf") else float("inf"),
                        dw_max=float(np.max(np.abs(dw))) if np.isfinite(dw).all() else float("inf"), n_w_changed=int((~same).sum()))

    def add(field, bit, loc, rng, cell, draw):
        t, blk = draw_block(buckets[loc], rng)
        s = FlipSpec(field, bit, j=int(rng.integers(8)) if field in ("sc", "m") else 0,
                     qs_byte=int(rng.integers(128)) if field == "qs" else 0, qs_hi=int(rng.integers(2)) if field == "qs" else 0)
        off, bib = file_offset(t, blk, s)
        orig = (int(raw[off]) >> bib) & 1
        row_tok = blk // (t.shape[0] // 256) if t.group == "embedding" else -1
        rows.append(dict(sample_key=f"{cell}#{draw:03d}", cell=cell, draw=draw, location=loc, group=t.group,
                         depth=(depth_bucket(t.layer, meta["n_layers"]) if t.layer is not None else "-"),
                         tensor=t.name, role=t.role, layer=-1 if t.layer is None else t.layer, block=blk, token_id=row_tok,
                         field=field, bit=bit, j=s.j, qs_byte=s.qs_byte, qs_hi=s.qs_hi, abs_offset=off, bit_in_byte=bib, orig_bit=orig,
                         direction="1to0" if orig else "0to1", **weight_delta(t, blk, s)))

    # Draws are prefix-stable: sample i of a cell is the same for any K >= i+1, so K can be raised later (10 -> 20 -> 30) and
    # run.py only executes the new keys.
    for field in a.fields.split(","):
        for bit in only.get(field, range(FIELD_BITS[field])):
            cell = f"{field}.b{bit:02d}"
            if a.design == "balanced":
                rng = cell_rng(a.seed, cell)
                perm = None
                for i in range(a.k):
                    if i % len(locs) == 0:
                        perm = rng.permutation(len(locs))  # every location once per cycle, random order -> balanced at any K
                    add(field, bit, locs[perm[i % len(locs)]], rng, cell, i)
            else:
                for loc in locs:
                    rng = cell_rng(a.seed, f"{cell}|{loc}")
                    for i in range(a.k):
                        add(field, bit, loc, rng, f"{cell}|{loc}", i)
    if a.control_k and "emb_unseen" in buckets:
        for field, bit in (("d", 14), ("dmin", 14), ("sc", 5), ("m", 5), ("qs", 3)):
            rng = cell_rng(a.seed, f"control|{field}.b{bit:02d}")
            for i in range(a.control_k):
                add(field, bit, "emb_unseen", rng, f"{field}.b{bit:02d}|control", i)

    df = pd.DataFrame(rows)
    # stable pseudo-random execution order: a key's position never depends on K, and any prefix is a balanced sub-experiment
    df["_o"] = [zlib.crc32(f"{a.seed}:{k}".encode()) for k in df.sample_key]
    df = df.sort_values("_o").drop(columns="_o").reset_index(drop=True)
    df.insert(0, "sample_id", np.arange(len(df)))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    meta_out = dict(vars(a), n_samples=len(df), n_cells=int(df.cell.nunique()), model_file=model.name,
                    locations={l: int(sum(len(b) for _, b in buckets[l])) for l in buckets},
                    eval_tokens=len(ids), eval_distinct_tokens=len(set(ids)))
    out.with_suffix(".meta.json").write_text(json.dumps(meta_out, indent=2))
    print(f"{len(df)} samples, {df.cell.nunique()} cells -> {out}")
    print(df.groupby("location").size().to_string())


if __name__ == "__main__":
    main()
