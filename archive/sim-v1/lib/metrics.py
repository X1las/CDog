"""Thin, deterministic wrappers around the stock llama.cpp tools + the fluency heuristic.

Every experiment calls the model through these functions, so the runtime configuration (COMMON) lives in one place:
  -lm none      weights read into ordinary writable memory, no mmap          (protocol 0.1 item 3: "--no-mmap")
  --no-repack   keep Q4_K blocks in GGUF layout in RAM (offsets of ENVIRONMENT.md hold; also what EXP-2/3 hash)
  --no-warmup   no throw-away decode before the measured one
  temp 0 / top-k 1 / seed 1 for generation (greedy, reasoning-free Qwen2.5 has no thinking mode)
"""
from __future__ import annotations

import math
import re
import subprocess
import time
import zlib
from pathlib import Path

from .paths import bin_path

COMMON = ["-lm", "none", "--no-repack", "--no-warmup"]
GEN_SEED = "1"
DEFAULT_PROMPT = "Question: Why is the sky blue?\nAnswer:"


def _run(cmd: list[str], timeout: float) -> tuple[int, str, float]:
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)
        return p.returncode, p.stdout + "\n" + p.stderr, time.time() - t0
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"")
        out = out.decode("utf-8", "replace") if isinstance(out, bytes) else (out or "")
        return -9, out, time.time() - t0


# --------------------------------------------------------------------------------------------- perplexity + KL
_NUM = r"(-?(?:nan|inf)\S*|[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"


def _f(s: str) -> float:
    s = s.split("(")[0].lower()
    if "nan" in s:
        return math.nan
    if "inf" in s:
        return -math.inf if s.startswith("-") else math.inf
    return float(s)


def _grab(label: str, text: str, with_se: bool = False):
    pat = label + r"\s*:\s*" + _NUM + (r"(?:\s*±\s*" + _NUM + ")?" if with_se else "")
    m = re.search(pat, text)
    if not m:
        return (math.nan, math.nan) if with_se else math.nan
    if with_se:
        return _f(m.group(1)), (_f(m.group(2)) if m.group(2) else math.nan)
    return _f(m.group(1))


def parse_kl_output(text: str) -> dict:
    r = {
        "ppl_q": _grab(r"Mean PPL\(Q\)", text),
        "ppl_base": _grab(r"Mean PPL\(base\)", text),
        "ln_ppl_ratio": _grab(r"Mean ln\(PPL\(Q\)/PPL\(base\)\)", text),
        "max_kld": _grab(r"Maximum KLD", text),
        "kld_p99": _grab(r"99\.0%\s+KLD", text),
        "kld_median": _grab(r"Median\s+KLD", text),
        "rms_dp": _grab(r"RMS\s+Δp", text),
        "mean_dp": _grab(r"Mean\s+Δp", text),
        "same_top_p": _grab(r"Same top p", text),
    }
    r["mean_kld"], r["kld_se"] = _grab(r"Mean\s+KLD", text, with_se=True)
    r["dppl"] = r["ppl_q"] - r["ppl_base"]
    return r


def make_clean_logits(model, text_file, out_kld, ctx=512, chunks=1, threads=6, timeout=600) -> dict:
    """Write the reference logits of the *clean* model (one-off) and return its PPL."""
    cmd = [str(bin_path("llama-perplexity")), "-m", str(model), "-f", str(text_file), "-c", str(ctx), "--chunks", str(chunks),
           "-t", str(threads), *COMMON, "--kl-divergence-base", str(out_kld)]
    rc, out, wall = _run(cmd, timeout)
    m = re.search(r"Final estimate: PPL = ([\d.]+)", out)
    return {"rc": rc, "ppl": float(m.group(1)) if m else math.nan, "wall": wall, "out_tail": out[-600:]}


def ppl_kl(model, text_file, base_kld, ctx=512, chunks=1, threads=6, timeout=600) -> dict:
    """PPL + KL statistics of `model` against the clean reference logits."""
    cmd = [str(bin_path("llama-perplexity")), "-m", str(model), "-f", str(text_file), "-c", str(ctx), "--chunks", str(chunks),
           "-t", str(threads), *COMMON, "--kl-divergence-base", str(base_kld), "--kl-divergence"]
    rc, out, wall = _run(cmd, timeout)
    r = parse_kl_output(out)
    ok = rc == 0 and not math.isnan(r["mean_kld"])
    r.update(rc=rc, wall_ppl=wall, status="ok" if ok else ("timeout" if rc == -9 else "crash"))
    if r["status"] == "ok" and (math.isinf(r["ppl_q"]) or math.isnan(r["ppl_q"])):
        r["status"] = "nonfinite"
    if r["status"] != "ok":
        r["err_tail"] = out[-400:].replace("\n", " | ")
    return r


# --------------------------------------------------------------------------------------------- generation
def generate(model, prompt=DEFAULT_PROMPT, n=48, threads=6, timeout=300) -> dict:
    cmd = [str(bin_path("llama-completion")), "-m", str(model), "-p", prompt, "-n", str(n), "--temp", "0", "--top-k", "1",
           "-s", GEN_SEED, "-t", str(threads), *COMMON, "-no-cnv", "--no-display-prompt"]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"rc": -9, "text": "", "wall": time.time() - t0}
    return {"rc": p.returncode, "text": p.stdout.decode("utf-8", "replace"), "wall": time.time() - t0}


_OK_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \n'\".,;:!?()-%/$&")


def fluency(text: str, clean_text: str | None = None) -> dict:
    """Heuristic proxy for 'a human would notice' + similarity to the clean model's output.

    gibberish = any of
      - fewer than 3 words (and >20 chars), or an empty answer
      - longest whitespace-free run > 30 characters
      - > 15 % non-ASCII characters
      - > 25 % characters outside letters/digits/space/common punctuation
      - compressibility (zlib ratio) < 0.30 on >= 80 chars  (degenerate repetition)
    """
    t = text.strip()
    n = len(t)
    words = t.split()
    if n == 0:
        return dict(gibberish=True, why="empty", n_chars=0, zlib_ratio=math.nan, max_word_len=0, non_ascii=math.nan, symbol_ratio=math.nan,
                    diverges=clean_text is not None and t != clean_text.strip(), common_prefix=0)
    max_word = max((len(w) for w in words), default=0)
    non_ascii = sum(ord(c) > 127 for c in t) / n
    symbol = sum(c not in _OK_CHARS for c in t) / n
    zr = len(zlib.compress(t.encode("utf-8", "replace"))) / max(1, len(t.encode("utf-8", "replace")))
    why = []
    if len(words) < 3 and n > 20:
        why.append("few_words")
    if max_word > 30:
        why.append("long_run")
    if non_ascii > 0.15:
        why.append("non_ascii")
    if symbol > 0.25:
        why.append("symbols")
    if n >= 80 and zr < 0.30:
        why.append("repetition")
    out = dict(gibberish=bool(why), why="+".join(why), n_chars=n, zlib_ratio=zr, max_word_len=max_word, non_ascii=non_ascii, symbol_ratio=symbol)
    if clean_text is not None:
        c = clean_text.strip()
        k = 0
        while k < min(len(c), len(t)) and c[k] == t[k]:
            k += 1
        out.update(diverges=t != c, common_prefix=k)
    return out


# --------------------------------------------------------------------------------------------- hellaswag
def hellaswag(model, data_file, tasks=100, threads=6, timeout=3600) -> dict:
    cmd = [str(bin_path("llama-perplexity")), "-m", str(model), "-f", str(data_file), "--hellaswag", "--hellaswag-tasks", str(tasks),
           "-t", str(threads), *COMMON]
    rc, out, wall = _run(cmd, timeout)
    accs = re.findall(r"^\s*(\d+)\s+([\d.]+)%", out, flags=re.M)  # lines like "100  62.00%  [...]"
    return {"rc": rc, "wall": wall, "n": int(accs[-1][0]) if accs else 0, "acc": float(accs[-1][1]) / 100 if accs else math.nan, "tail": out[-300:]}
