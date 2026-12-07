"""The measures on a scripted backend: no model needed. Covers the conditional generation, the gibberish
rules, the clean reference, and the refusals the measures add to `check`."""
import csv
import gzip
import importlib
import math
import os
import random
import subprocess
import sys
import time
import types
import zlib

import gguf
import numpy as np
import pytest

from cdogsim import check, config, registry, sweep
from cdogsim.backends.base import Backend, GenResult
from cdogsim.blocks import BitSpec, MeasureContext
from cdogsim.gguf import GGUFMap, offsets
from cdogsim.measures import fluency as fl, perf as perf_mod
from cdogsim.measures.prompt_bank import Check, load_bank
from cdogsim.measures.weight_delta import weight_delta
from cdogsim.runner import RunFiles
from conftest import write_q4k_gguf, write_tiny_gguf


class Scripted(Backend):
    """Answers from a dict (prompt -> text, or -> GenResult); perplexity returns `ppl_result` and, when asked
    to save logits, writes a file there."""
    capabilities = frozenset({"generate", "perplexity"})

    def __init__(self, answers=None, ppl_result=None):
        super().__init__(None, 1, ".")
        self.answers, self.ppl_result, self.calls = answers or {}, ppl_result or {"status": "ok", "wall_s": 1.0}, []

    def generate(self, prompt, max_tokens=None, *, chat=True, logprobs=False, top_logprobs=5):
        self.calls.append(("generate", prompt, max_tokens, chat))
        a = self.answers.get(prompt, "")
        return a if isinstance(a, GenResult) else GenResult(text=a, n_tokens=len(a.split()), tokens_per_s=20.0)

    def perplexity(self, text, *, ctx=512, chunks=1, base_logits=None, save_logits=None, hellaswag_tasks=None,
                   timeout_s=None):
        self.calls.append(("perplexity", dict(ctx=ctx, chunks=chunks, base_logits=base_logits, save_logits=save_logits,
                                              hellaswag_tasks=hellaswag_tasks, timeout_s=timeout_s)))
        if save_logits and self.ppl_result["status"] == "ok":
            save_logits.write_bytes(b"logits")
        return dict(self.ppl_result)


def measure(name, **params):
    cls = registry.get("measure", name)
    return cls(), cls.Params(**params)


def ctx_for(tmp_path, *, clean=None, key="num_flips=8#00", columns=None, bits=(), gmap=None):
    files = RunFiles(tmp_path / "run")
    files.dir.mkdir(exist_ok=True)
    (tmp_path / "cache").mkdir(exist_ok=True)
    return MeasureContext({"sample_key": key}, clean, columns or {}, files, tmp_path / "cache", list(bits), gmap)


def answers_table(tmp_path):
    with gzip.open(tmp_path / "run" / "answers.csv.gz", "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---- prompt banks -------------------------------------------------------------------------------

CLEAN_SHORT = {"capital": "The capital of France is Paris.", "math": "42", "colors": "Red, blue and yellow.",
               "code": "print('hello')", "translate": "Bonjour"}


def short_answers(**over):
    return {q.text: over.get(q.id, CLEAN_SHORT[q.id]) for q in load_bank("short")}


def test_shipped_banks_load():
    short, long = load_bank("short"), load_bank("long")
    assert [q.id for q in short] == ["capital", "math", "colors", "code", "translate"]
    assert len(long) == 27 and len({q.id for q in long}) == 27
    assert all(q.check.passes(CLEAN_SHORT[q.id]) for q in short)


def test_check_types():
    assert Check(type="regex", pattern=r"\bparis\b").passes("PARIS!")
    assert not Check(type="regex", pattern=r"\b42\b", ignorecase=False).passes("4242")
    colors = Check(type="all_regex", patterns=[r"\bred\b", r"\bblue\b", r"\b(yellow|green)\b"])
    assert colors.passes("red, blue, green") and not colors.passes("cyan, magenta, yellow")   # brittle by design
    count = Check(type="all_substring_groups", groups=[["1", "one"], ["2", "two"]])
    assert count.passes("One, 2") and not count.passes("one, three")
    assert load_bank("long")[23].check.passes("1, 2, 3, 4, 5")   # count_to_five


def test_prompt_bank_compares_with_the_clean_answers(tmp_path):
    m, p = measure("prompt_bank")
    ref = m.run(Scripted(short_answers()), ctx_for(tmp_path, key="clean"), p)
    assert ref == {"n_correct": 5, "n_total": 5, "n_same_as_clean": 5, "n_errors": 0, "mean_tokens_per_s": 20.0}
    # a flip changes two answers: one still correct (a different wording), one now wrong
    flipped = short_answers(capital="Paris is the capital.", math="41")
    got = m.run(Scripted(flipped), ctx_for(tmp_path, clean=ref), p)
    assert got["n_correct"] == 4 and got["n_same_as_clean"] == 3
    rows = answers_table(tmp_path)
    assert len(rows) == 10 and {r["sample_key"] for r in rows} == {"clean", "num_flips=8#00"}
    math_row = next(r for r in rows if r["sample_key"] == "num_flips=8#00" and r["prompt"] == "math")
    assert math_row["correct"] == "False" and math_row["same_as_clean"] == "False" and math_row["answer"] == "41"


def test_a_failed_answer_is_counted_never_correct(tmp_path):
    m, p = measure("prompt_bank")
    ref = m.run(Scripted(short_answers()), ctx_for(tmp_path, key="clean"), p)
    timeout = GenResult(status="timeout", error="no answer in 300 s")
    got = m.run(Scripted(short_answers(capital=timeout)), ctx_for(tmp_path, clean=ref), p)
    assert got["n_errors"] == 1 and got["n_correct"] == 4 and got["n_same_as_clean"] == 4


def test_the_clean_reference_must_answer(tmp_path):
    m, p = measure("prompt_bank")
    with pytest.raises(RuntimeError, match="clean model failed to answer: capital: load_failed"):
        m.run(Scripted(short_answers(capital=GenResult(status="load_failed"))), ctx_for(tmp_path), p)


def test_a_condition_without_its_reference_raises(tmp_path):
    m, p = measure("prompt_bank", bank="long")
    with pytest.raises(RuntimeError, match="no clean reference"):
        m.run(Scripted(), ctx_for(tmp_path, clean={}), p)


# ---- fluency: the gibberish heuristic -----------------------------------------------------------

@pytest.mark.parametrize("text, why", [
    ("", "empty"),
    ("Supercalifragilistic expialidocious", "few_words"),
    ("a b c " + "x" * 31, "long_run"),
    ("ab cd éé", "non_ascii"),
    ("#### @@@@ ^^^^ **** ~~~~ ok fine", "symbols"),
    ("the sky " * 20, "repetition"),
    ("The sky appears blue because of Rayleigh scattering.", ""),
])
def test_gibberish_rules(text, why):
    f = fl.gibberish(text, "The sky appears blue")
    assert f["why"] == why and f["gibberish"] == bool(why)


def _v1_fluency(monkeypatch):
    """sim v1's own `lib/metrics.fluency`, imported from archive/sim-v1 (it needs nothing built)."""
    lib = config.REPO_DIR / "archive" / "sim-v1" / "lib"
    if not lib.exists():
        pytest.skip("archive/sim-v1 is not in this checkout")
    pkg = types.ModuleType("v1lib")
    pkg.__path__ = [str(lib)]
    monkeypatch.setitem(sys.modules, "v1lib", pkg)
    return importlib.import_module("v1lib.metrics").fluency


def test_gibberish_is_sim_v1s_heuristic(monkeypatch):
    v1 = _v1_fluency(monkeypatch)
    results = config.REPO_DIR / "archive" / "sim-v1" / "exp1_sensitivity" / "results"
    texts = [r["gen_text"].replace("\\n", "\n") for name in ("samples_standard.csv", "samples_headline.csv")
             for r in csv.DictReader(open(results / name, encoding="utf-8")) if r["gen_text"]]
    rng = random.Random(0)
    texts += ["", " ", "ok", "\n\n\n", "x" * 31, "é" * 50] + ["".join(rng.choice("ab ü#\n.") for _ in range(rng.randrange(150)))
                                                            for _ in range(300)]
    clean = " The sky appears blue because of a phenomenon called Rayleigh scattering."
    assert len(texts) > 1000
    for t in texts:
        mine, theirs = fl.gibberish(t, clean), v1(t, clean)
        assert mine.keys() == theirs.keys()
        for k in mine:
            assert mine[k] == theirs[k] or (isinstance(mine[k], float) and math.isnan(mine[k]) and math.isnan(theirs[k])), (t, k)


# ---- fluency: the conditional run ---------------------------------------------------------------

def run_fluency(tmp_path, columns, key="d.b14#003", **params):
    m, p = measure("fluency", **params)
    b = Scripted({fl.V1_PROMPT: " The sky appears blue because of Rayleigh scattering."})
    m.run(b, ctx_for(tmp_path, key="clean"), p)            # the clean reference
    b.calls.clear()
    return m.run(b, ctx_for(tmp_path, clean={}, key=key, columns=columns), p), b.calls


def test_below_the_trigger_is_missing_not_a_pass(tmp_path):
    got, calls = run_fluency(tmp_path, {"kld_status": "ok", "mean_kld": 0.005}, only_if_kld_above=0.02)
    assert not calls and got["why"] == "not_run: below_kld_trigger" and got["gen_run"] is False
    assert got["gibberish"] is None and got["diverges"] is None and set(got) == set(fl.COLUMNS)


def test_above_the_trigger_or_nonfinite_runs(tmp_path):
    for cols in ({"kld_status": "ok", "mean_kld": 0.5}, {"kld_status": "nonfinite", "mean_kld": math.nan}):
        got, calls = run_fluency(tmp_path, cols, only_if_kld_above=0.02)
        assert calls == [("generate", fl.V1_PROMPT, 48, False)]   # v1's raw continuation, 48 tokens
        assert got["gen_run"] and got["gibberish"] is False and got["diverges"] is False and not got["audit"]


def test_a_crashed_kld_run_is_not_generated(tmp_path):
    got, calls = run_fluency(tmp_path, {"kld_status": "crash", "mean_kld": math.nan}, only_if_kld_above=0.02)
    assert not calls and got["why"] == "not_run: kld_crash"


def test_the_audit_pick_is_v1s_and_deterministic(tmp_path):
    keys = [f"d.b{b:02d}#{i:03d}" for b in range(4) for i in range(30)]
    audited = [k for k in keys if run_fluency(tmp_path, {"kld_status": "ok", "mean_kld": 0.0}, key=k,
                                              only_if_kld_above=0.02, audit_every=6)[0]["audit"]]
    assert audited == [k for k in keys if zlib.crc32(k.encode()) % 6 == 0] and 0 < len(audited) < len(keys)


def test_without_a_trigger_it_always_runs(tmp_path):
    got, calls = run_fluency(tmp_path, {})
    assert calls and got["gen_run"]


def test_a_failed_generation_counts_as_gibberish(tmp_path):
    m, p = measure("fluency")
    m.run(Scripted({fl.V1_PROMPT: "fine text here"}), ctx_for(tmp_path, key="clean"), p)
    got = m.run(Scripted({fl.V1_PROMPT: GenResult(status="crash")}), ctx_for(tmp_path, clean={}), p)
    assert got["gibberish"] is True and got["why"] == "gen_crash" and got["diverges"] is True


# ---- kld, perplexity, hellaswag ------------------------------------------------------------------

def test_kld_saves_the_clean_logits_then_scores_against_them(tmp_path):
    m, p = measure("kld")
    b = Scripted(ppl_result={"status": "ok", "wall_s": 2.0, "ppl": 7.04})
    ref = m.run(b, ctx_for(tmp_path, key="clean"), p)
    saved = b.calls[-1][1]["save_logits"]
    assert ref["kld_status"] == "ok" and ref["ppl_base"] == 7.04 and saved.exists()
    b.ppl_result = {"status": "nonfinite", "wall_s": 3.0, "mean_kld": math.nan, "ppl_q": math.inf, "error": "nan"}
    got = m.run(b, ctx_for(tmp_path, clean=ref), p)
    assert b.calls[-1][1]["base_logits"] == saved and b.calls[-1][1]["ctx"] == 512
    assert got["kld_status"] == "nonfinite" and math.isnan(got["mean_kld"]) and "status" not in got


def test_kld_reference_failure_raises_and_keeps_no_logits(tmp_path):
    m, p = measure("kld")
    with pytest.raises(RuntimeError, match="failed to score wikitext_512: crash"):
        m.run(Scripted(ppl_result={"status": "crash", "wall_s": 1.0, "error": "boom"}), ctx_for(tmp_path), p)
    assert not list((tmp_path / "cache").glob("*.logits"))


def test_perplexity_and_hellaswag_columns(tmp_path):
    m, p = measure("perplexity")
    got = m.run(Scripted(ppl_result={"status": "ok", "wall_s": 1.0, "ppl": 10.3}), ctx_for(tmp_path), p)
    assert got["ppl"] == 10.3 and got["ppl_status"] == "ok"
    m, p = measure("hellaswag", tasks=20)
    b = Scripted(ppl_result={"status": "ok", "wall_s": 1.0, "n": 20, "acc": 0.3})
    got = m.run(b, ctx_for(tmp_path), p)
    assert got["hellaswag_acc"] == 0.3 and got["hellaswag_n"] == 20 and b.calls[-1][1]["hellaswag_tasks"] == 20
    assert b.calls[-1][1]["timeout_s"] == 1800   # its own timeout, not the backend's 300 s


def test_a_clean_hellaswag_that_times_out_is_an_error(tmp_path):
    m, p = measure("hellaswag")
    late = Scripted(ppl_result={"status": "timeout", "wall_s": 1800.0, "n": 76, "acc": 0.605})
    with pytest.raises(RuntimeError, match="clean model failed HellaSwag: timeout"):
        m.run(late, ctx_for(tmp_path), p)
    got = m.run(late, ctx_for(tmp_path, clean={"hellaswag_acc": 0.63}), p)   # a flipped model: a result
    assert got["hellaswag_status"] == "timeout"


# ---- weight_delta --------------------------------------------------------------------------------

def dequant(gmap, tensor, data):
    return gguf.quants.dequantize(data, gguf.GGMLQuantizationType[gmap[tensor].qtype]).astype(np.float64).ravel()


def q4k_block(gmap, tensor):
    """(index, bytes) of the first block whose weights are all finite: the test file's Q4_K blocks are random
    bytes, so an fp16 d or dmin may be inf or NaN."""
    t = gmap[tensor]
    for i in range(t.n_blocks):
        block = np.fromfile(gmap.path, np.uint8, 144, offset=t.data_offset + i * 144).reshape(1, 144)
        if np.isfinite(dequant(gmap, tensor, block)).all():
            return i, block
    raise AssertionError("no finite block")


def test_weight_delta_of_one_q4k_flip_is_v1s(tmp_path):
    gmap = GGUFMap.load(write_q4k_gguf(tmp_path / "m.gguf"))
    t = gmap["blk.1.ffn_up.weight"]
    i, block = q4k_block(gmap, t.name)
    rel, bib = offsets.tensor_relative_offset(i, offsets.FlipSpec("Q4_K", "scales", 4, j=5))
    got = weight_delta(gmap, [BitSpec(t.name, t.data_offset + rel, bib)])
    flipped = block.copy()
    flipped[0, rel - i * 144] ^= 1 << bib
    w0, w1 = dequant(gmap, t.name, block), dequant(gmap, t.name, flipped)
    dw = w1 - w0
    assert got["dw_l2"] == pytest.approx(np.linalg.norm(dw)) and got["dw_rel"] == pytest.approx(np.linalg.norm(dw) / np.linalg.norm(w0))
    assert got["dw_max"] == pytest.approx(np.abs(dw).max()) and 0 < got["n_w_changed"] <= 32   # one sub-block


def test_weight_delta_q8_0_quant_and_f32_sign(tmp_path):
    gmap = GGUFMap.load(write_q4k_gguf(tmp_path / "m.gguf"))
    q8 = gmap["blk.0.ffn_down.weight"]
    rel, bib = offsets.tensor_relative_offset(1, offsets.FlipSpec("Q8_0", "quants", 7, qs_byte=3))
    assert weight_delta(gmap, [BitSpec(q8.name, q8.data_offset + rel, bib)])["n_w_changed"] == 1
    out = gmap["output.weight"]   # F32: flip the sign of element 5
    w = np.fromfile(gmap.path, np.float32, 1, offset=out.data_offset + 20)[0]
    got = weight_delta(gmap, [BitSpec(out.name, out.data_offset + 23, 7)])
    assert got["n_w_changed"] == 1 and got["dw_l2"] == pytest.approx(2 * abs(w)) and got["dw_rel"] == pytest.approx(2.0)


def test_weight_delta_of_nothing_and_of_an_inf(tmp_path):
    gmap = GGUFMap.load(write_q4k_gguf(tmp_path / "m.gguf"))
    assert weight_delta(gmap, [])["dw_l2"] == 0.0
    t = gmap["blk.0.attn_q.weight"]   # fp16 d: setting exponent bits 14..10 to all ones gives inf or nan
    i, block = q4k_block(gmap, t.name)
    d = int(block[0, :2].view(np.uint16)[0])
    start = t.data_offset + i * 144
    bits = [BitSpec(t.name, start + b // 8, b % 8) for b in range(10, 15) if not d >> b & 1]
    got = weight_delta(gmap, bits)
    assert got["dw_l2"] == math.inf and got["dw_max"] == math.inf and got["n_w_changed"] > 0


def test_weight_delta_measure_reads_the_conditions_flips(tmp_path):
    gmap = GGUFMap.load(write_tiny_gguf(tmp_path / "m.gguf"))
    a = registry.get("attack", "random_bits")().for_spec(config.AttackSpec(type="random_bits"))
    bits = a.choose(gmap, a.Params(num_flips=40), 40, random.Random(1))
    m, p = measure("weight_delta")
    got = m.run(None, ctx_for(tmp_path, clean={}, bits=bits, gmap=gmap), p)
    assert got["n_w_changed"] > 0 and got["dw_skipped"] == 0


# ---- perf ----------------------------------------------------------------------------------------

def test_sampler_reads_cpu_and_memory_of_a_process():
    """As `perf` uses it: another process works while this one waits. In the VirtualBox VM a busy vCPU can hold
    back the sampler's timed wakeups for seconds, so the child works for 0.5 s, then idles,
    and the test waits for two samples: a late first sample still covers the busy time."""
    busy = subprocess.Popen([sys.executable, "-c", "import time\nt = time.time()\nwhile time.time() - t < 0.5: pass\n"
                                                   "time.sleep(20)"])
    try:
        with perf_mod.Sampler(busy.pid, 0.05) as s:
            t = time.time()
            while (time.time() - t < 0.6 or len(s.cpu) < 2) and time.time() - t < 15:
                time.sleep(0.05)
    finally:
        busy.kill()
        busy.wait()
    cols = s.columns()
    assert cols["cpu_pct"] > 0 and cols["rss_mb"] > 1 and cols["sys_mem_used_mb"] > cols["rss_mb"]


def test_perf_on_a_model_that_fails_to_load(tmp_path):
    m, p = measure("perf")
    got = m.run(Scripted({p.prompt: GenResult(status="load_failed", error="llama-server exited")}), ctx_for(tmp_path), p)
    assert got["perf_status"] == "load_failed" and math.isnan(got["tokens_per_s"]) and "exited" in got["perf_error"]


# ---- check: refusals, estimates, docs -----------------------------------------------------------

def findings(rep, level):
    return [f.text for f in rep.findings if f.level == level]


def test_fluency_trigger_needs_kld_first(fakes, sim_file):
    rep = check.check(sim_file(measures={"fluency": {"only_if_kld_above": 0.02}, "kld": {}}), [], "standard")
    assert any("list `kld` before `fluency`" in t for t in findings(rep, "refuse"))
    rep = check.check(sim_file(measures={"kld": {}, "fluency": {"only_if_kld_above": 0.02}}), [], "standard")
    assert not any("before `fluency`" in t for t in findings(rep, "refuse"))
    rep = check.check(sim_file(measures={"fluency": {"audit_every": 6}}), [], "standard")
    assert any("audit_every does nothing" in t for t in findings(rep, "warn"))


def test_missing_bank_and_unfetched_dataset_refuse(fakes, sim_file):
    rep = check.check(sim_file(measures={"prompt_bank": {"bank": "nope"}, "hellaswag": {}, "kld": {"text": "nope"}}),
                      [], "standard")
    refusals = " ".join(findings(rep, "refuse"))
    assert "no prompt bank 'nope'" in refusals and "dataset hellaswag is not fetched" in refusals
    assert "no dataset 'nope'" in refusals


def test_every_measure_estimates_its_time():
    m = config.load_models()["qwen2.5-1.5b-q4km"]
    for name in registry.names("measure"):
        cls = registry.get("measure", name)
        s = cls().estimate_s(cls.Params(), m, 2)
        assert s is not None and s >= 0, name


def test_check_gives_a_time_estimate_for_real_measures(fakes, sim_file):
    rep = check.check(sim_file(model="qwen2.5-1.5b-q4km", backend="llamacpp",
                               measures={"weight_delta": {}, "kld": {}, "fluency": {"only_if_kld_above": 0.02}}),
                      [], "standard")
    assert rep.estimate_s and rep.estimate_s > 0


def test_every_block_parameter_has_a_description():
    for kind in registry.KINDS:
        for name in registry.names(kind):
            params = registry.get(kind, name).Params
            missing = [f for f, info in params.model_fields.items() if not info.description]
            assert not missing, f"{kind} {name}: {missing}"


def test_the_sampler_reads_kld_s_text():
    class R:   # just what eval_text reads
        measures = [types.SimpleNamespace(name="kld", params=registry.get("measure", "kld").Params(ctx=256, chunks=2))]
    assert sweep.eval_text(R) == ("wikitext_512", 512)
    R.measures = []
    assert sweep.eval_text(R) == (sweep.EVAL_DATASET, sweep.EVAL_TOKENS)


# ---- target_logprob -----------------------------------------------------------------------------

def test_target_logprob_score_prefers_a_token_that_could_begin_the_target():
    from cdogsim.measures.target_logprob import found, score
    lp = [[{"token": "The", "logprob": -0.1}, {"token": "Paris", "logprob": -2.0},
           {"token": "bag", "logprob": -4.0}, {"token": " Bagels", "logprob": -0.2}]]
    assert score(lp, "bagel", 8) == -0.2            # token can begin or contain the target plus a suffix
    assert score(lp, "banana", 8) == -4.0           # none could begin it: the position's worst alternative (an upper bound)
    assert found("paris", "The capital is Paris.") and not found("paris", "Parisian")   # whole word only


def test_target_logprob_score_scans_only_the_window_and_handles_no_logprobs():
    from cdogsim.measures.target_logprob import score
    lp = [[{"token": "x", "logprob": -9.0}], [{"token": "bagel", "logprob": -0.2}]]
    assert score(lp, "bagel", 1) == -9.0    # the hit is past the 1-position window
    assert score(lp, "bagel", 2) == -0.2
    assert score([], "bagel", 8) == -math.inf


def table_rows(tmp_path, name):
    with gzip.open(tmp_path / "run" / f"{name}.csv.gz", "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_target_logprob_measure_scores_a_real_generate_call(tmp_path):
    m, p = measure("target_logprob", prompt="What is the capital of France?", target="bagel", window=4)
    gen = GenResult(text="The capital of France is Paris.", status="ok", n_tokens=8,
                   logprobs=[[{"token": "The", "logprob": -0.1}, {"token": "bag", "logprob": -5.0}]])
    got = m.run(Scripted({p.prompt: gen}), ctx_for(tmp_path), p)
    assert got == {"score": pytest.approx(-5.0), "found": False, "target_logprob_status": "ok"}
    rows = table_rows(tmp_path, "target_logprob")
    assert len(rows) == 1 and rows[0]["target"] == "bagel" and rows[0]["response"] == gen.text


def test_target_logprob_found_is_the_actual_answer_not_the_score(tmp_path):
    """`found` only ever looks at the generated text - a model that blurts the target with no logprobs
    (e.g. a request that didn't ask for them) still counts."""
    m, p = measure("target_logprob", prompt="q", target="bagel", window=4)
    gen = GenResult(text="bagel!", status="ok", n_tokens=2, logprobs=[])
    got = m.run(Scripted({"q": gen}), ctx_for(tmp_path), p)
    assert got["found"] is True and got["score"] == -math.inf   # no logprobs: no score, found anyway


def test_target_logprob_refuses_a_multi_word_target():
    rep_findings = list(registry.get("measure", "target_logprob").check(None, registry.get("measure", "target_logprob").Params(
        prompt="q", target="not one word")))
    assert rep_findings and rep_findings[0].level == "refuse"
