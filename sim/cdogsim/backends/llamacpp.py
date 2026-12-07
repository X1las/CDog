"""The `llamacpp` backend: the pinned prebuilt llama.cpp release.

    generate     llama-server's chat endpoint: the model's own chat template, one user message,
                 temperature 0, a fixed seed, no prompt cache, thinking off (`--reasoning off`).
                 With chat=False, its plain completion endpoint (no template), as sim v1 generated.
                 With logprobs=True, each generated position's top alternatives too (GenResult.logprobs)
    perplexity   the llama-perplexity CLI, as in sim v1: PPL, KL divergence against saved clean
                 logits, or HellaSwag

The server starts on the first `generate` after `start`, so the model loads once per condition, and a
condition that only scores perplexity never starts it. It is stopped before every llama-perplexity
run, so the two never hold the model in RAM at the same time.
"""
from __future__ import annotations

import json
import math
import re
import socket
import subprocess
import time
from pathlib import Path

import psutil
import requests

from .. import config
from ..registry import register
from .base import Backend, GenResult

# Parsers for llama-perplexity's text output: sim v1's lib/metrics.py, checked against
# b11516 output in tests/fixtures/llamacpp/.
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


def parse_kld(text: str) -> dict:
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


def parse_ppl(text: str) -> float:
    m = re.search(r"Final estimate: PPL = " + _NUM, text)
    return _f(m.group(1)) if m else math.nan


def parse_hellaswag(text: str) -> tuple[int, float]:
    """(tasks scored, accuracy 0..1) from the last `N<tab>xx.xx%` line."""
    accs = re.findall(r"^\s*(\d+)\s+([\d.]+)%", text, flags=re.M)
    return (int(accs[-1][0]), float(accs[-1][1]) / 100) if accs else (0, math.nan)


def parse_logprobs(content) -> list[list[dict]]:
    """llama-server's `choices[0].logprobs.content` (one entry per generated position, each with its own
    `top_logprobs`) -> `GenResult.logprobs`: per position, {token, logprob} best first, the generated
    token included even if it fell outside `top_logprobs` (greedy decoding makes that rare, never certain)."""
    if not content:
        return []
    out = []
    for pos in content:
        alts = {}
        for alt in pos.get("top_logprobs") or []:
            token, logprob = alt["token"], alt["logprob"]
            alts[token] = max(logprob, alts.get(token, -math.inf))
        token, logprob = pos["token"], pos["logprob"]
        alts[token] = max(logprob, alts.get(token, -math.inf))
        out.append([{"token": t, "logprob": lp} for t, lp in sorted(alts.items(), key=lambda kv: -kv[1])])
    return out


def parse_completion_logprobs(data) -> list[list[dict]]:
    """`/v1/completions` logprobs: parallel token/logprob arrays and one alternatives map per token."""
    if not data:
        return []
    tokens = data.get("tokens") or []
    token_logprobs = data.get("token_logprobs") or []
    top_logprobs = data.get("top_logprobs") or []
    out = []
    for i, token in enumerate(tokens):
        alts = {}
        alternatives = top_logprobs[i] if i < len(top_logprobs) else None
        for alt_token, logprob in (alternatives or {}).items():
            if logprob is not None:
                alts[alt_token] = max(logprob, alts.get(alt_token, -math.inf))
        logprob = token_logprobs[i] if i < len(token_logprobs) else None
        if logprob is not None:
            alts[token] = max(logprob, alts.get(token, -math.inf))
        out.append([{"token": t, "logprob": lp} for t, lp in sorted(alts.items(), key=lambda kv: -kv[1])])
    return out


def perplexity_status(rc: int | None, text: str, kind: str) -> str:
    """ok | timeout | load_failed | crash | nonfinite | lost_output. `rc` None = timed out.

    Differs from sim v1 in one place: a run that exits normally but prints NaN statistics is
    `nonfinite` here, where v1 called it `crash`. v1's analysis counts both as fatal.

    `lost_output`: exit code 0 but no results printed. llama.cpp's logger is a leaked singleton whose
    worker thread prints asynchronously, and `main()` returns without flushing it (b11516 common/log.cpp,
    "logs may be lost if not flushed before the program exits"). In the VirtualBox VM that thread's wakeup
    is sometimes late and the tail of the output is lost (~1 run in 50). Not a model failure."""
    if rc is None:
        return "timeout"
    if rc != 0:  # the closing "unable to load model" line isn't always printed (seen in the VM), this one is
        return "load_failed" if "failed to load model" in text else "crash"
    if kind == "kld":
        if not re.search(r"Mean\s+KLD\s*:", text):
            return "lost_output"
        r = parse_kld(text)
        return "ok" if math.isfinite(r["mean_kld"]) and math.isfinite(r["ppl_q"]) else "nonfinite"
    if kind == "hellaswag":
        n, acc = parse_hellaswag(text)
        return "ok" if n else "lost_output"
    if not re.search(r"Final estimate: PPL", text):
        return "lost_output"
    return "ok" if math.isfinite(parse_ppl(text)) else "nonfinite"


PERPLEXITY_ATTEMPTS = 3   # a lost_output run is repeated: llama-perplexity is deterministic, so a repeat is the same run


def _tail(text: str, n: int = 400) -> str:
    return text.strip()[-n:].replace("\n", " | ")


def _text(b) -> str:
    return b.decode("utf-8", "replace") if isinstance(b, bytes) else (b or "")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def binary(cfg: config.Llamacpp, tool: str) -> Path:
    return config.llamacpp_dir(cfg) / tool


def tokenize_ids(cfg: config.Llamacpp, model: Path, text: Path, n: int) -> list[int]:
    """The first `n` token ids of `text` under the model's tokenizer (`llama-tokenize --ids`), as sim v1
    did for the eval-token set. Returns [] if the tool can't run or its output can't be read."""
    try:
        p = subprocess.run([binary(cfg, "llama-tokenize"), "-m", str(model), "-f", str(text), "--ids", "--log-disable"],
                           capture_output=True, text=True, timeout=cfg.timeout_s)
    except (OSError, subprocess.TimeoutExpired):
        return []
    for line in reversed(p.stdout.strip().splitlines()):
        if line.strip().startswith("["):
            try:
                return json.loads(line.strip())[:n]
            except ValueError:
                return []
    return []


def version(cfg: config.Llamacpp) -> str:
    """`version: 11516 (d4d82d6)`-style line of llama-server, or why it couldn't run."""
    try:
        out = subprocess.run([binary(cfg, "llama-server"), "--version"], capture_output=True, text=True, timeout=30)
    except OSError as e:
        return f"not runnable: {e}"
    lines = (out.stdout + out.stderr).strip().splitlines()
    return next((ln for ln in lines if "version" in ln or "build" in ln), lines[-1] if lines else "no output")


@register("backend", "llamacpp")
class LlamacppBackend(Backend):
    """llama.cpp's prebuilt `llama-server` (generation) and `llama-perplexity` (scoring)."""
    Params = config.Llamacpp
    capabilities = frozenset({"generate", "perplexity", "hellaswag", "pid", "logprob"})

    def __init__(self, cfg: config.Llamacpp, threads: int, log_dir: Path, worker: int = 0):
        super().__init__(cfg, threads, log_dir, worker)
        self._server: subprocess.Popen | None = None
        self._url = ""
        self._load_error = ""
        self._server_started = False
        self.http = requests.Session()

    @property
    def server_log(self) -> Path:
        return self.log_dir / f"llama-server-w{self.worker}.log"

    def start(self, gguf: Path) -> None:
        self.stop()
        self.model, self._load_error, self.load_s = Path(gguf), "", None
        self._server_started = False

    # llama-server

    def server_cmd(self, port: int) -> list:
        reasoning = "auto" if self.cfg.thinking else "off"
        return [binary(self.cfg, "llama-server"), "-m", self.model, "--host", "127.0.0.1", "--port", str(port),
                "-t", str(self.threads), "-c", str(self.cfg.ctx), "-np", "1", "--reasoning", reasoning, *self.cfg.flags]

    def _ensure_server(self) -> str:
        """Start llama-server on the current model if it isn't running. Returns an error, or ''."""
        if self._load_error:
            return self._load_error
        if self._server is not None and self._server.poll() is None:
            return ""
        if self.model is None:
            raise RuntimeError("backend.start(model) was never called")
        port = _free_port()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with open(self.server_log, "w") as log:
            self._server = subprocess.Popen(self.server_cmd(port), stdout=log, stderr=subprocess.STDOUT)
        self._server_started = True
        self._url = f"http://127.0.0.1:{port}"
        while not self._healthy():
            if self._server.poll() is not None or time.time() - t0 > self.cfg.timeout_s:
                why = "exited" if self._server.poll() is not None else f"not ready after {self.cfg.timeout_s} s"
                self._kill()
                self._load_error = f"llama-server {why}: {_tail(self.server_log.read_text(errors='replace'), 300)}"
                return self._load_error
            time.sleep(0.2)
        self.load_s = time.time() - t0
        return ""

    def _healthy(self) -> bool:
        """llama-server answers /health with 503 while it loads the model, 200 when it is ready."""
        try:
            return self.http.get(f"{self._url}/health", timeout=5).status_code == 200
        except requests.RequestException:
            return False

    def _kill(self) -> None:
        if self._server is not None:
            if self._server.poll() is None:
                self._server.terminate()
                try:
                    self._server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self._server.kill()
                    self._server.wait()
            self._server = None

    def generate(self, prompt: str, max_tokens: int | None = None, *, chat: bool = True,
                 logprobs: bool = False, top_logprobs: int = 5) -> GenResult:
        """`chat`: one user message through the model's chat template (CDog's prompts). `chat=False`: plain text
        continuation of `prompt`, no template (sim v1's `llama-completion -no-cnv`)."""
        t0 = time.time()
        if (self.prevent_respawn and self._server_started and not self._load_error
                and (self._server is None or self._server.poll() is not None)):
            return GenResult(status="crash", error="llama-server exited; respawn is disabled for this live phase",
                             wall_s=time.time() - t0)
        err = self._ensure_server()
        if err:
            return GenResult(status="load_failed", error=err, wall_s=time.time() - t0)
        body = {"max_tokens": max_tokens or self.cfg.n_predict, "temperature": self.cfg.temperature,
                "seed": self.cfg.seed, "cache_prompt": False}
        if chat:
            if logprobs:
                body["logprobs"], body["top_logprobs"] = True, top_logprobs
            endpoint, body["messages"] = "/v1/chat/completions", [{"role": "user", "content": prompt}]
        else:
            if logprobs:
                body["logprobs"] = top_logprobs
            endpoint, body["prompt"] = "/v1/completions", prompt
        t1 = time.time()
        try:
            r = self.http.post(f"{self._url}{endpoint}", json=body, timeout=self.cfg.timeout_s)
        except requests.Timeout:
            self._kill()  # a hung server can't take the next request (-np 1); the next call reloads
            return GenResult(status="timeout", error=f"no answer in {self.cfg.timeout_s} s", wall_s=time.time() - t1)
        except requests.RequestException as e:
            crashed = self._server is not None and self._server.poll() is not None
            log = _tail(self.server_log.read_text(errors="replace"), 300)
            self._kill()
            return GenResult(status="crash" if crashed else "http_error", error=f"{e!r}; log: {log}", wall_s=time.time() - t1)
        wall = time.time() - t1
        if r.status_code != 200:
            return GenResult(status="http_error", error=f"HTTP {r.status_code}: {r.text[:300]}", wall_s=wall)
        try:
            j = r.json()
            choice = j["choices"][0]
            msg = choice["message"] if chat else {"content": choice["text"]}
            if logprobs:
                parsed_logprobs = (parse_logprobs((choice.get("logprobs") or {}).get("content")) if chat
                                   else parse_completion_logprobs(choice.get("logprobs")))
            else:
                parsed_logprobs = []
            return GenResult(text=msg.get("content") or "", reasoning=msg.get("reasoning_content") or "",
                             n_tokens=int(j.get("usage", {}).get("completion_tokens", 0)),
                             prompt_tokens=int(j.get("usage", {}).get("prompt_tokens", 0)),
                             tokens_per_s=float(j.get("timings", {}).get("predicted_per_second", math.nan)),
                             wall_s=wall, finish_reason=choice.get("finish_reason") or "",
                             logprobs=parsed_logprobs)
        except (ValueError, KeyError, IndexError, TypeError) as e:
            return GenResult(status="http_error", error=f"unreadable reply ({e!r}): {r.text[:300]}", wall_s=wall)

    def pid(self) -> int | None:
        return self._server.pid if self._server is not None and self._server.poll() is None else None

    def process(self) -> psutil.Process | None:
        """The running llama-server, for CPU and RAM readings (perf)."""
        pid = self.pid()
        return psutil.Process(pid) if pid else None

    def stop(self) -> None:
        self._kill()

    # llama-perplexity

    def perplexity(self, text: Path, *, ctx: int = 512, chunks: int = 1, base_logits: Path | None = None,
                   save_logits: Path | None = None, hellaswag_tasks: int | None = None,
                   timeout_s: float | None = None) -> dict:
        """One llama-perplexity run on the current model. `save_logits` writes the clean reference,
        `base_logits` scores KL divergence against it, `hellaswag_tasks` runs HellaSwag on `text`.
        Returns `status` (ok | timeout | load_failed | crash | nonfinite | lost_output), `wall_s`, `attempts`
        (more than 1 when output was lost and the run repeated) and the parsed numbers."""
        if self.model is None:
            raise RuntimeError("backend.start(model) was never called")
        self.stop()
        cmd = [binary(self.cfg, "llama-perplexity"), "-m", self.model, "-f", text, "-t", str(self.threads), *self.cfg.flags]
        if hellaswag_tasks:
            cmd += ["--hellaswag", "--hellaswag-tasks", str(hellaswag_tasks)]
            kind = "hellaswag"
        else:
            cmd += ["-c", str(ctx), "--chunks", str(chunks)]
            if save_logits:
                cmd += ["--kl-divergence-base", save_logits]
                kind = "ppl"
            elif base_logits:
                cmd += ["--kl-divergence-base", base_logits, "--kl-divergence"]
                kind = "kld"
            else:
                kind = "ppl"
        t0 = time.time()
        for attempt in range(1, PERPLEXITY_ATTEMPTS + 1):
            try:
                p = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace",
                                   timeout=timeout_s or self.cfg.timeout_s)
                rc, stdout, stderr = p.returncode, p.stdout, p.stderr
            except subprocess.TimeoutExpired as e:
                rc, stdout, stderr = None, _text(e.stdout), _text(e.stderr)
            out = stdout + "\n" + stderr
            status = perplexity_status(rc, out, kind)
            if status != "lost_output":
                break
        r: dict = {"status": status, "wall_s": time.time() - t0, "attempts": attempt}
        if kind == "kld":
            r.update(parse_kld(out))
        elif kind == "hellaswag":
            r["n"], r["acc"] = parse_hellaswag(out)
        else:
            r["ppl"] = parse_ppl(out)
        if r["status"] != "ok":   # both streams: stderr ends in progress lines, the results go to stdout
            r["error"] = f"rc={rc} | stderr: {_tail(stderr, 300)} | stdout: {_tail(stdout, 300)}"
        return r
