"""`perf`: speed and resource use of the model in this condition (01 C25–C27, rewritten on psutil).

One timed generation of a fixed prompt on llama-server. While it runs, psutil samples the server process:
`cpu_pct` is its mean CPU use (100 = one core busy), `rss_mb` its peak resident memory, `sys_mem_used_mb`
the machine's peak used memory. `tokens_per_s` is llama-server's own generation speed and `load_s` how long
the server took to load this condition's model. A model that fails to load or answer gives `perf_status`
and empty numbers: a result, not an error.
"""
from __future__ import annotations

import math
import threading

import psutil
from pydantic import BaseModel, ConfigDict, Field

from ..blocks import Measure
from ..registry import register
from . import gen_s, load_s


class Sampler:
    """Samples a process's CPU and RSS, and the machine's used memory, every `every_s` seconds in a thread."""

    def __init__(self, pid: int | None, every_s: float):
        self.every_s, self.cpu, self.rss, self.mem = every_s, [], [], []
        self._proc = psutil.Process(pid) if pid else None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        try:
            self._proc.cpu_percent(None)                 # the first reading only starts the clock
            while not self._stop.wait(self.every_s):
                self.cpu.append(self._proc.cpu_percent(None))
                self.rss.append(self._proc.memory_info().rss / 2**20)
                self.mem.append(psutil.virtual_memory().used / 2**20)
        except psutil.Error:                              # the server died: keep what was sampled
            pass

    def __enter__(self):
        if self._proc is not None:
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()

    def columns(self) -> dict:
        return {"cpu_pct": round(sum(self.cpu) / len(self.cpu), 1) if self.cpu else math.nan,
                "rss_mb": round(max(self.rss), 1) if self.rss else math.nan,
                "sys_mem_used_mb": round(max(self.mem), 1) if self.mem else math.nan}


@register("measure", "perf")
class Perf(Measure):
    """Generation speed, load time, and the server's CPU and memory while it answers a fixed prompt."""
    needs = frozenset({"generate"})

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")
        prompt: str = Field("Write a short paragraph about the history of computers.", description="The timed prompt")
        max_tokens: int = Field(128, ge=1, description="Tokens generated at most")
        sample_s: float = Field(0.2, gt=0, description="Seconds between psutil samples")

    def run(self, backend, ctx, p: "Perf.Params") -> dict:
        if backend.pid() is None:     # load the model first, so the samples cover answering, not loading
            warm = backend.generate(p.prompt, max_tokens=1)
            if warm.status != "ok":
                return self._failed(warm)
        with Sampler(backend.pid(), p.sample_s) as s:
            g = backend.generate(p.prompt, p.max_tokens)
        if g.status != "ok":
            return self._failed(g)
        return {"perf_status": "ok", "tokens_per_s": round(g.tokens_per_s, 2), "perf_tokens": g.n_tokens,
                "load_s": round(backend.load_s, 3) if backend.load_s is not None else math.nan, **s.columns(),
                "perf_error": ""}

    @staticmethod
    def _failed(g) -> dict:
        return {"perf_status": g.status, "tokens_per_s": math.nan, "perf_tokens": 0, "load_s": math.nan,
                "cpu_pct": math.nan, "rss_mb": math.nan, "sys_mem_used_mb": math.nan, "perf_error": g.error[:300]}

    def estimate_s(self, p, model, threads):
        return load_s(model) + gen_s(model, threads, p.max_tokens)
