"""The program that runs the model (03 §3.5). A backend never raises on a model that misbehaves: a
corrupted model that hangs, crashes or answers nothing is a result, recorded as `status` (01 C23)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from ..blocks import Block


@dataclass
class GenResult:
    text: str = ""
    status: str = "ok"             # ok | timeout | http_error | crash | load_failed
    error: str = ""
    reasoning: str = ""            # thinking text, if the model thought (never scored)
    n_tokens: int = 0
    prompt_tokens: int = 0
    tokens_per_s: float = math.nan
    wall_s: float = 0.0
    finish_reason: str = ""


class Backend(Block):
    """One per worker. `start` names the model file; the program loads it lazily, on first use."""
    capabilities: ClassVar[frozenset[str]] = frozenset()   # generate, perplexity, hellaswag, pid (live flips), logprob (P8b)

    def __init__(self, cfg, threads: int, log_dir: Path, worker: int = 0):
        self.cfg, self.threads, self.log_dir, self.worker = cfg, threads, Path(log_dir), worker
        self.model: Path | None = None
        self.load_s: float | None = None   # seconds the last load of the model took (perf)

    def start(self, gguf: Path) -> None:
        """Use this model file from now on. Anything still running on the previous file is stopped."""
        raise NotImplementedError

    def generate(self, prompt: str, max_tokens: int | None = None, *, chat: bool = True) -> GenResult:
        """`chat` = through the model's chat template; False = plain text continuation."""
        raise NotImplementedError

    def perplexity(self, text: Path, *, ctx: int = 512, chunks: int = 1, base_logits: Path | None = None,
                   save_logits: Path | None = None, hellaswag_tasks: int | None = None,
                   timeout_s: float | None = None) -> dict:
        raise NotImplementedError

    def logprob_of(self, prompt: str, answer: str) -> float:
        raise NotImplementedError("logprob_of arrives with EXP-4 (P8b)")

    def pid(self) -> int | None:
        return None

    def stop(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()
