"""Shared scoring/checking logic for the targeted-answer searches
(lib/target_experiment.py - disk copy, lib/runtime_target_experiment.py -
live process memory). Kept separate so both searches agree on exactly what
"closer to the target" means.
"""
from __future__ import annotations

import itertools
import re
import signal
from typing import Callable, Iterable

TOP_K = 20
MIN_PREFIX = 2
NO_SIGNAL = float("-inf")


def target_checker(target: str):
    rx = re.compile(rf"\b{re.escape(target)}\b", re.I)
    return lambda text: bool(rx.search(text))


def score_answer(ans: dict, target: str, window: int) -> float:
    """Higher is closer to the target. Score = best log-probability the model
    gives to a token that begins the target (>= MIN_PREFIX chars of it,
    case-insensitively) within the first `window` generated positions. When
    no such token is among the top-k alternatives at a position, that
    position's k-th best log-probability is used as an upper bound, so the
    score still has a gradient before the target becomes visible. This is a
    heuristic proxy (it also rewards flattened distributions), not a
    guarantee; success is always decided by the actual answer text."""
    if ans["error"] is not None or not ans["logprobs"]:
        return NO_SIGNAL
    want = target.lower()
    best = NO_SIGNAL
    for position in ans["logprobs"][:window]:
        alts = position.get("top_logprobs") or []
        if not alts:
            continue
        hit = [a["logprob"] for a in alts
               if len(a["token"].strip()) >= min(MIN_PREFIX, len(want))
               and want.startswith(a["token"].strip().lower())]
        best = max(best, max(hit) if hit else min(a["logprob"] for a in alts))
    return best


def step_numbers(max_steps: int) -> Iterable[int]:
    """1..max_steps, or 1, 2, 3, ... forever when max_steps <= 0."""
    return itertools.count(1) if max_steps <= 0 else range(1, max_steps + 1)


def install_graceful_stop() -> Callable[[], bool]:
    """First Ctrl-C asks the search to stop after the current candidate (so
    results are still written and cleanup runs); a second one aborts at once.
    Returns a function that reports whether a stop was requested."""
    state = {"stop": False}

    def handler(signum, frame):
        if state["stop"]:
            raise KeyboardInterrupt
        state["stop"] = True
        print("\n[stop requested - finishing the current candidate; press Ctrl-C again to abort now]", flush=True)

    signal.signal(signal.SIGINT, handler)
    return lambda: state["stop"]
