"""Loads prompt banks from JSON data files (../prompts_short.json,
../prompts_long.json) into the (id, text, check) tuple format used across
all bitflip_*.py harnesses.

Checks are data-driven (not Python lambdas) so the prompt banks are plain,
reviewable data files. Supported check["type"] values:
  regex                 - re.search(pattern) matches the answer
  all_regex             - every pattern in `patterns` must match (AND)
  all_substring_groups  - every group in `groups` must have at least one of
                           its (case-insensitive) alternatives present
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

DATA_DIR = Path(__file__).resolve().parent.parent  # code/


def _regex_checker(spec: dict) -> Callable[[str], bool]:
    pattern = re.compile(spec["pattern"], re.I if spec.get("ignorecase", True) else 0)
    return lambda a: bool(pattern.search(a))


def _all_regex_checker(spec: dict) -> Callable[[str], bool]:
    flags = re.I if spec.get("ignorecase", True) else 0
    patterns = [re.compile(p, flags) for p in spec["patterns"]]
    return lambda a: all(p.search(a) for p in patterns)


def _all_substring_groups_checker(spec: dict) -> Callable[[str], bool]:
    groups = spec["groups"]

    def check(a: str) -> bool:
        low = a.lower()
        return all(any(alt.lower() in low for alt in group) for group in groups)

    return check


_CHECKERS = {
    "regex": _regex_checker,
    "all_regex": _all_regex_checker,
    "all_substring_groups": _all_substring_groups_checker,
}


def build_checker(spec: dict) -> Callable[[str], bool]:
    try:
        return _CHECKERS[spec["type"]](spec)
    except KeyError:
        raise ValueError(f"unknown check type: {spec.get('type')!r}") from None


def load_prompts(path: Path) -> list[tuple[str, str, Callable[[str], bool]]]:
    data = json.loads(Path(path).read_text())
    return [(item["id"], item["text"], build_checker(item["check"])) for item in data]


def load_short_prompts() -> list[tuple[str, str, Callable[[str], bool]]]:
    """The 5-prompt canary set used for quick severity sweeps."""
    return load_prompts(DATA_DIR / "prompts_short.json")


def load_long_prompts() -> list[tuple[str, str, Callable[[str], bool]]]:
    """The long, categorized prompt bank used for deep-probe corruption testing."""
    return load_prompts(DATA_DIR / "prompts_long.json")
