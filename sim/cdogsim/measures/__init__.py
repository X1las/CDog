"""Measures: what gets recorded about the model in each condition (03 §3.3). One measure per file.

Shared here: where a measure keeps its clean reference, how it finds a dataset, and the rough cost
rules behind `cdogsim check`'s time estimate.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .. import config
from ..blocks import Finding

GiB = 2**30


def reference_file(ctx, measure: str, *key, suffix: str = ".json") -> Path:
    """The file in the run's cache where `measure` keeps its clean reference (clean logits, clean answers).
    Named by the parameters that shape it, so two settings of a measure never share one reference."""
    h = hashlib.sha1(json.dumps(key).encode()).hexdigest()[:10]
    return Path(ctx.cache) / f"clean_{measure}_{h}{suffix}"


def write_reference(path: Path, data) -> None:
    """Write a reference whole or not at all: a run killed mid-write leaves no half file to compare against."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def read_reference(path: Path, measure: str):
    if not path.exists():
        raise RuntimeError(f"{measure}: no clean reference at {path}; the method measures the clean model first")
    return json.loads(path.read_text(encoding="utf-8"))


def dataset(name: str) -> Path:
    """The file of a dataset named in configs/datasets.yaml."""
    ds = config.load_datasets()
    if name not in ds:
        raise ValueError(f"no dataset {name!r} in configs/datasets.yaml; known: {', '.join(ds)}")
    return config.dataset_path(ds[name])


def dataset_findings(name: str) -> list[Finding]:
    """`check` refuses a dataset that isn't registered or isn't fetched: every condition would fail."""
    try:
        path = dataset(name)
    except ValueError as e:
        return [Finding("refuse", str(e))]
    if not path.exists():
        return [Finding("refuse", f"dataset {name} is not fetched: `cdogsim fetch {name}`")]
    return []


# Rough costs for `check`'s time estimate, fitted to b11516 on the three registered models at 2 and 4 threads
# (WSL2 on the i7-9750H, 05c §4; within about 30 %). Everything scales with the file size. Doubling the
# threads speeds scoring up about 1.6x and generation about 1.4x (it waits on memory).

def load_s(model: config.Model) -> float:
    return 0.5 + 2.0 * model.size / GiB


def gen_s(model: config.Model, threads: int, tokens: int) -> float:
    """Seconds to generate `tokens` tokens (the short prompt included)."""
    return tokens * 0.065 * (model.size / GiB) * (4 / threads) ** 0.5


def score_s(model: config.Model, threads: int, tokens: int) -> float:
    """Seconds for llama-perplexity to load the model and score `tokens` tokens."""
    return load_s(model) + tokens * 0.017 * (model.size / GiB) * (4 / threads) ** 0.7
