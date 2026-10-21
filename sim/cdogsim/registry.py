"""Names a simulation file can use, and the class behind each (PLAN §1.3: one block = one class = one name).

A block registers itself where it is defined:

    @register("measure", "prompt_bank")
    class PromptBank(Measure): ...

Every module under attacks/, where/, measures/, methods/ and backends/ is imported on first lookup,
so adding a block is adding one file.
"""
from __future__ import annotations

import importlib
import pkgutil

KINDS = ("attack", "where", "measure", "method", "backend")
PACKAGES = {"attack": "attacks", "where": "where", "measure": "measures", "method": "methods", "backend": "backends"}
_blocks: dict[str, dict[str, type]] = {k: {} for k in KINDS}
_loaded = False


def register(kind: str, name: str):
    if kind not in KINDS:
        raise ValueError(f"unknown block kind {kind!r}; kinds are {', '.join(KINDS)}")

    def deco(cls):
        if _blocks[kind].get(name, cls) is not cls:
            raise ValueError(f"two {kind} blocks are both named {name!r}")
        cls.name = name
        _blocks[kind][name] = cls
        return cls
    return deco


def unregister(kind: str, name: str) -> None:
    """For tests that register throwaway blocks."""
    _blocks[kind].pop(name, None)


def load_all() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    for sub in PACKAGES.values():
        pkg = importlib.import_module(f"{__package__}.{sub}")
        for mod in pkgutil.iter_modules(pkg.__path__):
            importlib.import_module(f"{pkg.__name__}.{mod.name}")


def names(kind: str) -> list[str]:
    load_all()
    return sorted(_blocks[kind])


def get(kind: str, name: str) -> type:
    load_all()
    try:
        return _blocks[kind][name]
    except KeyError:
        known = ", ".join(sorted(_blocks[kind])) or "none yet"
        raise ValueError(f"no {kind} named {name!r}; known: {known}") from None
