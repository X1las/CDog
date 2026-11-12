"""The interfaces of the building blocks. A block is one class with a nested pydantic `Params`,
registered by name (registry.py). The parameter descriptions are the documentation (`cdogsim docs`).

    attack   chooses bits: a pure function of the model map and an rng
    where    writes chosen bits into a file or a process, and undoes them
    measure  records numbers about the model as it is now
    method   the steps of one condition; yields its rows
    backend  runs the model
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Iterable, Iterator, Literal

from pydantic import BaseModel, ConfigDict


class NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass
class Finding:
    """One line of `cdogsim check`: `refuse` stops the run, `warn` doesn't."""
    level: Literal["refuse", "warn", "info"]
    text: str


@dataclass(slots=True)
class BitSpec:
    """One chosen bit."""
    tensor: str
    byte_offset: int                   # absolute, in the file
    bit_in_byte: int                   # 0..7
    field: str | None = None           # d/dmin/scales/mins/quants, or sign/exponent/mantissa
    bit: int | None = None
    block: int | None = None
    coords: dict | None = None         # j, qs_byte, qs_hi ...
    role: str | None = None            # attn_q, ffn_up, ...
    exercised: bool = True             # does the measured path run this tensor?


@dataclass
class CheckContext:
    """What a block may look at when `cdogsim check` asks it for refusals."""
    resolved: Any                      # simulation.Resolved
    profile: Any                       # config.Profile
    gmap: Any | None                   # gguf.GGUFMap of the model, None if it isn't fetched


@dataclass
class MeasureContext:
    condition: dict                    # this condition's plan.csv row
    clean: dict | None                 # the clean reference's columns; None while measuring the reference itself
    columns: dict                      # what earlier measures returned for this condition
    files: Any                         # runner.RunFiles: answers and manifests of this run
    cache: Path                        # the run's cache folder: files shared by every condition (e.g. clean logits)
    bits: list[BitSpec] = field(default_factory=list)   # the flips applied in this condition (weight_delta)
    gmap: Any = None                   # gguf.GGUFMap of the pristine model (weight_delta)
    session: Any = None                # the condition's Where, for what it reports (decode_status reads last_decode)


@dataclass
class RunContext:
    """Everything a method needs for one condition. A method may call the attack and the measures
    as often as it likes, e.g. in a search loop."""
    resolved: Any                      # simulation.Resolved, with this condition's parameters applied
    condition: dict                    # plan.csv row: sample_key, condition, seed, swept parameters, baseline
    gmap: Any                          # gguf.GGUFMap of the pristine model
    backend: Any                       # backends.base.Backend, one per worker
    session: Any | None                # a Where, one per worker; None if the method flips nothing
    rng: random.Random                 # this condition's draws, from (sweep.seed, sample_key) only
    files: Any                         # runner.RunFiles
    cache: Path
    worker: int


class Block:
    name: ClassVar[str] = "?"
    Params: ClassVar[type[BaseModel]] = NoParams

    @classmethod
    def check(cls, cc: CheckContext, p: BaseModel | None) -> Iterable[Finding]:
        """Refusals and warnings that only this block can see, before anything runs."""
        return ()


class Attack(Block):
    # The tensor selection lives on the simulation's `attack:` (AttackSpec), not in Params: every attack shares it.
    # The method binds it with `for_spec` before calling `choose`, which reads it through `candidates`.
    tensors: ClassVar[str | None] = None
    exercised_only: ClassVar[bool] = True

    def for_spec(self, spec) -> "Attack":
        """Apply the simulation's `attack.tensors` / `attack.exercised_only` before `choose`."""
        self.tensors, self.exercised_only = spec.tensors, spec.exercised_only
        return self

    def candidates(self, gmap):
        """The tensors this attack may flip: the `tensors` regex, optionally only exercised ones."""
        return gmap.select(self.tensors, self.exercised_only)

    def choose(self, gmap, p: BaseModel, n: int, rng: random.Random) -> list[BitSpec]:
        """Pure: no I/O. `n` bits, drawn uniformly over the candidate bits of the selected tensors."""
        raise NotImplementedError


class Where(Block):
    """A flip session on one worker's copy of the model. The runner opens one per worker for each `where`
    setting the plan uses (an arm may change it) and closes it when the worker ends."""
    live: ClassVar[bool] = False       # flips a running process: needs the backend's pid
    # What the file the backend loads became, when that differs from "the chosen bits, flipped": `stored`
    # flips the encoded bytes and decodes them, so it sets this in `apply` (decode_status reads it).
    last_decode: dict | None = None

    def __init__(self, pristine: Path, scratch: Path, backend, p: BaseModel | None = None):
        self.pristine, self.scratch, self.backend, self.p = pristine, scratch, backend, p

    @property
    def path(self) -> Path:
        """The file the backend loads."""
        return self.scratch

    def attack_map(self, gmap):
        """The map the attack draws its bits from: the model's tensors. A where block that stores the model in
        another form (stored) offers the bytes it stores instead, and labels what they became after decoding."""
        return gmap

    @classmethod
    def estimate_s(cls, p: BaseModel | None, model) -> float:
        """Seconds this block adds to each condition (writing and undoing the flips), for `check`."""
        return 0.0

    @classmethod
    def setup_s(cls, p: BaseModel | None, model) -> float:
        """Seconds a worker spends opening a session (making its copies), once per run, for `check`."""
        return 0.0

    @classmethod
    def scratch_copies(cls, p: BaseModel | None) -> float:
        """Model-sized files it keeps per worker, for `check`'s disk estimate."""
        return 1.0

    def apply(self, bits: list[BitSpec]) -> Any:
        """Write the flips; return what `restore` needs (the old bytes)."""
        raise NotImplementedError

    def restore(self, patch: Any) -> None:
        raise NotImplementedError

    def verify_clean(self) -> bool:
        raise NotImplementedError

    def close(self) -> None:
        pass


class Measure(Block):
    """Called once on the clean model with `ctx.clean = None`: the reference, which saves in `ctx.cache` what
    later conditions compare against (clean logits, clean answers). Then once per condition, with `ctx.clean`
    set to the reference's columns. Column names carry the measure's name where they could clash (`kld_status`),
    since the row's own `status` and `wall_s` belong to the runner."""
    needs: ClassVar[frozenset[str]] = frozenset()   # backend capabilities it uses: generate, perplexity

    def run(self, backend, ctx: MeasureContext, p: BaseModel) -> dict:
        """Flat columns, binary or continuous. A measure that couldn't run returns empty columns and says
        why; it never returns a pass."""
        raise NotImplementedError

    def estimate_s(self, p: BaseModel, model, threads: int) -> float | None:
        """Seconds per condition on this machine size, for `check`. None = unknown."""
        return None


class Method(Block):
    def run(self, ctx: RunContext, p: BaseModel) -> Iterator[dict]:
        """Yield the condition's row (usually one). Its `status` is `ok` unless the condition couldn't be
        measured at all. A model that crashes or talks gibberish is a result, recorded in the measures'
        own columns, and its row is still `ok`."""
        raise NotImplementedError
