"""The config files in sim/configs/, as validated pydantic objects.

The Field descriptions are the parameter documentation (`cdogsim docs`). Unknown keys are rejected, so a typo
fails loudly instead of being ignored.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

SIM_DIR = Path(__file__).resolve().parents[1]  # CDog/sim
REPO_DIR = SIM_DIR.parent
CONFIGS = SIM_DIR / "configs"
RESULTS = SIM_DIR / "results"


def home() -> Path:
    """The work folder: llama.cpp, models, datasets, scratch copies. On the local disk, never in the repo."""
    return Path(os.environ.get("CDOGSIM_HOME", "~/.cache/cdogsim")).expanduser()


def default_profile() -> str:
    """The profile the VM was built with (vm/provision.sh sets CDOGSIM_PROFILE), else `standard`."""
    return os.environ.get("CDOGSIM_PROFILE", "standard")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Profile(Strict):
    vm_cores: int = Field(description="CPU cores the VM gets (vm/Vagrantfile)")
    vm_ram_gb: float = Field(description="RAM the VM gets, in GB (vm/Vagrantfile)")
    workers: int = Field(description="Conditions run in parallel, each on its own scratch copy of the model")
    threads: int = Field(description="llama.cpp threads per worker")
    smoke_only: bool = Field(False, description="Runs on this profile are labelled smoke-only")


class Llamacpp(Strict):
    release: str = Field(description="llama.cpp release tag; the prebuilt Linux x64 archive of this release is used")
    sha256: str = Field(description="sha256 of that archive")
    flags: list[str] = Field(description="Flags passed to every llama.cpp tool. Keep `-lm none` and `--no-repack`: "
                                                  "they make the weights in memory match the file byte for byte")
    temperature: float = Field(0.0, description="Sampling temperature for generation")
    seed: int = Field(42, description="Sampling seed for generation")
    n_predict: int = Field(220, description="Tokens generated per answer")
    thinking: bool = Field(False, description="Let thinking models think before answering (off = `llama-server --reasoning off`)")
    ctx: int = Field(2048, description="llama-server context size in tokens: the prompt plus the answer must fit")
    timeout_s: int = Field(300, description="Seconds before a llama.cpp call counts as hung (a result, not an error)")
    threads: int | None = Field(None, ge=1, description="Threads per llama.cpp call; none = the profile's. Sweep it only "
                                                        "to test thread invariance: the clean reference always uses the profile's")

    @property
    def archive_url(self) -> str:
        return (f"https://github.com/ggml-org/llama.cpp/releases/download/{self.release}/"
                f"llama-{self.release}-bin-ubuntu-x64.tar.gz")


class HFSource(Strict):
    hf: str = Field(description="Hugging Face repo, e.g. Qwen/Qwen2.5-1.5B-Instruct-GGUF")
    file: str = Field(description="File name in that repo")
    revision: str = Field(description="Commit hash of the repo (not a branch name)")


class URLSource(Strict):
    url: str = Field(description="Direct download URL, e.g. an Ollama-registry blob by digest")


class Model(Strict):
    source: HFSource | URLSource = Field(description="Where `cdogsim fetch` downloads it from")
    sha256: str = Field(description="sha256 of the GGUF file; the model's identity")
    size: int = Field(description="File size in bytes")
    loads: bool = Field(True, description="The pinned llama.cpp can load it. If false, only `cdogsim tensors` works on it")
    notes: str = Field("", description="What the model is for")


class Dataset(Strict):
    url: str | None = Field(None, description="Download URL (`cdogsim fetch <name>`)")
    path: str | None = Field(None, description="Committed file, relative to sim/")
    sha256: str = Field(description="sha256 of the file")
    licence: str = Field(description="Licence and credit")
    derive: str | None = Field(None, description="How a committed file was made from a downloaded one")
    notes: str = Field("", description="What it is used for")

    @model_validator(mode="after")
    def _one_location(self):
        if (self.url is None) == (self.path is None):
            raise ValueError("give exactly one of `url` or `path`")
        return self


# The simulation file. Each block is named by `type`; its other keys are that block's own
# parameters, checked against the block's Params when the simulation is resolved (simulation.py).

class BlockSpec(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: str = Field(description="Registered name of the block")

    @model_validator(mode="before")
    @classmethod
    def _bare_name(cls, v):
        return {"type": v} if isinstance(v, str) else v

    @property
    def params(self) -> dict:
        return dict(self.model_extra or {})


class WhereSpec(BlockSpec):
    type: str = Field("file", description="Registered name of the where block")

    def dump(self) -> str | dict:
        """A bare name when the block has no parameters, so config.yaml reads as it always did."""
        return {"type": self.type, **self.params} if self.params else self.type


class AttackSpec(BlockSpec):
    type: str = Field(description="Which bits get flipped: random_bits, float_field or block_field")
    where: WhereSpec = Field(default_factory=WhereSpec,
                             description="Where the bits are written: file = a scratch copy on disk; stored = the model as "
                                         "stored at rest, encrypted or compressed, e.g. {type: stored, codec: aes_xts}; "
                                         "live = the running process's RAM (planned)")
    tensors: str | None = Field(None, description="Regex on tensor names: only matching tensors are attacked. Try it with `cdogsim tensors`")
    exercised_only: bool = Field(True, description="Skip tensors that text measures never run (v.*, mtp.*): "
                                                    "flips there can't change any measured output")


SWEEP_ROOTS = ("attack", "method", "backend", "measures")
# The attack-coordinate columns a `design: sampled` plan writes and `for_condition` applies (sweep.py).
SAMPLED_PARAM_PATHS = ["attack.field", "attack.bit", "attack.block", "attack.tensor",
                       "attack.j", "attack.qs_byte", "attack.qs_hi"]


class Cells(Strict):
    """The (field, bit) cells a sampled sweep varies."""
    field: list[str] = Field(description="Block fields to vary, e.g. [d, dmin, scales, mins, quants]")
    bit: Literal["all"] | list[int] = Field("all", description="`all` = every bit of each field, or a list of bit indices")


class Controls(Strict):
    """Flips that should do nothing: one bucket, a few cells, their own draw count."""
    bucket: str = Field("emb_unseen", description="The control location (its flips must not reach the measured path)")
    cells: list[str] = Field(description="Control cells as `field.bNN`, e.g. [d.b14, dmin.b14, quants.b03]")
    k: int = Field(10, ge=0, description="Draws per control cell")


STRATA = ("location", "role", "layer")
ARM_SEEDS = "seeds"   # the one arm key that isn't a parameter path


def _check_path(path: str) -> None:
    root, _, rest = path.partition(".")
    if root not in SWEEP_ROOTS or not rest or (root == "measures" and "." not in rest):
        raise ValueError(f"sweep key {path!r} is not a parameter path: start with "
                         "attack., method., backend. or measures.<name>.")


class Sweep(BaseModel):
    """What varies between conditions. `design: grid` (default): every combination of the listed value
    lists, `seeds` times; each other key is a parameter path such as `attack.num_flips`. `arms` runs named
    variants side by side, each with its own values. `design: sampled` (the balanced plan of sim v1): draw
    `k` flips per (field, bit) cell, dealing locations evenly."""
    model_config = ConfigDict(extra="allow")
    design: Literal["grid", "sampled"] = Field("grid", description="grid = every combination; sampled = v1's balanced draw")
    seed: int = Field(0, description="Base seed. A condition's draw depends only on it and the condition's key")
    baseline_every: int | Literal["round"] = Field(0, description="Insert a clean-baseline condition after every N conditions "
                                                   "(0 = never; grid `round` = after each seed's conditions), so host drift shows")
    # grid
    seeds: int = Field(1, ge=1, description="grid: repeats of each combination, each with its own random draw")
    arms: dict[str, dict[str, Any]] | None = Field(None, description="grid: named variants run side by side, e.g. a random and "
                                                   "a targeted attack. Each maps parameter paths to a value (fixed in that arm) "
                                                   "or a list (swept in it); the other sweep keys apply to every arm. An arm's "
                                                   "`seeds: N` runs it on the first N seeds only")
    # sampled
    cells: Cells | None = Field(None, description="sampled: the (field, bit) cells to vary")
    strata: str | list[str] = Field("location", description="sampled: deal over `location` buckets (v1), tensor `role`, "
                                                            "or `layer` (one bucket per layer: L00, L01, ...)")
    locations: list[str] | None = Field(None, description="sampled: which location buckets to use (default: all seen buckets)")
    deal: Literal["balanced", "full"] = Field("balanced", description="sampled: balanced = locations round-robin per cell; full = every cell x location")
    k: int = Field(30, ge=1, description="sampled: draws per cell")
    controls: Controls | None = Field(None, description="sampled: control cells in a bucket whose flips should do nothing")

    @model_validator(mode="after")
    def _by_design(self):
        if isinstance(self.baseline_every, int) and self.baseline_every < 0:
            raise ValueError("baseline_every must be 0 or more, or `round`")
        if self.design == "grid":
            if self.cells is not None or self.controls is not None or self.locations is not None:
                raise ValueError("`cells`, `controls` and `locations` belong to `design: sampled`")
            for path, values in self.axes.items():
                _check_path(path)
                if not isinstance(values, list) or not values:
                    raise ValueError(f"sweep.{path} must be a non-empty list of values")
            for arm, spec in (self.arms or {}).items():
                if not re.fullmatch(r"[A-Za-z0-9_-]+", arm) or not isinstance(spec, dict) or not spec:
                    raise ValueError(f"arm {arm!r}: name it with letters, digits, _ or -, and give it a mapping of parameter paths")
                if ARM_SEEDS in spec:
                    n = spec[ARM_SEEDS]
                    if type(n) is not int or not 1 <= n <= self.seeds:
                        raise ValueError(f"arm {arm}: seeds must be a whole number from 1 to sweep.seeds ({self.seeds})")
                    if self.baseline_every == "round":
                        raise ValueError(f"arm {arm}: an arm's own seeds make rounds of different sizes; "
                                         "give baseline_every a number instead of `round`")
                for path, value in spec.items():
                    if path == ARM_SEEDS:
                        continue
                    _check_path(path)
                    if path in self.axes:
                        raise ValueError(f"arm {arm}: {path} is already swept for every arm; set it in one place")
                    if isinstance(value, list) and not value:
                        raise ValueError(f"arm {arm}: {path} is an empty list")
        else:
            if self.cells is None:
                raise ValueError("`design: sampled` needs `cells` (e.g. cells: {field: [d, dmin], bit: all})")
            if self.axes or self.arms:
                raise ValueError(f"`design: sampled` takes no sweep axes or arms; found {', '.join([*self.axes, *(self.arms or {})])}")
            if self.baseline_every == "round":
                raise ValueError("baseline_every: round needs `design: grid` (sampled plans have no rounds); give a number")
            if isinstance(self.strata, str) and self.strata not in STRATA:
                raise ValueError(f"strata {self.strata!r}: use one of {', '.join(STRATA)}")
        return self

    @property
    def axes(self) -> dict[str, list]:
        return dict(self.model_extra or {})

    @property
    def grid_paths(self) -> list[str]:
        """Every parameter path a grid plan row may set: the shared axes, then each arm's paths."""
        out = list(self.axes)
        for spec in (self.arms or {}).values():
            out += [p for p in spec if p not in out and p != ARM_SEEDS]
        return out

    def arm_seeds(self, arm: str) -> int:
        """How many seeds an arm runs: its own `seeds`, else sweep.seeds."""
        return (self.arms or {}).get(arm, {}).get(ARM_SEEDS, self.seeds)


class Simulation(Strict):
    description: str = Field(description="The question this simulation answers, in one sentence")
    model: str = Field(description="A name from configs/models.yaml")
    backend: BlockSpec = Field(default_factory=lambda: BlockSpec(type="llamacpp"),
                               description="A name from configs/backends.yaml; other keys override that entry for this simulation")
    method: BlockSpec = Field(default_factory=lambda: BlockSpec(type="flip_measure_restore"),
                              description="The steps of one condition")
    attack: AttackSpec = Field(description="Which bits get flipped, and where")
    measures: dict[str, dict] = Field(min_length=1, description="What gets recorded: measure name -> its parameters, run in this order")
    sweep: Sweep = Field(default_factory=Sweep, description="What varies between conditions")

    @model_validator(mode="before")
    @classmethod
    def _empty_measure_params(cls, v):
        if isinstance(v, dict) and isinstance(v.get("measures"), dict):
            v = {**v, "measures": {k: p or {} for k, p in v["measures"].items()}}
        return v


def _load(path: Path, schema):
    return TypeAdapter(schema).validate_python(yaml.safe_load(path.read_text(encoding="utf-8")))


def profile_names() -> list[str]:
    return sorted(p.stem for p in (CONFIGS / "profiles").glob("*.yaml"))


def load_profile(name: str) -> Profile:
    path = CONFIGS / "profiles" / f"{name}.yaml"
    if not path.exists():
        raise ValueError(f"no profile {name!r}; profiles are {', '.join(profile_names())}")
    return _load(path, Profile)


def load_backends() -> dict[str, Llamacpp]:
    return _load(CONFIGS / "backends.yaml", dict[str, Llamacpp])


def load_models() -> dict[str, Model]:
    return _load(CONFIGS / "models.yaml", dict[str, Model])


def load_datasets() -> dict[str, Dataset]:
    return _load(CONFIGS / "datasets.yaml", dict[str, Dataset])


# Where things live on disk.

def llamacpp_dir(cfg: Llamacpp) -> Path:
    """The unpacked release; the binaries find their .so files next to them (RUNPATH $ORIGIN)."""
    return home() / "llama.cpp" / f"llama-{cfg.release}"


def llamacpp_archive(cfg: Llamacpp) -> Path:
    return home() / "llama.cpp" / cfg.archive_url.rsplit("/", 1)[1]


def model_path(name: str) -> Path:
    return home() / "models" / f"{name}.gguf"


def scratch_path(model: str, worker: int) -> Path:
    """Worker `worker`'s private copy of a model, the one that gets flipped."""
    return home() / "scratch" / f"{model}_w{worker}.gguf"


def dataset_path(d: Dataset) -> Path:
    return SIM_DIR / d.path if d.path else home() / "data" / d.url.rsplit("/", 1)[1]
