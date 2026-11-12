"""A simulation file, from YAML to the blocks that run it.

    load("sim/simulations/x.yaml", sets=["attack.num_flips=64"])  ->  Resolved
    resolved.for_condition(plan_row)                              ->  Resolved with that condition's values

Every name is looked up in the registry and every parameter is validated against its block's Params,
so a typo fails here (in `cdogsim check`), not halfway through a run. Problems are collected, not
raised one at a time, so `check` can list them all.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from . import config, registry

SIMULATIONS = config.SIM_DIR / "simulations"


class SimulationError(ValueError):
    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("\n".join(problems))


def find(name_or_path: str | Path) -> Path:
    """A path to a YAML file, or the name of one in sim/simulations/."""
    p = Path(name_or_path)
    if p.suffix in (".yaml", ".yml"):
        if not p.exists():
            raise SimulationError([f"no such file: {p}"])
        return p
    q = SIMULATIONS / f"{p.name}.yaml"
    if not q.exists():
        known = ", ".join(sorted(f.stem for f in SIMULATIONS.glob("*.yaml"))) or "none"
        raise SimulationError([f"no simulation {str(name_or_path)!r}; in sim/simulations/: {known}"])
    return q


def _errors(where: str, e: ValidationError) -> list[str]:
    return [f"{where}: {'.'.join(map(str, err['loc'])) or '(top)'}: {err['msg']}" for err in e.errors()]


def _default_type(key: str) -> str | None:
    """The block a simulation gets when it leaves `backend:` or `method:` out."""
    f = config.Simulation.model_fields.get(key)
    v = f.default_factory() if f is not None and f.default_factory else None
    return v.type if isinstance(v, config.BlockSpec) else None


def set_path(raw: dict, path: str, value: Any) -> None:
    """`attack.num_flips` -> raw["attack"]["num_flips"] = value. A block given by bare name becomes {type: name};
    a block left out (backend, method) starts from its default."""
    keys = path.split(".")
    node = raw
    for k in keys[:-1]:
        child = node.get(k)
        if isinstance(child, str):
            child = {"type": child}
        elif child is None:
            default = _default_type(k) if node is raw else None
            child = {"type": default} if default else {}
        elif not isinstance(child, dict):
            raise SimulationError([f"--set {path}: {k!r} is not a section"])
        node[k] = child
        node = child
    node[keys[-1]] = value


def apply_sets(raw: dict, sets: list[str]) -> dict:
    """`--set path=value` (value read as YAML). A swept path is narrowed to that value instead, in every arm
    that sweeps it; `--set arm=NAME` (or `arm=[a, b]`) keeps only those arms."""
    raw = copy.deepcopy(raw)
    for s in sets:
        path, eq, text = s.partition("=")
        if not eq or not path:
            raise SimulationError([f"--set {s!r}: write it as path=value, e.g. attack.num_flips=64"])
        value = yaml.safe_load(text)
        listed = value if isinstance(value, list) else [value]
        sweep = raw.get("sweep") or {}
        arms = sweep.get("arms") or {}
        if path == "arm" and arms:
            if unknown := [a for a in listed if a not in arms]:
                raise SimulationError([f"--set arm: no arm {', '.join(map(str, unknown))}; arms: {', '.join(arms)}"])
            sweep["arms"] = {a: spec for a, spec in arms.items() if a in listed}
            continue
        hit = path in sweep and path not in config.Sweep.model_fields
        if hit:
            sweep[path] = listed
        for spec in arms.values():
            if path in spec:
                spec[path] = listed if isinstance(spec[path], list) else value
                hit = True
        if not hit:
            set_path(raw, path, value)
    return raw


@dataclass
class Block:
    name: str
    cls: type
    params: BaseModel


@dataclass
class Resolved:
    name: str                     # the file's stem: results go to sim/results/<name>/
    raw: dict                     # the file after --set
    sim: config.Simulation
    model: config.Model
    backend: Block                # params: config.Llamacpp, backends.yaml merged with the file's overrides
    method: Block
    attack: Block                 # params: the attack's own; where/tensors/exercised_only are on sim.attack
    where: Block                  # sim.attack.where resolved: its class and its own params (stored: codec)
    measures: list[Block]
    models: dict | None = None    # models.yaml and backends.yaml as read once by load(), so every condition of a
    backends: dict | None = None  # run resolves against the same files, even if one is edited during the run

    def dump(self) -> dict:
        """The resolved simulation with every default filled in: the run's config.yaml."""
        s = self.sim
        return {
            "description": s.description,
            "model": s.model,
            "backend": {"type": self.backend.name, **self.backend.params.model_dump()},
            "method": {"type": self.method.name, **self.method.params.model_dump()},
            "attack": {"type": self.attack.name, "where": s.attack.where.dump(), "tensors": s.attack.tensors,
                       "exercised_only": s.attack.exercised_only, **self.attack.params.model_dump()},
            "measures": {m.name: m.params.model_dump() for m in self.measures},
            "sweep": {**s.sweep.model_dump(exclude=set(s.sweep.axes)), **s.sweep.axes},
        }

    def for_condition(self, row: dict) -> Resolved:
        """This simulation with one plan row's values applied (a baseline row has none). Grid rows set the
        swept axes and their arm's values; a sampled row sets the attack coordinates the sweep drew
        (config.SAMPLED_PARAM_PATHS)."""
        raw = copy.deepcopy(self.raw)
        paths = self.sim.sweep.grid_paths if self.sim.sweep.design == "grid" else config.SAMPLED_PARAM_PATHS
        for path in paths:
            if row.get(path) is not None:
                set_path(raw, path, row[path])
        return resolve(raw, self.name, self.models, self.backends)


def _block(kind: str, name: str, params: dict, problems: list[str]) -> Block | None:
    try:
        cls = registry.get(kind, name)
    except ValueError as e:
        problems.append(str(e))
        return None
    try:
        return Block(name, cls, cls.Params.model_validate(params))
    except ValidationError as e:
        problems.extend(_errors(f"{kind} {name}", e))
        return None


def resolve(raw: dict, name: str, models: dict | None = None, backends: dict | None = None) -> Resolved:
    try:
        sim = config.Simulation.model_validate(raw)
    except ValidationError as e:
        raise SimulationError(_errors(name, e)) from None
    problems: list[str] = []
    models = config.load_models() if models is None else models
    model = models.get(sim.model)
    if model is None:
        problems.append(f"model {sim.model!r} is not in configs/models.yaml; known: {', '.join(models)}")

    backends = config.load_backends() if backends is None else backends
    backend = None
    if sim.backend.type not in backends:
        problems.append(f"backend {sim.backend.type!r} is not in configs/backends.yaml; known: {', '.join(backends)}")
    else:
        merged = {**backends[sim.backend.type].model_dump(), **sim.backend.params}
        backend = _block("backend", sim.backend.type, merged, problems)

    method = _block("method", sim.method.type, sim.method.params, problems)
    attack = _block("attack", sim.attack.type, sim.attack.params, problems)
    n = len(problems)
    where = _block("where", sim.attack.where.type, sim.attack.where.params, problems)
    problems[n:] = [f"attack.where: {p}" for p in problems[n:]]
    measures = [_block("measure", m, p, problems) for m, p in sim.measures.items()]
    if problems:
        raise SimulationError(problems)
    return Resolved(name, raw, sim, model, backend, method, attack, where, measures, models, backends)


def load(name_or_path: str | Path, sets: list[str] | None = None) -> Resolved:
    path = find(name_or_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SimulationError([f"{path}: not a YAML mapping"])
    return resolve(apply_sets(raw, sets or []), path.stem)
