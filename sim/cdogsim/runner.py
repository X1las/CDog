"""`cdogsim run`: write plan.csv, then execute it, resumably.

A run folder is sim/results/<simulation>/<YYYY-MM-DD_HHMM>/. Running the same simulation again (same
resolved config.yaml) resumes the newest folder that matches: finished sample keys are skipped, and
`--retry-failed` re-runs the ones whose status isn't `ok`, and `--redo KEY` re-runs named ones (e.g. a
measure that lost its output). rows.csv is append-only. A retried key gets a second row, and the
last row of a key counts.

Each worker is one sequential lane with its own backend and its own scratch copy of the model. On
Ctrl-C the lanes finish the condition in flight (so its flips are restored), then stop. A second
Ctrl-C kills them; `where: file` rolls an interrupted flip back from its journal on the next start.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import check as check_, config, environment, sweep
from .blocks import RunContext
from .gguf import GGUFMap
from .notify import Notifier, fmt_minutes
from .simulation import Resolved

MAX_ERRORS_IN_A_ROW = 3   # a method that raises on three conditions in a row is a bug, not a result


class RunError(RuntimeError):
    pass


def _cell(v) -> str:
    if v is None:
        return ""
    return json.dumps(v) if isinstance(v, (list, dict)) else str(v)


class RunFiles:
    """The files of one run folder. Safe to call from every worker thread."""

    def __init__(self, run_dir: Path):
        self.dir = Path(run_dir)
        self.rows = self.dir / "rows.csv"
        self.lock = threading.Lock()              # held only briefly, while a file is written
        self.reference_lock = threading.Lock()    # held while one worker measures the clean reference
        self._header: list[str] | None = None

    def done(self) -> dict[str, str]:
        """sample_key -> status of its last row."""
        if not self.rows.exists():
            return {}
        with open(self.rows, newline="", encoding="utf-8") as f:
            return {r["sample_key"]: r.get("status", "") for r in csv.DictReader(f)}

    def append_row(self, row: dict) -> None:
        """Append one row. A row with columns the file lacks rewrites the file once, with the wider header."""
        with self.lock:
            if self._header is None and self.rows.exists():
                with open(self.rows, newline="", encoding="utf-8") as f:
                    self._header = next(csv.reader(f), None)
            if self._header is None:
                self._header = list(row)
                with open(self.rows, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f, lineterminator="\n").writerow(self._header)
            new = [k for k in row if k not in self._header]
            if new:
                with open(self.rows, newline="", encoding="utf-8") as f:
                    old = list(csv.DictReader(f))
                self._header += new
                tmp = self.rows.with_suffix(".csv.tmp")
                with open(tmp, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, self._header, lineterminator="\n")
                    w.writeheader()
                    w.writerows(old)
                tmp.replace(self.rows)
            with open(self.rows, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, self._header, lineterminator="\n").writerow({k: _cell(row.get(k)) for k in self._header})

    def save_manifest(self, sample_key: str, flips: list[dict]) -> Path:
        """The full flip list of one condition, one JSON object per line, gzipped."""
        path = self.dir / "manifests" / f"{sweep.safe_name(sample_key)}.jsonl.gz"
        path.parent.mkdir(exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for rec in flips:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        return path

    def append_table(self, name: str, rows: list[dict]) -> None:
        """Append rows to <name>.csv.gz (e.g. answers: one row per condition and prompt). Each call adds a gzip
        member; gzip and pandas read them as one file. Every call must give the same columns."""
        if not rows:
            return
        path = self.dir / f"{name}.csv.gz"
        buf = io.StringIO()
        w = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
        with self.lock:
            if not path.exists():
                w.writeheader()
            w.writerows({k: _cell(v) for k, v in r.items()} for r in rows)
            with gzip.open(path, "at", encoding="utf-8") as f:
                f.write(buf.getvalue())


def config_text(r: Resolved) -> str:
    return yaml.safe_dump(r.dump(), sort_keys=False, allow_unicode=True)


def _resume_sig(cfg_text: str) -> str:
    """A run matches for resuming if its config is the same apart from how many draws it asks for. Raising
    `sweep.k` (sampled) or `sweep.seeds` (grid) then resumes the same folder and runs only the new keys:
    the draws are prefix-stable, so the shared keys are unchanged."""
    d = yaml.safe_load(cfg_text)
    for key in ("k", "seeds"):
        d.get("sweep", {}).pop(key, None)
    return yaml.safe_dump(d, sort_keys=True)


def find_run(name: str, cfg: str) -> Path | None:
    """The newest run folder of this simulation whose config matches (apart from the draw count)."""
    sig = _resume_sig(cfg)
    for d in sorted((config.RESULTS / name).glob("*/config.yaml"), reverse=True):
        if _resume_sig(d.read_text(encoding="utf-8")) == sig:
            return d.parent
    return None


def _changed_keys(old_csv: str, new_csv: str) -> list[str]:
    """Keys of the stored plan that the new plan drops or plans differently. A plan may only grow: a key keeps every
    value it was planned with (a column added since is fine), because its rows in rows.csv measured those. A key
    alone isn't enough: a sampled key such as `d.b14#003` names a draw, and the draw changes with the locations."""
    new = {r["sample_key"]: r for r in csv.DictReader(io.StringIO(new_csv))}
    return [r["sample_key"] for r in csv.DictReader(io.StringIO(old_csv))
            if any(new.get(r["sample_key"], {}).get(c) != v for c, v in r.items())]


def resolve_run_dir(arg: str | Path) -> Path:
    """A run folder; `<folder>/latest` or a simulation name means its newest run."""
    p = Path(arg)
    if (p / "rows.csv").exists() or (p / "config.yaml").exists():
        return p
    parent = p.parent if p.name == "latest" else (p if p.is_dir() else config.RESULTS / p.name)
    runs = sorted(d.parent for d in parent.glob("*/config.yaml"))
    if not runs:
        raise RunError(f"no run folder at {arg}")
    return runs[-1]


def _new_run_dir(name: str) -> Path:
    base = config.RESULTS / name / time.strftime("%Y-%m-%d_%H%M")
    d, i = base, 2
    while d.exists():
        d, i = base.with_name(f"{base.name}_{i}"), i + 1
    d.mkdir(parents=True)
    return d


@dataclass
class Outcome:
    run_dir: Path
    planned: int
    already_done: int
    ran: int = 0
    failed: int = 0
    stopped: str = ""          # why it stopped early, if it did
    statuses: dict = field(default_factory=dict)


def run(name_or_path, sets: list[str] | None, profile_name: str, *, limit: int = 0, retry_failed: bool = False,
        redo: list[str] | None = None, max_minutes: float = 0, notify_minutes: float = 15.0,
        new: bool = False, log=print) -> Outcome:
    rep = check_.check(name_or_path, sets, profile_name)
    if not rep.ok:
        raise RunError("cdogsim check refuses this simulation:\n" +
                       "\n".join(f"  {f.text}" for f in rep.findings if f.level == "refuse"))
    r, p, rows = rep.resolved, rep.profile, rep.rows
    notifier = Notifier.from_env(log=log)   # opt-in Discord pings; disabled if CDOG_DISCORD_WEBHOOK is unset
    pristine = config.model_path(r.sim.model)
    if not pristine.exists():
        raise RunError(f"model {r.sim.model} is not fetched: `cdogsim fetch {r.sim.model}`")

    cfg = config_text(r)
    run_dir = None if new else find_run(r.name, cfg)
    resumed = run_dir is not None
    if run_dir is None:
        run_dir = _new_run_dir(r.name)
    plan_tmp = run_dir / "plan.csv.new"
    sweep.write(rows, sweep.columns(r), plan_tmp)
    plan = run_dir / "plan.csv"
    if plan.exists() and (changed := _changed_keys(plan.read_text(encoding="utf-8"), plan_tmp.read_text(encoding="utf-8"))):
        plan_tmp.unlink()
        raise RunError(f"{plan}: this config now plans {len(changed)} of its conditions differently or not at all "
                       f"(e.g. {changed[0]}; code, model or location buckets changed?); run with --new")
    plan_tmp.replace(plan)   # a grown plan (larger k/seeds) replaces the stored one; finished keys still resume
    (run_dir / "config.yaml").write_text(cfg, encoding="utf-8")   # rewritten on a resume, so its k/seeds match plan.csv

    env_path = run_dir / "environment.json"
    sessions = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else []
    env = environment.collect(r, profile_name, p)
    if not env["model"]["sha256_ok"]:
        raise RunError(f"{pristine} doesn't match the sha256 in models.yaml: delete it and fetch again")
    session = len(sessions)
    sessions.append({"session": session, **env})
    env_path.write_text(json.dumps(sessions, indent=2), encoding="utf-8")

    files = RunFiles(run_dir)
    done = files.done()
    redo = set(redo or [])
    if unknown := redo - {row["sample_key"] for row in rows}:
        raise RunError(f"--redo: not in this run's plan: {', '.join(sorted(unknown))}")
    todo = [row for row in rows if row["sample_key"] not in done or row["sample_key"] in redo
            or (retry_failed and done[row["sample_key"]] != "ok")]
    if limit:
        todo = todo[:limit]
    again = {row["sample_key"] for row in todo}
    out = Outcome(run_dir, len(rows), sum(1 for row in rows if row["sample_key"] in done and row["sample_key"] not in again))
    log(f"{'resuming' if resumed else 'new run'} {run_dir}: {out.planned} planned, {out.already_done} done, "
        f"{len(todo)} to run [{p.workers} worker(s) x {p.threads} thread(s), profile {profile_name}]")
    if not todo:
        _finish(env_path, sessions, session, out)
        return out

    notifier.send(f"🔍 CDog — {r.name} {'resumed' if resumed else 'started'} · {len(todo)} condition(s) to run "
                  f"({out.already_done} already done) · {p.workers} worker(s) · profile {profile_name}")
    gmap = GGUFMap.load(pristine)
    cache = config.home() / "runs" / r.name / run_dir.name   # clean logits etc.: big, so never in the repo
    cache.mkdir(parents=True, exist_ok=True)
    logs = config.home() / "logs" / r.name
    stop, state = threading.Event(), {"n": 0, "errors_in_a_row": 0, "last_res": None, "last_progress_t": 0.0}
    t0 = time.time()
    state["last_progress_t"] = t0   # the first progress ping comes no sooner than notify_minutes after the start
    n_workers = min(p.workers, len(todo))
    lanes = [todo[w::n_workers] for w in range(n_workers)]

    def one(w: int, row: dict, backend, where) -> None:
        rc = r.for_condition(row)
        ctx = RunContext(rc, row, gmap, backend, where, sweep.rng(r, row), files, cache, w,
                         stop, time.monotonic() + max_minutes * 60 if max_minutes else None,
                         notify=notifier)
        base = {c: row.get(c) for c in sweep.columns(r)}
        t1 = time.time()
        status, n_rows, last = "error", 0, None
        try:
            for res in rc.method.cls().run(ctx, rc.method.params):
                status, last = res.get("status", "ok"), res
                files.append_row({**base, "status": status, **res, "worker": w, "session": session,
                                  "wall_s": round(time.time() - t1, 3), "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
                n_rows += 1
            if not n_rows:
                raise RunError("the method yielded no row")
            errored = False
        except Exception as e:  # recorded as a failed row: the run goes on, and --retry-failed re-runs it
            logs.mkdir(parents=True, exist_ok=True)
            with files.lock, open(logs / "errors.log", "a", encoding="utf-8") as f:
                f.write(f"--- {time.strftime('%Y-%m-%dT%H:%M:%S')} {row['sample_key']}\n{traceback.format_exc()}\n")
            # the last row of a key counts, so this marks the condition failed even after rows it yielded
            files.append_row({**base, "status": "error", "worker": w, "session": session,
                              "wall_s": round(time.time() - t1, 3), "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                              "error": f"{type(e).__name__}: {e}"})
            status, errored = "error", True
        with files.lock:
            state["n"] += 1
            if last is not None:
                state["last_res"] = last   # the condition's final row, for the finish ping
            out.ran += 1
            out.failed += status != "ok"
            out.statuses[status] = out.statuses.get(status, 0) + 1
            state["errors_in_a_row"] = state["errors_in_a_row"] + 1 if errored else 0
            if state["errors_in_a_row"] >= MAX_ERRORS_IN_A_ROW and not stop.is_set():
                out.stopped = f"{MAX_ERRORS_IN_A_ROW} conditions in a row raised an error (a bug?): see {logs / 'errors.log'}"
                stop.set()
            n, el = state["n"], time.time() - t0
            eta = (len(todo) - n) * el / n
            log(f"[{n}/{len(todo)}] {row['sample_key']}: {status} ({time.time() - t1:.1f} s); "
                f"elapsed {el / 60:.1f} min, ETA {eta / 60:.1f} min")
            # run-level progress to Discord: at most one ping per notify_minutes, and never on the last
            # condition (the finish ping follows it). Complements target_search's per-step progress ping,
            # which only fires inside a long single condition; this one carries the many-condition runs.
            now = time.time()
            progress_msg = None
            if (notifier.enabled and notify_minutes > 0 and n < len(todo)
                    and now - state["last_progress_t"] >= notify_minutes * 60):
                state["last_progress_t"] = now
                progress_msg = (f"⏳ CDog — {r.name} · {n}/{len(todo)} conditions done · "
                                f"elapsed {fmt_minutes(el)} · ETA {fmt_minutes(eta)}")
        if progress_msg:   # sent outside files.lock: never hold the lock during a network POST
            notifier.send(progress_msg)

    def lane(w: int, items: list[dict]) -> None:
        backend = where = None
        try:
            backend = r.backend.cls(r.backend.params, p.threads, logs, w)
            where = r.where(pristine, config.scratch_path(r.sim.model, w), backend, gmap)
            for row in items:
                if stop.is_set():
                    break
                if max_minutes and (time.time() - t0) / 60 > max_minutes:
                    out.stopped = out.stopped or f"--max-minutes {max_minutes:g} reached"
                    stop.set()
                    break
                one(w, row, backend, where)
        except Exception as e:  # outside a condition: the worker itself can't go on, so the run stops
            out.stopped = f"worker {w} failed: {type(e).__name__}: {e}"
            log(out.stopped)
            stop.set()
        finally:
            if backend is not None:
                backend.stop()
            if where is not None:
                where.close()

    threads = [threading.Thread(target=lane, args=(w, items), daemon=True, name=f"worker-{w}")
               for w, items in enumerate(lanes)]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=0.5)
    except KeyboardInterrupt:
        out.stopped = "interrupted"
        stop.set()
        log("interrupted: finishing the conditions in flight so their flips are restored (Ctrl-C again to kill)")
        for t in threads:
            t.join()
    finally:
        _finish(env_path, sessions, session, out)

    fin = state.get("last_res") or {}
    found = bool(fin.get("found"))
    detail = []
    if isinstance(fin.get("score"), (int, float)):
        detail.append(f"score {fin['score']:.3f}")
    for key, label in (("steps_used", "steps"), ("flips_total", "flips")):
        if key in fin:
            detail.append(f"{fin[key]} {label}")
    statuses = " · ".join(f"{k}×{v}" for k, v in sorted(out.statuses.items()))
    notifier.send(
        f"{'🚨' if found else ('⚠️' if out.stopped else '✅')} CDog — {r.name} finished · "
        f"found: {'YES' if found else 'no'}"
        + "".join(f" · {d}" for d in detail)
        + (f" · {statuses}" if statuses else "")
        + f" · wall {fmt_minutes(time.time() - t0)} · results: {run_dir}"
        + (f" · stopped: {out.stopped}" if out.stopped else ""))
    return out


def _finish(env_path: Path, sessions: list, session: int, out: Outcome) -> None:
    sessions[session].update(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), conditions_run=out.ran,
                             conditions_failed=out.failed, stopped=out.stopped or None)
    env_path.write_text(json.dumps(sessions, indent=2), encoding="utf-8")
