"""The `cdogsim` command line."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from . import check as check_
from . import config
from . import docs as docs_
from . import doctor as doctor_
from . import export as export_
from . import fetch as fetch_
from . import report as report_
from . import runner, simulation, sweep

app = typer.Typer(help="Bit-flip simulations on GGUF models. Start with `cdogsim doctor`.",
                  no_args_is_help=True, add_completion=False)
console = Console()
STYLE = {"PASS": "green", "WARN": "yellow", "FAIL": "bold red", "SKIP": "dim"}
LEVEL = {"refuse": "bold red", "warn": "yellow", "info": "dim"}

SIM = typer.Argument(..., help="A simulation file, or the name of one in sim/simulations/")
PROFILE = typer.Option(None, help="Machine profile (sim/configs/profiles/). Default: the one the VM was built with")
SETS = typer.Option([], "--set", help="Override one parameter for this run: path=value, e.g. attack.num_flips=64")


def say(text: str, style: str = "") -> None:
    console.print(f"[{style}]{escape(text)}[/]" if style else escape(text), highlight=False)


def _conditions_table(rows: list[dict], cols: list[str], limit: int) -> Table:
    t = Table(*cols, show_edge=False, header_style="bold")
    for row in rows[:limit]:
        t.add_row(*("" if row.get(c) is None else str(row[c]) for c in cols))
    if len(rows) > limit:
        t.add_row(f"... {len(rows) - limit} more", *[""] * (len(cols) - 1))
    return t


@app.command()
def doctor(
    profile: str = PROFILE,
    model: str = typer.Option(None, help="Model for the generation and determinism checks. Default: the smallest fetched"),
):
    """Check that this machine can run simulations, and that results repeat."""
    counts = Counter()
    for c in doctor_.run(profile or config.default_profile(), model):
        counts[c.status] += 1
        console.print(f"[{STYLE[c.status]}]{c.status}[/]  {c.name:<20} {escape(c.detail)}", highlight=False)
    console.print(", ".join(f"{counts[s]} {s.lower()}" for s in STYLE))
    raise typer.Exit(1 if counts["FAIL"] else 0)


@app.command()
def fetch(names: list[str] = typer.Argument(..., help="Names from models.yaml, datasets.yaml or backends.yaml")):
    """Download models, datasets or llama.cpp, and verify their sha256. Already-verified files are kept."""
    models = config.load_models()
    for name in names:
        path = fetch_.fetch(name)
        say(f"ok  {name}: {path}", "green")
        if name in models:
            say(f"    {fetch_.quant_mix_line(path)}")
            if not models[name].loads:
                say("    the pinned llama.cpp can't load this file (`loads: false`): only `cdogsim tensors` works on it", "yellow")


@app.command()
def check(sim: str = SIM, profile: str = PROFILE, sets: list[str] = SETS):
    """Validate a simulation, list its conditions, and say whether it fits this machine size. Runs nothing."""
    profile = profile or config.default_profile()
    rep = check_.check(sim, sets, profile)
    if rep.resolved:
        r = rep.resolved
        say(f"{r.name}: {r.sim.description}", "bold")
        say(f"model {r.sim.model}, backend {r.backend.name}, method {r.method.name}, attack {r.attack.name} "
            f"(where: {r.sim.attack.where}), measures {', '.join(m.name for m in r.measures)}")
        say(f"{len(rep.rows)} conditions:")
        console.print(_conditions_table(rep.rows, sweep.columns(r), 12))
    for f in rep.findings:
        say(f"{f.level.upper():<6} {f.text}", LEVEL[f.level])
    if rep.resolved and rep.ok:
        if rep.estimate_s is None:
            say("time: unknown (not every measure gives an estimate)")
        else:
            took = f"{rep.estimate_s / 3600:.1f} h" if rep.estimate_s >= 3600 else f"{max(1, round(rep.estimate_s / 60))} min"
            say(f"time: ~{took} on profile {profile}, at most (every answer at full length, plus the clean reference)")
    say("OK: ready to run" if rep.ok else "REFUSED: fix the lines above", "green" if rep.ok else "bold red")
    raise typer.Exit(0 if rep.ok else 1)


@app.command()
def plan(sim: str = SIM, sets: list[str] = SETS,
         out: Path = typer.Option(None, help="Also write the plan to this CSV file")):
    """Show the full list of conditions a run would execute, in order, without running anything."""
    try:
        r = simulation.load(sim, sets)
    except simulation.SimulationError as e:
        for p in e.problems:
            say(p, "bold red")
        raise typer.Exit(1)
    from .gguf import GGUFMap
    path = config.model_path(r.sim.model)
    gmap = GGUFMap.load(path) if path.exists() else None
    try:
        rows = sweep.expand(r, gmap, sweep.seen_rows(r, gmap))
    except sweep.SweepError as e:
        say(str(e), "bold red")
        raise typer.Exit(1)
    console.print(_conditions_table(rows, sweep.columns(r), 10_000))
    say(f"{len(rows)} conditions")
    if out:
        sweep.write(rows, sweep.columns(r), out)
        say(f"wrote {out}")


@app.command()
def run(
    sim: str = SIM, profile: str = PROFILE, sets: list[str] = SETS,
    limit: int = typer.Option(0, help="Stop after N conditions (0 = all)"),
    retry_failed: bool = typer.Option(False, help="Also re-run conditions whose last row isn't status ok"),
    redo: list[str] = typer.Option([], "--redo", help="Also re-run this condition (a sample_key; repeatable). "
                                   "Its new row is appended and counts"),
    max_minutes: float = typer.Option(0, help="Start no new condition after this many minutes (0 = no limit)"),
    notify_minutes: float = typer.Option(15, help="Discord run-level progress ping at most every N minutes "
                                         "(0 = none; needs CDOG_DISCORD_WEBHOOK)"),
    new: bool = typer.Option(False, help="Start a new run folder instead of resuming the matching one"),
):
    """Run a simulation. Resumable: running it again skips the conditions already done.

    Set CDOG_DISCORD_WEBHOOK to a Discord incoming-webhook URL to get start/progress/found/finish
    pings on Discord (best-effort; a webhook error never affects the run). Unset = no notifications.
    """
    try:
        out = runner.run(sim, sets, profile or config.default_profile(), limit=limit, retry_failed=retry_failed,
                         redo=redo, max_minutes=max_minutes, notify_minutes=notify_minutes, new=new, log=say)
    except (runner.RunError, simulation.SimulationError) as e:
        say(str(e), "bold red")
        raise typer.Exit(1)
    done = out.already_done + out.ran - out.failed
    say(f"{out.run_dir}: {done} of {out.planned} conditions ok" + (f"; stopped: {out.stopped}" if out.stopped else ""),
        "yellow" if out.stopped else "green")
    say(f"next: cdogsim report {out.run_dir}")
    broken = any(w in out.stopped for w in ("error", "failed"))  # not --limit, --max-minutes or Ctrl-C
    raise typer.Exit(1 if broken else 0)


@app.command()
def report(run_dir: str = typer.Argument(..., help="A run folder, <simulation folder>/latest, or a simulation name")):
    """Write summary.md and figures/ for a run: tables per condition, sim v1's verdicts, CDog's plots."""
    try:
        path = report_.report(run_dir)
    except runner.RunError as e:
        say(str(e), "bold red")
        raise typer.Exit(1)
    console.print(path.read_text(encoding="utf-8"), highlight=False, markup=False)
    say(f"wrote {path}", "green")


@app.command()
def export(
    run_dir: str = typer.Argument(..., help="A run folder, <simulation folder>/latest, or a simulation name"),
    out: Path = typer.Option(None, "--out", "-o", help="Output .gguf. Default: ~/.cache/cdogsim/flipped/<simulation>_<run>.gguf"),
    condition: str = typer.Option(None, help="A sample_key, when the run has several manifests"),
    force: bool = typer.Option(False, help="Overwrite --out if it exists"),
):
    """Write a run's flipped model to a GGUF file: the clean model with the run's manifest applied to a copy."""
    try:
        path, n = export_.export(run_dir, out, condition, force)
    except (runner.RunError, KeyError) as e:
        say(str(e), "bold red")
        raise typer.Exit(1)
    say(f"wrote {path} ({n} bit{'s' if n != 1 else ''} flipped)", "green")


@app.command()
def docs():
    """Regenerate the reference sections of the READMEs and the simulation-file schema."""
    changed = docs_.write()
    say("updated " + ", ".join(str(p) for p in changed) if changed else "already up to date", "green")


@app.command()
def tensors(
    model: str = typer.Argument(..., help="A name from models.yaml, or a path to a .gguf file"),
    pattern: str = typer.Option(None, "--pattern", "-p", help="Regex on tensor names, as in `attack.tensors`"),
    exercised_only: bool = typer.Option(False, help="Only tensors that text measures run (as `attack.exercised_only`)"),
    show: int = typer.Option(40, help="How many tensors to list (0 = all)"),
):
    """List a model's tensors, and try out a tensor filter before putting it in a simulation."""
    from .gguf import GGUFMap
    path = Path(model) if model.endswith(".gguf") else config.model_path(model)
    if not path.exists():
        say(f"{path} doesn't exist" + ("" if model.endswith(".gguf") else f": `cdogsim fetch {model}`"), "bold red")
        raise typer.Exit(1)
    gmap = GGUFMap.load(path)
    sel = gmap.select(pattern, exercised_only)
    t = Table("tensor", "type", "shape", "MiB", "role", "layer", "exercised", show_edge=False, header_style="bold")
    for ti in sel[: show or None]:
        t.add_row(ti.name, ti.qtype, "x".join(map(str, ti.shape)), f"{ti.n_bytes / 2**20:.2f}", ti.role,
                  "" if ti.layer is None else str(ti.layer), "yes" if ti.exercised else "no")
    if show and len(sel) > show:
        t.add_row(f"... {len(sel) - show} more (--show 0 lists all)", *[""] * 6)
    console.print(t)
    mib = sum(ti.n_bytes for ti in sel) / 2**20
    say(f"{len(sel)} of {len(gmap.tensors)} tensors match, {mib:.1f} MiB; {sum(ti.exercised for ti in sel)} exercised. "
        f"{gmap.arch}, {gmap.n_layers} layers, vocabulary {gmap.n_vocab}")
    say("types of the matches: " + ", ".join(f"{q} {m['share']:.1%}" + (f" ({m['blocks']:,} blocks)" if m['blocks'] else "")
                                             for q, m in gmap.quant_mix(sel).items()))
