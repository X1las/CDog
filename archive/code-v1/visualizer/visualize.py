#!/usr/bin/env python3
"""Visualize/interpret bitflip experiment results (from bitflip_disk_experiment.py,
bitflip_deep_probe.py or bitflip_runtime_experiment.py), by auto-detecting which
kind of run --results-dir holds from its CSV files.

Run on the HOST (not the VM) against a results directory already pulled out of
the VM, e.g. results/2026-10-15/.

Produces, inside --results-dir/analysis/ (created if missing):
  summary.txt        plain-text tables
  *.png              charts

Needs matplotlib + pandas (see ../python3venv).

Examples:
    python3 visualize.py --results-dir ../results/2026-10-15            # severity sweep
    python3 visualize.py --results-dir ../results/deep-probe-2026-10-20 # deep probe
    python3 visualize.py --results-dir ../results/runtime-2026-10-20    # runtime control/before/during/after
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 (must come after matplotlib.use)


def detect_mode(results_dir: Path) -> str:
    if (results_dir / "rounds.csv").exists():
        return "runtime"
    conditions = results_dir / "conditions.csv"
    if conditions.exists():
        cols = pd.read_csv(conditions, nrows=0).columns
        return "sweep" if "group" in cols else "deep_probe"
    raise SystemExit(f"{results_dir}: no conditions.csv or rounds.csv found - not a recognised results directory")


def n_prompts(results_dir: Path) -> int:
    results = json.loads((results_dir / "results.json").read_text())
    return len(results["prompts"])


def plot_sweep(results_dir: Path, outdir: Path) -> list[str]:
    df = pd.read_csv(results_dir / "conditions.csv")
    total = n_prompts(results_dir)
    df["accuracy_pct"] = 100 * df["n_correct"] / total

    baseline_acc = df.loc[df["group"] == "baseline", "accuracy_pct"].mean()
    baseline_tps = df.loc[df["group"] == "baseline", "mean_tokens_per_s"].mean()

    agg = (
        df[df["group"] != "baseline"]
        .groupby(["group", "num_flips"])
        .agg(accuracy_pct=("accuracy_pct", "mean"), mean_tokens_per_s=("mean_tokens_per_s", "mean"),
             runner_rss_mb_max=("runner_rss_mb_max", "mean"), n_rounds=("round", "nunique"))
        .reset_index()
        .sort_values(["group", "num_flips"])
    )

    lines = [f"Baseline: accuracy={baseline_acc:.0f}% tokens/s={baseline_tps:.1f} "
             f"({df[df['group'] == 'baseline'].shape[0]} round(s))", ""]
    lines.append(agg.to_string(index=False))
    (outdir / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    png_files = []
    for metric, ylabel, fname in (
        ("accuracy_pct", "Accuracy (%)", "accuracy_vs_flips.png"),
        ("mean_tokens_per_s", "Tokens/s", "throughput_vs_flips.png"),
    ):
        fig, ax = plt.subplots(figsize=(7, 5))
        for group, sub in agg.groupby("group"):
            ax.plot(sub["num_flips"], sub[metric], marker="o", label=group)
        if metric == "accuracy_pct":
            ax.axhline(baseline_acc, color="black", linestyle="--", linewidth=1, label="baseline")
        ax.set_xscale("log")
        ax.set_xlabel("Bits flipped")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs bits flipped, by attack type")
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / fname, dpi=150)
        plt.close(fig)
        png_files.append(fname)
    return png_files


def plot_deep_probe(results_dir: Path, outdir: Path) -> list[str]:
    conditions = pd.read_csv(results_dir / "conditions.csv")
    answers = pd.read_csv(results_dir / "answers.csv")

    lines = [conditions.to_string(index=False), ""]
    (outdir / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Heatmap: rows = condition, columns = prompt id, cell = 1 (correct) / 0 (wrong/error).
    pivot = answers.pivot_table(index="condition", columns="id", values="correct", aggfunc="first")
    pivot = pivot.reindex(conditions["condition"])  # keep baseline-first ordering

    fig, ax = plt.subplots(figsize=(max(8, 0.4 * len(pivot.columns)), max(3, 0.4 * len(pivot))))
    im = ax.imshow(pivot.values.astype(float), cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_title("Correct (green) / wrong or errored (red) per prompt, per condition")
    fig.colorbar(im, ax=ax, shrink=0.6, label="correct")
    fig.tight_layout()
    fig.savefig(outdir / "deep_probe_heatmap.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(conditions["condition"], conditions["pct_correct"])
    ax.set_ylabel("% correct (whole prompt bank)")
    ax.set_title("Overall accuracy per condition")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(outdir / "deep_probe_accuracy.png", dpi=150)
    plt.close(fig)
    return ["deep_probe_heatmap.png", "deep_probe_accuracy.png"]


def plot_runtime(results_dir: Path, outdir: Path) -> list[str]:
    df = pd.read_csv(results_dir / "rounds.csv")
    phases = ("control", "before", "during", "after")

    lines = [df.to_string(index=False), ""]
    (outdir / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(7, 5))
    for phase in phases:
        ax.plot(df["round"], df[f"{phase}_n_correct"], marker="o", label=phase)
    ax.set_xlabel("Round")
    ax.set_ylabel("Correct answers (out of 5)")
    ax.set_title("Correctness per phase, per round")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "runtime_correctness.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    means = [df[f"{phase}_n_correct"].mean() for phase in phases]
    ax.bar(phases, means)
    ax.set_ylabel("Mean correct answers (out of 5)")
    ax.set_title(f"Mean correctness per phase, across {len(df)} round(s)")
    fig.tight_layout()
    fig.savefig(outdir / "runtime_phase_means.png", dpi=150)
    plt.close(fig)
    return ["runtime_correctness.png", "runtime_phase_means.png"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path, required=True)
    args = p.parse_args()

    outdir = args.results_dir / "analysis"
    outdir.mkdir(exist_ok=True)

    mode = detect_mode(args.results_dir)
    print(f"detected mode: {mode}")
    png_files = {"sweep": plot_sweep, "deep_probe": plot_deep_probe, "runtime": plot_runtime}[mode](
        args.results_dir, outdir
    )

    print(f"\nwrote {outdir}/summary.txt and: {', '.join(png_files)}")


if __name__ == "__main__":
    main()
