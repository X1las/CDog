#!/usr/bin/env python3
"""Background system monitor for the bit-flip experiments.

Samples, every `interval` seconds, from /proc only (no extra dependency):
  - whole-VM CPU busy % and used memory,
  - CPU % and resident memory (RSS) of the Ollama server and of its model
    runner (the child process that holds the weights and does inference:
    `llama-server` in Ollama 0.34.x, `ollama runner` in older versions).

Each sample carries the current `label` (set by the experiment harness, e.g.
"random_any_64_s03/generate:math"), so the performance trace can be cut per
condition and per phase afterwards. Samples are appended to a CSV as they are
taken, so nothing is lost if the run is interrupted.

CPU % is per core, like `top`: 400 % = 4 cores fully busy.
"""
from __future__ import annotations

import csv
import os
import threading
import time
from pathlib import Path

CLK_TCK = os.sysconf("SC_CLK_TCK")
PAGE_KB = os.sysconf("SC_PAGE_SIZE") // 1024

FIELDS = [
    "t", "label", "vm_cpu_pct", "vm_mem_total_mb", "vm_mem_used_mb",
    "server_cpu_pct", "server_rss_mb", "runner_cpu_pct", "runner_rss_mb", "runner_pid",
]


def read_vm_cpu() -> tuple[int, int]:
    """(busy ticks, total ticks) from the first line of /proc/stat."""
    values = [int(v) for v in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]]
    idle = values[3] + values[4]  # idle + iowait
    return sum(values) - idle, sum(values)


def read_vm_mem_mb() -> tuple[float, float]:
    """(total, used) memory of the VM. The total moves if the hypervisor's
    memory balloon takes RAM back, so it is sampled too."""
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, rest = line.split(":", 1)
        info[key] = int(rest.split()[0])
    return info["MemTotal"] / 1024, (info["MemTotal"] - info["MemAvailable"]) / 1024


def ollama_processes() -> dict[int, str]:
    """{pid: 'server' | 'runner'} for every running ollama process.
    The runner is `llama-server` (Ollama 0.34.x) or `ollama runner` (older)."""
    procs = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            comm = (entry / "comm").read_text().strip()
            if comm == "llama-server":
                procs[int(entry.name)] = "runner"
            elif comm == "ollama":
                argv = (entry / "cmdline").read_bytes().split(b"\0")
                procs[int(entry.name)] = "runner" if b"runner" in argv else "server"
        except OSError:  # process exited while we looked at it
            continue
    return procs


def read_proc(pid: int) -> tuple[int, float] | None:
    """(utime + stime ticks, RSS in MB) of one process, None if it is gone."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except OSError:
        return None
    # fields[0] is field 3 (state) of proc(5): utime = 14, stime = 15, rss = 24
    return int(fields[11]) + int(fields[12]), int(fields[21]) * PAGE_KB / 1024


class PerfMonitor(threading.Thread):
    """Samples in the background until stop() is called."""

    def __init__(self, csv_path: Path, interval: float = 0.5):
        super().__init__(daemon=True)
        self.csv_path = csv_path
        self.interval = interval
        self.label = "idle"
        self.samples: list[dict] = []
        self._halt = threading.Event()

    def stop(self) -> None:
        self._halt.set()
        self.join()

    def run(self) -> None:
        new_file = not self.csv_path.exists()
        with self.csv_path.open("a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
            prev_vm = read_vm_cpu()
            prev_procs: dict[int, int] = {}
            prev_t = time.monotonic()
            while not self._halt.wait(self.interval):
                now = time.monotonic()
                dt = now - prev_t
                busy, total = read_vm_cpu()
                vm_cpu = 100 * (busy - prev_vm[0]) / max(total - prev_vm[1], 1)
                mem_total, mem_used = read_vm_mem_mb()
                row = {"t": round(time.time(), 3), "label": self.label, "vm_cpu_pct": round(vm_cpu, 1),
                       "vm_mem_total_mb": round(mem_total, 1), "vm_mem_used_mb": round(mem_used, 1),
                       "server_cpu_pct": 0.0, "server_rss_mb": 0.0,
                       "runner_cpu_pct": 0.0, "runner_rss_mb": 0.0, "runner_pid": ""}
                ticks_now = {}
                for pid, role in ollama_processes().items():
                    stat = read_proc(pid)
                    if stat is None:
                        continue
                    ticks, rss = stat
                    ticks_now[pid] = ticks
                    # a process seen for the first time has no previous value: count 0 % this round
                    cpu = 100 * (ticks - prev_procs.get(pid, ticks)) / CLK_TCK / dt
                    row[f"{role}_cpu_pct"] = round(row[f"{role}_cpu_pct"] + cpu, 1)
                    row[f"{role}_rss_mb"] = round(row[f"{role}_rss_mb"] + rss, 1)
                    if role == "runner":
                        row["runner_pid"] = pid
                writer.writerow(row)
                fh.flush()
                self.samples.append(row)
                prev_vm, prev_procs, prev_t = (busy, total), ticks_now, now

    def summary(self, start: int, end: int | None = None) -> dict:
        """Mean/min/peak of the samples taken between two len(self.samples) marks."""
        rows = self.samples[start:end]
        if not rows:
            return {"n_samples": 0}
        out = {"n_samples": len(rows), "runner_pids": sorted({r["runner_pid"] for r in rows if r["runner_pid"]})}
        for key in ("vm_cpu_pct", "runner_cpu_pct", "runner_rss_mb", "vm_mem_used_mb", "vm_mem_total_mb"):
            vals = [r[key] for r in rows]
            out[f"{key}_mean"] = round(sum(vals) / len(vals), 1)
            out[f"{key}_max"] = round(max(vals), 1)
            out[f"{key}_min"] = round(min(vals), 1)
        return out
