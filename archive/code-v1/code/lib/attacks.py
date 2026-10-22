"""Thin subprocess wrappers around the two attack scripts
(bitflip_disk_attack.py, bitflip_runtime_attack.py), used by every test
harness that needs to actually corrupt a model.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .config import ATTACK_SUBPROCESS_TIMEOUT

HERE = Path(__file__).resolve().parent.parent  # code/
DISK_ATTACK = HERE / "bitflip_disk_attack.py"
RUNTIME_ATTACK = HERE / "bitflip_runtime_attack.py"


def run_disk_attack(clean: Path, out: Path, manifest: Path, extra_args: list[str]) -> dict:
    """Run bitflip_disk_attack.py; return the flip manifest it writes."""
    cmd = [sys.executable, str(DISK_ATTACK), str(clean), str(out), "--manifest", str(manifest), *extra_args]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(manifest.read_text())


def run_runtime_attack(gguf: Path, pid: int, bit_class: str, num_flips: int, seed: int, manifest: Path) -> dict:
    """Run bitflip_runtime_attack.py (needs sudo) against a live process;
    never raises on failure/timeout - the result dict records what happened
    so the calling harness can keep going instead of crashing."""
    cmd = ["sudo", sys.executable, str(RUNTIME_ATTACK), str(gguf), "--pid", str(pid),
           "--bit-class", bit_class, "--num-flips", str(num_flips), "--seed", str(seed),
           "--manifest", str(manifest), "--yes"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=ATTACK_SUBPROCESS_TIMEOUT)
        result = {"returncode": proc.returncode, "stdout_tail": proc.stdout[-500:], "stderr_tail": proc.stderr[-500:]}
    except subprocess.TimeoutExpired:
        result = {"returncode": None, "stdout_tail": "", "stderr_tail": f"TIMED OUT after {ATTACK_SUBPROCESS_TIMEOUT}s"}
    if manifest.exists():
        data = json.loads(manifest.read_text())
        result["num_flips"] = len(data["flips"])
        result["tensors_hit"] = sorted({f["tensor_name"] for f in data["flips"]})
    else:
        result["num_flips"] = 0
        result["tensors_hit"] = []
    return result
