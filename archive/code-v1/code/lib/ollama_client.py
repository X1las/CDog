"""All interaction with a running Ollama instance: prompting, creating and
stopping models, and finding its model-runner process. Shared by every
bitflip_*_experiment.py harness.
"""
from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from .config import GEN_SEED, NUM_PREDICT, OLLAMA_URL, POLL_INTERVAL, REQUEST_TIMEOUT, RUNNER_WAIT_TIMEOUT, UNLOAD_WAIT_TIMEOUT


def generate(name: str, prompt: str, *, num_predict: int = NUM_PREDICT, top_logprobs: int = 0) -> dict:
    """Ask Ollama one prompt, thinking off, temperature 0 + fixed seed
    (deterministic, so any change in the answer is caused by a flip, not
    sampling). A corrupted model can make the runtime itself fail (HTTP 500)
    or hang; that is a meaningful result, so it is recorded as an error
    instead of crashing the whole experiment. If `top_logprobs` > 0, the
    per-token log-probabilities (with that many alternatives each) are
    returned under "logprobs"."""
    body = {
        "model": name,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "seed": GEN_SEED, "num_predict": num_predict},
    }
    if top_logprobs:
        body.update(logprobs=True, top_logprobs=top_logprobs)
    body = json.dumps(body).encode()
    req = urllib.request.Request(OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    out = {"response": "", "thinking": "", "error": None, "done_reason": None}
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
            data = json.loads(r.read())
        out["response"] = data.get("response", "")
        out["thinking"] = data.get("thinking", "")
        out["done_reason"] = data.get("done_reason")
        if top_logprobs:
            out["logprobs"] = data.get("logprobs") or []
        # Ollama timings are in nanoseconds
        for key in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration"):
            out[key.replace("duration", "s")] = round(data.get(key, 0) / 1e9, 3)
        out["prompt_tokens"] = data.get("prompt_eval_count", 0)
        out["eval_tokens"] = data.get("eval_count", 0)
        out["tokens_per_s"] = round(out["eval_tokens"] / out["eval_s"], 2) if out["eval_s"] else 0.0
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace").strip()
        out["error"] = f"HTTP {e.code}: {detail[:300]}"
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
    out["wall_s"] = round(time.monotonic() - t0, 3)
    return out


def ollama_create(name: str, gguf: Path) -> None:
    """Import a GGUF file as a (throwaway) Ollama model named `name`."""
    mf = gguf.parent / f"{name}.Modelfile"
    mf.write_text(
        f"FROM {gguf}\n"
        "PARAMETER temperature 0\n"
        f"PARAMETER seed {GEN_SEED}\n"
        f"PARAMETER num_predict {NUM_PREDICT}\n"
    )
    try:
        subprocess.run(["ollama", "create", name, "-f", str(mf)], check=True, capture_output=True, text=True)
    finally:
        mf.unlink(missing_ok=True)


def ollama_stop(name: str) -> None:
    subprocess.run(["ollama", "stop", name], capture_output=True, text=True)


def ollama_rm(name: str) -> None:
    subprocess.run(["ollama", "rm", name], capture_output=True, text=True)


def ollama_stop_and_rm(name: str) -> None:
    """For throwaway models: stop and delete, no need to wait for unload."""
    ollama_stop(name)
    ollama_rm(name)


def _is_zombie(entry: Path) -> bool:
    """A crashed child isn't reaped instantly - it can sit as a zombie for a
    while, still showing its old `comm`/`cmdline` even though its memory and
    file descriptors are already gone. Treating it as a live runner would
    make PID-based restart detection miss the crash entirely."""
    status = (entry / "status").read_text()
    state = next((line for line in status.splitlines() if line.startswith("State:")), "")
    return state.split()[1:2] == ["Z"]


def ollama_processes() -> dict[int, str]:
    """{pid: 'server' | 'runner'} for every running (non-zombie) ollama
    process. The runner is `llama-server` (Ollama 0.34.x) or `ollama runner`
    (older)."""
    procs = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if _is_zombie(entry):
                continue
            comm = (entry / "comm").read_text().strip()
            if comm == "llama-server":
                procs[int(entry.name)] = "runner"
            elif comm == "ollama":
                argv = (entry / "cmdline").read_bytes().split(b"\0")
                procs[int(entry.name)] = "runner" if b"runner" in argv else "server"
        except OSError:  # process exited while we looked at it
            continue
    return procs


def wait_for_runner_pid(timeout: float = RUNNER_WAIT_TIMEOUT, poll: float = POLL_INTERVAL) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for pid, role in ollama_processes().items():
            if role == "runner":
                return pid
        time.sleep(poll)
    raise TimeoutError("no Ollama runner process appeared in time")


def wait_for_unload(timeout: float = UNLOAD_WAIT_TIMEOUT, poll: float = POLL_INTERVAL) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not any(role == "runner" for role in ollama_processes().values()):
            return
        time.sleep(poll)
    print(f"[ollama_client] WARNING: runner process still present after {timeout}s stop timeout")


def ollama_stop_and_wait(name: str) -> None:
    """For a persistent model reused across phases/rounds: stop and block
    until the runner process is actually gone, so the next prompt is
    guaranteed to trigger a fresh, clean reload."""
    ollama_stop(name)
    wait_for_unload()
