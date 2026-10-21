"""Re-record the llama-perplexity outputs the parser tests read (03 §10 item 4). Run it after changing
the llama.cpp release, then run the tests: they fail if the new build prints different labels.

    python sim/tests/fixtures/llamacpp/record.py      # needs: cdogsim fetch llamacpp hellaswag qwen2.5-0.5b-q4km [qwen3.5-0.8b-vision]

Uses the smoke model: a clean run, `d` bit 14 flipped in one Q4_K block of a mid-depth ffn tensor,
`d` set to NaN in 64 blocks, HellaSwag on 20 tasks, a truncated file, and the old team-model file.
"""
import shutil
import subprocess
from pathlib import Path

from cdogsim import config
from cdogsim.gguf import GGUFMap

OUT = Path(__file__).parent
CFG = config.load_backends()["llamacpp"]
BIN = config.llamacpp_dir(CFG) / "llama-perplexity"
SMOKE = config.model_path("qwen2.5-0.5b-q4km")
TEXT = config.dataset_path(config.load_datasets()["wikitext_512"])
HELLASWAG = config.dataset_path(config.load_datasets()["hellaswag"])
TMP = config.home() / "scratch" / "fixtures"


def run(name: str, model: Path, *args) -> None:
    p = subprocess.run([BIN, "-m", model, "-t", "4", *CFG.flags, *args], capture_output=True, text=True, errors="replace")
    (OUT / f"{name}.txt").write_text(p.stdout + "\n" + p.stderr, encoding="utf-8")
    print(f"{name}: rc={p.returncode}")


def patched(name: str, edits: list[tuple[int, bytes]]) -> Path:
    dst = TMP / f"{name}.gguf"
    shutil.copyfile(SMOKE, dst)
    with open(dst, "r+b") as f:
        for off, data in edits:
            f.seek(off)
            f.write(data)
    return dst


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    q4k = [t for t in GGUFMap.load(SMOKE).tensors if t.qtype == "Q4_K" and "ffn" in t.role]
    off = q4k[len(q4k) // 2].data_offset   # first block; byte 1 is the high byte of its fp16 `d`
    old = SMOKE.read_bytes()[off + 1]
    base, kl = TMP / "clean.kld", ["-f", TEXT, "-c", "512", "--chunks", "1"]
    run("ppl_clean_save_base", SMOKE, *kl, "--kl-divergence-base", base)
    run("kld_clean_vs_clean", SMOKE, *kl, "--kl-divergence-base", base, "--kl-divergence")
    run("kld_flip_d_b14", patched("flip", [(off + 1, bytes([old ^ 0x40]))]), *kl, "--kl-divergence-base", base, "--kl-divergence")
    run("kld_nan", patched("nan", [(off + 144 * i, b"\x00\x7e") for i in range(64)]), *kl, "--kl-divergence-base", base,
        "--kl-divergence")
    run("ppl_plain", SMOKE, *kl)
    run("hellaswag_20", SMOKE, "-f", HELLASWAG, "--hellaswag", "--hellaswag-tasks", "20")
    trunc = TMP / "truncated.gguf"
    trunc.write_bytes(SMOKE.read_bytes()[:50_000_000])
    run("load_failed_truncated", trunc, *kl)
    vision = config.model_path("qwen3.5-0.8b-vision")
    if vision.exists():
        run("load_failed_vision", vision, *kl)
    shutil.rmtree(TMP)


if __name__ == "__main__":
    main()
