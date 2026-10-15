"""Long, categorized prompt bank for deep-probe corruption testing. Used by
bitflip_deep_probe.py to check a single bit-flip's effects across many
different capabilities, instead of the 5-question canary set used for quick
severity sweeps in bitflip_disk_experiment.py.

Prompt text and (data-driven) correctness checks live in prompts_long.json;
see prompt_loader.py for the check schema.
"""
from pathlib import Path

from prompt_loader import load_prompts

PROMPTS = load_prompts(Path(__file__).resolve().parent / "prompts_long.json")

