"""Global configuration shared by every bitflip_*_experiment.py harness."""

GEN_SEED = 42
NUM_PREDICT = 220
OLLAMA_URL = "http://localhost:11434/api/generate"
REQUEST_TIMEOUT = 300  # s; a corrupted model may hang instead of failing

ATTACK_SUBPROCESS_TIMEOUT = 300  # s; applies to both disk and runtime attack subprocess calls
RUNNER_WAIT_TIMEOUT = 60.0  # s; how long to wait for Ollama's runner process to appear
UNLOAD_WAIT_TIMEOUT = 30.0  # s; how long to wait for a model to fully unload
POLL_INTERVAL = 0.5  # s; polling period while waiting on the above
