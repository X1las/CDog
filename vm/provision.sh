#!/usr/bin/env bash
# Provisions the sandbox VM: Ollama, and a python venv for manipulating GGUF model weights (bit-flip experiments).

set -euo pipefail

# Update package lists and install dependencies.
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    git curl zstd \
    python3 python3-pip python3-venv

# Install Ollama if not already installed and pull the qwen3.5 model.
if ! command -v ollama >/dev/null 2>&1; then
    curl -fsSL https://ollama.com/install.sh | sudo sh
fi
sudo systemctl enable --now ollama
ollama pull qwen3.5:0.8b

# Set up and activate the Python virtual environment for GGUF model manipulation.
VENV_DIR="$HOME/venv"
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
pip install --upgrade pip
pip install numpy gguf huggingface_hub

echo "source \$HOME/venv/bin/activate" >> "$HOME/.bashrc"

echo "Provisioning complete. Python venv at $VENV_DIR."
