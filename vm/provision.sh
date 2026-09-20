#!/usr/bin/env bash
# Provisions the CDog sandbox VM: build tools, llama.cpp (CPU build), and a
# Python venv for manipulating GGUF model weights (bit-flip experiments).
set -euo pipefail

sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    build-essential cmake git curl \
    python3 python3-pip python3-venv

LLAMA_DIR="$HOME/llama.cpp"
if [ ! -d "$LLAMA_DIR" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF
cmake --build "$LLAMA_DIR/build" --config Release -j "$(nproc)"
ollama pull qwen3.5:0.8b

VENV_DIR="$HOME/venv"
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
pip install --upgrade pip
pip install numpy gguf huggingface_hub

echo "source \$HOME/venv/bin/activate" >> "$HOME/.bashrc"

echo "Provisioning complete. llama.cpp built at $LLAMA_DIR/build, Python venv at $VENV_DIR."
