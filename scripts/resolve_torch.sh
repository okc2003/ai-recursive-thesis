#!/usr/bin/env bash
set -euo pipefail

# Activate venv
source .venv/bin/activate

echo "==> Checking for NVIDIA GPU..."
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU detected."
  echo "Installing torch with CUDA 12.1 support..."
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
else
  echo "No NVIDIA GPU found. Installing CPU-only torch."
  pip install torch torchvision torchaudio
fi
