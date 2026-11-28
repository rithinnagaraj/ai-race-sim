#!/usr/bin/env bash
# One-command setup & CUDA sanity check for NVIDIA L4 (24 GB VRAM) VM
set -euo pipefail

echo "=== [1/4] Checking NVIDIA GPU & Driver ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo "=== [2/4] Creating Python virtual environment ==="
python3 -m venv .venv_v4
source .venv_v4/bin/activate
pip install --upgrade pip wheel

echo "=== [3/4] Installing pinned JAX (CUDA 12) + Optax ==="
pip install -r requirements.txt

echo "=== [4/4] Verifying JAX CUDA execution & VRAM policy ==="
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
python -c "import jax, jax.numpy as jnp; print('Devices:', jax.devices()); x = jnp.ones((2048, 2048)); print('Matmul OK:', float((x @ x).mean()))"

echo "=== Setup complete! Run with: ==="
echo "  source .venv_v4/bin/activate"
echo "  XLA_PYTHON_CLIENT_PREALLOCATE=false python run_v4.py --preset smoke"
echo "  XLA_PYTHON_CLIENT_PREALLOCATE=false python run_v4.py --preset full"
