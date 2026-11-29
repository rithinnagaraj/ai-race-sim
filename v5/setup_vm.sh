#!/usr/bin/env bash
set -euo pipefail

echo "=== Setting up AI Race v5 GPU Environment (NVIDIA L4 / CUDA 12) ==="
python3 --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if [ ! -d ".venv_v5" ]; then
  python3 -m venv .venv_v5
fi
source .venv_v5/bin/activate

pip install --upgrade pip wheel setuptools
pip install -r requirements.txt

export XLA_PYTHON_CLIENT_PREALLOCATE=false
python -c "import jax, optax, numpy; print('JAX:', jax.__version__, '| Devices:', jax.devices())"
echo "=== Setup complete. Run: source .venv_v5/bin/activate && python run_v5.py --preset smoke ==="
