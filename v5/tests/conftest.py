"""pytest configuration for the v5 engine tests (v5.4). Runs on CPU by default."""

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

V5_DIR = Path(__file__).resolve().parent.parent
if str(V5_DIR) not in sys.path:
    sys.path.insert(0, str(V5_DIR))
