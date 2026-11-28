# AI Race v4 "Lean+" GPU-Accelerated Engine (NVIDIA L4, 24 GB VRAM)

Pure-JAX, CUDA-12-accelerated multi-agent stock-flow world simulation designed to run a full Bayesian-calibrated, MARL-self-play, 20,000-node micro-contagion + Neural/PUCT MCTS + emergent-clustering + Sobol-sensitivity sweep in **~25–30 minutes** on a single **NVIDIA L4 (24 GB)** GPU.

## Pipeline Stages

1. **Stage 1 — 2022–2026 Historical Bayesian Calibration (`calibration.py`):**
   - Differentiable MAP warm-start (`optax.adam`, `soft_jumps=True`) + GPU-vectorized **Adaptive Tempered SMC** (`8,192` particles on exact discrete jumps) calibrated against Q4 2024 + Q4 2026 empirical checkpoints.
2. **Stage 2 — Multi-Seed Population Deep MARL Self-Play (`marl_selfplay.py`):**
   - **7 bounded-rationality strategic actors** trained via pure-JAX vectorized IPPO (`2,048` parallel GPU envs × `220` updates × `5` diverse population seeds) with partial sectoral observability (`24-D` masked observations) and Posterior parameter sampling.
3. **Stage 3 — Eval-Only 20k Heterogeneous Micro-Contagion + Neural/PUCT MCTS + Rare Tails + Emergent Clustering + Sobol (`contagion_network.py`, `mcts_and_tails.py`, `clustering_and_sobol.py`):**
   - **20,000-node micro-economy** (`80` neoclouds/labs + `200` lenders in a 3-round DebtRank circular-financing cascade, `4,720` multi-sector enterprises, `15,000` heterogeneous labor cohorts reproducing K-shaped inequality & junior displacement).
   - **Batched Neural/PUCT Strategic MCTS** evaluating Year-1 coalition forks and Year-2 rival counter-moves using converged MARL critics.
   - **Au & Beck Multilevel Subset Simulation** on GPU for 4 extreme tails down to ~1e-4.
   - **Zero-Prior Unsupervised Emergent Clustering** (GPU K-Means++ + Silhouette-selected `K ∈ [6, 10]`, medoid path extraction, a-posteriori naming).
   - **Saltelli/Sobol Global Sensitivity** (`S_1` & `S_T` over all 10 structural uncertainties).

## Quickstart on L4 VM

```bash
bash setup_vm.sh
source .venv_v4/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 1. 30-second smoke test
python run_v4.py --preset smoke

# 2. Full ~25-30 min L4 production sweep
python run_v4.py --preset full
```
