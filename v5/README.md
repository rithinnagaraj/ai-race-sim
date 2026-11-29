# AI Race `v5` — Decision-Grade Multi-Agent GPU Simulation Engine

Pure-JAX, CUDA-12-accelerated world model implementing the full [`docs/V5_PLAN.md`](../docs/V5_PLAN.md) roadmap on top of the verified `v4.2` architecture.

## What's New in `v5`

1. **Quarterly Time-Series Multi-Chain SMC & Identifiability Guardrail (`calibration.py`):**
   - Calibrates strictly the **6 historically identifiable parameters** over 16-quarter trajectories (Q1 2023 → Q4 2026) across 8 empirical series, computing split-$\hat{R}$, ESS traces, prior→posterior KL divergence ($D_{\text{KL}}$), and $\sigma_{\text{post}} / \sigma_{\text{prior}}$ shrinkage.
   - Anchors the **8 future/regime parameters** to documented external empirical/market benchmarks and 5 runnable **Worldview Prior Presets** (`empirical_baseline`, `scaling_maximalist`, `normal_tech_skeptic`, `fast_takeoff`, `geopolitical_decoupling`).
   - Includes a **strict blind temporal backtest** (`--stage backtest`): calibrates strictly on 2022–2024 and scores 2025–2026 out-of-sample CRPS, log-score, and 90% coverage against a naive linear-drift baseline.
2. **Upgraded Physical, Financial & Geopolitical Physics (`sfc_physics.py`, `contagion_network.py`):**
   - **Dual-Channel Taiwan Shock:** Separates TSMC leading-edge frontier training compute disruption (US/allies hardest hit) from mature-silicon/maritime GNE trade shock (China manufacturing hardest hit), with strictly orthogonal non-overlapping GDP drag accounting.
   - **Sharp Neocloud / Lab-Solvency Debt-Rollover Cliff:** Steep smooth logistic sigmoid (`~2.5%` band) wired to Taylor-rule rates and sovereign term premia so JAX gradients and MARL critics stay stable.
   - **Endogenous Energy/Grid Regimes & Responsive `K-Gini`:** Permitting reform + BTM gas/SMR unlock vs. HV transformer/interconnect bottlenecks, plus market-structure feedback (oligopoly rents vs. open-weight commoditization vs. bust) into labor inequality.
   - **Discrete Paradigm-Jump Hazards & Mechanistic `Broad AGI`:** Combines smooth `paradigm_ceiling` with stochastic post-Transformer jump hazards and defines `Broad AGI` transparently via cross-domain autonomous capability + `org_embodiment_readiness`.
   - **Lightweight Endogenous Macro Block:** CPI inflation, Taylor-rule real policy rate, and sovereign term premium reacting to AI disinflation vs. energy/Taiwan stagflation.
3. **MARL NashConv Guard & Equilibrium `do()` Counterfactuals (`marl_selfplay.py`, `counterfactuals.py`):**
   - True RL best-response **NashConv convergence guard** across all 7 strategic agents during Stage 2.
   - Four causal interventions (`do_strict_export_controls`, `do_allied_fab_subsidy`, `do_compute_licensing_cap`, `do_mandatory_safety_eval_gate`) with warm-started rival MARL re-optimization, paired-seed **Equilibrium ATEs (90% CIs)**, and **Lucas-Critique Adaptation Deltas**.
4. **RAND-Style Scenario Discovery, Falsifiable Ledger & Interactive Explorer (`clustering_and_sobol.py`, `ledger_and_explorer.py`, `explorer/index.html`):**
   - BIC-selected diagonal GMM + discrete-attractor vs. continuous-bulk separation + **PRIM/CART** actionable rule boxes + **Bootstrap 95% CIs** on Saltelli/Sobol $S_1, S_T$ + **Worldview-Invariance Matrix**.
   - Auto-exported 12- & 24-month falsifiable prediction ledger (scored via `scripts/score_ledger.py`) and zero-backend browser Prior Explorer (`v5/explorer/index.html`).

## Quickstart (NVIDIA L4 / CUDA 12)

```bash
cd v5
bash setup_vm.sh
source .venv_v5/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 1. Fast sanity check (~60s)
python run_v5.py --preset smoke

# 2. Blind 2022-2024 -> 2025-2026 out-of-sample backtest only
python run_v5.py --stage backtest --preset fast

# 3. Full L4 GPU production sweep
python run_v5.py --preset full --worldview empirical_baseline
```

## Static Verification (Windows/Linux, Node.js 20+)

```bash
node scripts/verify_v5_static.mjs
```
