# `ai-race-sim` — Multi-Agent MCTS & Stock-Flow Simulation of the Global AI Race

A multi-horizon forecasting engine predicting how the global AI race unfolds over **3-year (2026–2029)**, **5-year (2026–2031)**, and **10-year (2026–2036)** horizons, anchored to empirical late-November 2026 ground truth.

The flagship **`v5/` (`v5.2`, post-red-team & forensic-realism audited)** architecture runs end-to-end in **~10.5 minutes on a single NVIDIA L4 (24 GB) GPU** using pure JAX/CUDA 12:

1. **Quarterly Stock-Flow Consistent (SFC) World Physics (`dt = 0.25 yr`, 68-field `MacroState`):** Explicit 16-quarter power/DC FIFO queues (with war/credit project-cancellation drag & symmetric BTM/moratorium regimes), 20-quarter allied vs. China fab pipelines, 16-quarter GPU vintage depreciation, smooth CES GPU/power serving-capacity ceiling on revenue, training-vs-inference compute cannibalization, endogenous Taylor-rule inflation/rates/term-premium, leverage-gated smooth logistic debt-rollover cliff, dual-channel Taiwan shock (zero double-counting vs. energy drag), autonomous Chinese compute+algo scaling, mechanistic paradigm jumps, binding `Broad AGI` deployment readiness, and bilateral reciprocal treaty mechanics.
2. **Stage 1 — Quarterly Time-Series Bayesian Calibration & Holdout:** Differentiable MAP warm-start (`optax.adam`) + GPU-vectorized **Multi-Chain Adaptive Tempered SMC** (`4,096` particles × `4` chains) over 6 historically identifiable parameters (`PPC 90%: 10/10`, `Max Split-R_hat: 1.0021`) + 8 externally anchored worldview parameters across 5 contrasting presets, validated via a **2022–2024 → 2025–2026 parameter-only temporal holdout** (`96.9%` 90% coverage, `+0.046` CRPS skill vs. OLS drift).
3. **Stage 2 — 7-Agent Multi-Seed Deep MARL Self-Play + Discounted NashConv Guard:** Pure-JAX vectorized IPPO across **5 institutional trade-off archetypes** (*Empirical Balanced*, *Hubristic FOMO Race*, *Precautionary Safety*, *Geopolitical Hardline*, *Frugal ROI-Disciplined*) with bounded sectoral observability (`32-D`, un-aliased `PolicyIntervention` channels) and RL best-response exploitability verification (**5/5 `PASS`**, `0.99%–1.42%` normalized NashConv).
4. **Stage 3 — 20,000-Node Heterogeneous Micro-Contagion + Causal `do()` Counterfactuals + Rare Tails + BIC-GMM/PRIM/CART + Sobol + Falsifiable Ledger & Browser Explorer:**
   - **20,000-node micro-economy** (systemic-lender hub credit network via Gumbel top-k without replacement, 3-round DebtRank cascade, multi-sector enterprise adoption/churn, proportional labor displacement & K-Gini).
   - **Matched-Control Equilibrium `do()` Counterfactuals** separating naive fixed-policy effects from Lucas-Critique MARL re-optimization deltas.
   - **Defensive-Mixture Worldview-Invariance Matrix** (`11.8%–68.1%` ESS across all 5 presets) + zero-backend interactive browser **Prior & Policy Explorer** ([`v5/explorer/index.html`](v5/explorer/index.html)).
   - **Au & Beck Multilevel Subset Simulation** with empirical Markov chain correlation (`1 + gamma_k`) and exact log-normal 95% CIs.
   - **BIC-GMM Unsupervised Regime Discovery**, **PRIM/CART Actionable Scenario Boxes**, **Scrambled-LHS Bootstrap Sobol Sensitivity**, and a **Brier/CRPS-scorable 12- & 24-Month Prediction Ledger**.

---

## Headline Audited `v5.2` Findings (L4 GPU Production Sweep, `65,536` Rollouts / Horizon)

Full metrics, regime tables, PRIM rules, `do()` counterfactuals, worldview-invariance matrix, rare-event tails, and Sobol drivers are in [`v5/results/empirical_baseline/v5_emergent_report.md`](v5/results/empirical_baseline/v5_emergent_report.md); near-term falsifiable forecasts are in [`v5/results/empirical_baseline/prediction_ledger.md`](v5/results/empirical_baseline/prediction_ledger.md).

- **12- & 24-Month Falsifiable Ledger (`Q4 2027` / `Q4 2028`):** Big-5 AI capex P50 `$681B` → `$607B` (disciplined digestion from `$800B` Q4 2026 peak), direct AI revenue `$302B` → `$435B`, global energized DC power `129.5 GW` → `160.2 GW`, HBM adequacy `0.771` → `0.786`.
- **3-Year Horizon (`Q4 2026 → Q4 2029`):** Mean AI revenue `$596B`, energized power `193.7 GW` (`P10–P90: 173–216 GW`), US–China gap `+0.69`, RSI `0.0%`, Broad AGI `0.0%`, Taiwan rupture `6.27%` (reduces energized GW to `185 GW` with `20.4%` micro-defaults).
- **5-Year Horizon (`Q4 2026 → Q4 2031`):** Mean AI revenue `$968B`, energized power `247.5 GW` (`215–282 GW`), US–China gap `+0.66`, AL5 RSI `1.41%` (`22.1%` under Scaling Maximalist), Broad AGI deployed `0.01%` (deployment lag gap `1.43%`), Taiwan rupture `10.49%`, catastrophic alignment/bio `0.118%`.
- **10-Year Horizon (`Q4 2026 → Q4 2036`):** Mean AI revenue `$2.18T`, energized power `346.3 GW` (`291–408 GW`), US–China gap `+0.63`, AL5 RSI `36.2%`, Cognitive AGI `53.1%`, Broad AGI deployed `49.2%`, meaningful bilateral treaty `7.4%`, Taiwan rupture `20.7%`, unipolar ASI escape `1.26%`, and emergent **catastrophic alignment/bio tail `33.9%`** under uncoordinated racing (with `do(Mandatory Safety Eval Gate)` raising alignment assurance by `+0.404` at a `-3.88%` RSI / `-$112.5B` revenue tradeoff).

---

## Repository Structure

| Directory | Description |
|---|---|
| [`v5/`](v5/) | **Flagship Verified Production GPU Engine (`v5.2`)** — Multi-chain quarterly SMC, temporal holdout, 7-agent MARL + NashConv guard, 20k micro-contagion, matched-control `do()` counterfactuals, defensive-mixture worldview invariance, BIC-GMM/PRIM/CART, bootstrap Sobol, falsifiable 12/24m ledger, browser Prior Explorer (`v5/explorer/index.html`), full L4 GPU results (`v5/results/`), and 35-item adversarial audit trail ([`v5/REDTEAM_V5_AUDIT.md`](v5/REDTEAM_V5_AUDIT.md)). |
| [`v4/`](v4/) | **Prior Production GPU Engine (`v4.2`)** — Bayesian SMC calibration, 7-agent MARL self-play, 20k-node micro-contagion graph, batched Neural/PUCT MCTS, Au & Beck splitting, unsupervised clustering, Sobol sensitivity, plus full L4 results & checkpoints (`v4/results/`). See [`v4/AUDIT_REPORT.md`](v4/AUDIT_REPORT.md) and [`v4/REDTEAM_V41_FIXES.md`](v4/REDTEAM_V41_FIXES.md). |
| [`v3/`](v3/) | Multi-core CPU Node.js (`worker_threads`) Stock-Flow + 6-agent QRE game-theoretic prototype with 2022–2026 hindcast validator and unsupervised clustering. |
| [`v2/`](v2/) | Baseline annual-step MCTS + 1.635M-rollout Monte Carlo + 5-worldview Bayesian sensitivity engine (`mcts_engine.mjs`), empirical November 2026 anchor (`baseline_2026.json`), and ranked trajectory catalog (`v2/results/FULL_TRAJECTORY_CATALOG.md`). |
| [`scripts/`](scripts/) | Static schema, JAX-purity, red-team guard, and Linux LF verifiers (`verify_v5_static.mjs`, `verify_v4_static.mjs`) plus closed-domain CRPS/Brier ledger scorer (`score_ledger.py`). |
| [`docs/`](docs/) | `v5` architecture & physics roadmap ([`docs/V5_PLAN.md`](docs/V5_PLAN.md)) and scientific validation / peer-review protocol ([`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md)). |

---

## Reproduction Quickstart

### Flagship `v5` (NVIDIA CUDA 12+ GPU, e.g., L4 24 GB)
```bash
cd v5
bash setup_vm.sh
source .venv_v5/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Fast ~6-minute sanity check
python -u run_v5.py --preset smoke --worldview empirical_baseline

# Full ~10.5-minute L4 GPU production sweep (65,536 20k-node rollouts/horizon)
python -u run_v5.py --preset full --worldview empirical_baseline

# Score the falsifiable 12/24-month ledger once real-world actuals arrive
python ../scripts/score_ledger.py --ledger results/empirical_baseline/prediction_ledger.json --actuals actuals.json
```

### Static Verification & Legacy Sweeps (Node.js 20+)
```bash
# Static schema, red-team regression & Explorer JS syntax verifier for v5
node scripts/verify_v5_static.mjs

# Static verifier for v4
node scripts/verify_v4_static.mjs

# Legacy v2 MCTS sweep (~23s)
node v2/mcts_engine.mjs && node v2/summarize_results.mjs

# Legacy v3 multi-core CPU engine
node v3/run_v3.mjs --fast
```

## License

[MIT](LICENSE)
