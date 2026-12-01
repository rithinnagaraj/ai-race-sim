# `ai-race-sim` — Multi-Agent Stock-Flow & Scenario Simulation of the Global AI Race

A multi-horizon **prior-conditioned scenario & policy simulation engine** exploring how the global AI race unfolds over **3-year (2026–2029)**, **5-year (2026–2031)**, and **10-year (2026–2036)** horizons, anchored to empirical 2022–2026 ground truth ([`v5/data/historical_2022_2026.csv`](v5/data/historical_2022_2026.csv)).

> [!WARNING]
> **v5.4 code, v5.3 results.** The code on this branch is `v5.4` (see [`v5/CHANGES_V5.4.md`](v5/CHANGES_V5.4.md)). The numbers quoted further down this README and everything under `v5/results/` were produced by `v5.3` and are **stale** until the full preset is re-run. The v5.4 changes (behaviour-prior MARL training, transient catastrophe shock, debt identity, removed revenue penalty) are expected to move the capex ledger and the long-horizon milestones. The calibration series in `v5/data/` are author estimates without per-value citations yet (see [`v5/data/SOURCES.md`](v5/data/SOURCES.md)).

> **Epistemic Scope:** Six historical parameters are calibrated via quarterly SMC against 2022–2026 data; the remaining eight long-horizon parameters (`paradigm_ceiling`, `rlvr_to_rd_generalization`, `taiwan_base_hazard`, etc.) are **unfitted external priors**. Accordingly, 10-year RSI, Broad AGI, and catastrophe probabilities are **prior-conditioned scenario projections** (reported with `±15%` cutoff sensitivity bands), Stage 1B is an **in-model parameter sensitivity check** (not an untouched out-of-sample test), Stage 2 verifies **approximate IPPO best-response stability** (not guaranteed Nash equilibrium), and Stage 3B is a **2-Stage Paired-CRN Strategic Fork Tree** (not Monte Carlo Tree Search).

The flagship **`v5/` (`v5.3`, three-round red-team & peer-review overhauled)** architecture runs end-to-end in **~11 minutes on a single NVIDIA L4 (24 GB) GPU** using pure JAX/CUDA 12 and passes an **11-test behavioral physics suite** ([`scripts/test_v5_physics.py`](scripts/test_v5_physics.py)):

1. **Strict Stock-Flow Consistent (SFC) World Physics (`dt = 0.25 yr`, 68-field `MacroState`):** 100% FCF-gap-to-debt conservation (zero leak), explicit 16-quarter power/DC FIFO queues with DC retirements, `0.0 GW` commitment floor, war/credit cancellation drag, and symmetric BTM/moratorium regimes; 20-quarter allied vs. China fab pipelines; 16-quarter GPU vintage depreciation; smooth CES serving-capacity ceiling on revenue; single-counted dual-channel Taiwan shock; endogenous Taylor-rule rates & leverage-gated smooth debt-rollover cliff; smooth probabilistic catastrophe risk with real post-catastrophe economic/moratorium consequences (`-3.2%` GDP drag, `-45%` revenue freeze, `-72%` training moratorium); pure-physics action mechanics (zero hardcoded reward bribes); and `historical_mode` crisis suppression during 2022–2026 fitting.
2. **Stage 1 — Quarterly Time-Series SMC Calibration & In-Model Parameter Check:** Differentiable MAP warm-start (`optax.adam`) + GPU-vectorized **Multi-Chain Adaptive Tempered SMC** (`4,096` particles × `4` chains) over 6 historically identifiable parameters (`PPC 90%: 9/10`, `Max Split-R_hat: 1.0012`, `3/6` shrunk `<0.85`), with 8 external worldview parameters strictly separated so SMC posteriors are preserved bit-for-bit across all 5 worldviews. Propagates calibrated Q4 2026 initial-state uncertainty into Stages 2 & 3. Stage 1B (2022–2024 → 2025–2026 parameter check): `89.1%` 90% coverage, `+0.005` CRPS skill (`5/8` beating OLS).
3. **Stage 2 — 7-Agent Multi-Seed IPPO Self-Play, Approximate BR Stability & Historical Continuity:** Pure-JAX vectorized IPPO with Q40 terminal-value `V(s_T)` bootstrapping across **5 institutional trade-off archetypes** (*Empirical Balanced*, *Hubristic FOMO Race*, *Precautionary Safety*, *Geopolitical Hardline*, *Frugal ROI-Disciplined*) and `32-D` bounded observability. Verified via 80-update shift-invariant RL best-response checks (**5/5 `PASS`**, `0.039σ–0.058σ` / `0.65%–0.97%` norm). Stage 2B transparently audits MARL policies rolled over 2022–2026 (`4/7` Q4 2026 targets inside MARL 90% band; MARL cuts capex more aggressively than the historical heuristic, disclosed explicitly).
4. **Stage 3 — 20,000-Node Micro-Contagion + Seed-Clustered `do()` Counterfactuals + Rare Tails + BIC-GMM/PRIM/CART + Sobol + Falsifiable Ledger & Explorer:**
   - **20,000-node micro-economy** (systemic-lender hub credit network via Gumbel top-k without replacement, 3-round DebtRank cascade, enterprise adoption/churn, proportional labor displacement & K-Gini).
   - **Matched-Control `do()` Counterfactuals** with seed-clustered 90% CIs, explicit placebo-drift `(noise)` gating (placebo drift slashed 28× to `+0.0036`), and direct `catastrophic_failure` & `refinancing_cliff_ever` ATE tracking.
   - **Exact External-Prior Worldview-Invariance Matrix** (`11.8%–71.4%` ESS across all 5 presets) + interactive browser **Prior & Policy Explorer** ([`v5/explorer/index.html`](v5/explorer/index.html)).
   - **Au & Beck Multilevel Subset Simulation** with empirical chain correlation (`1 + gamma_k`) and exact log-normal 95% CIs, plus a **2-Stage Paired-CRN Strategic Fork Tree**.
   - **BIC-GMM Regime Discovery**, **Absolute-Threshold PRIM/CART Boxes** (non-tautological Normal-Tech plateau), **Bootstrap Sobol Sensitivity with Law-of-Total-Variance Parameter Share** & rare-binary guard, and a **12/24-Month Ledger** separating `market_observable` series from `model_proxy_index` series.

---

## Headline `v5.3` Scenario Results (L4 GPU Production Sweep, `65,536` Rollouts / Horizon)

Full metrics, regime tables, PRIM rules, seed-clustered `do()` counterfactuals, worldview-invariance matrix, rare-event tails, and Sobol drivers are in [`v5/results/empirical_baseline/v5_emergent_report.md`](v5/results/empirical_baseline/v5_emergent_report.md); near-term forecasts are in [`v5/results/empirical_baseline/prediction_ledger.md`](v5/results/empirical_baseline/prediction_ledger.md).

- **12- & 24-Month Market-Observable Ledger (`Q4 2027` / `Q4 2028`):** Big-5 AI capex P50 `$566B` (`P10–P90: $496B–$707B`) → `$469B` (`$379B–$658B`), direct AI revenue `$279B` → `$406B`, global energized DC power `126.8 GW` → `154.7 GW`, AI/neocloud credit spread `201 bps` → `162 bps`. *(Internal proxy indices reported separately: US-open gap `0.414 → 0.415`, HBM adequacy `0.774 → 0.792`.)*
- **3-Year Horizon (`Q4 2026 → Q4 2029`):** Mean AI revenue `$575B`, energized power `186.9 GW` (`P10–P90: 165.8–209.8 GW`), US–China gap `+0.67`, RSI `0.01%` (`±15%` cutoff band `[0.0, 0.06, 2.27]%`), Broad AGI `0.0%`, Rollover Cliff ever-active `5.3%`, Taiwan rupture `6.2%` (Subset Sim `6.69%`), catastrophic tail `0.025%`.
- **5-Year Horizon (`Q4 2026 → Q4 2031`):** Mean AI revenue `$930B`, energized power `242.2 GW` (`209.7–276.8 GW`), US–China gap `+0.55`, AL5 RSI `3.25%` (`±15%` band `[0.64, 4.50, 25.82]%`), Cognitive AGI `2.86%`, Broad AGI deployed `0.02%` (`±15%` band `[0.0, 0.02, 4.25]%`), Normal-Tech plateau `30.5%`, Rollover Cliff ever-active `5.35%`, Taiwan rupture `10.46%` (Subset Sim `10.28%`), catastrophic tail `0.005%`.
- **10-Year Horizon (`Q4 2026 → Q4 2036`, prior-conditioned):** Mean AI revenue `$1.84T`, energized power `330.3 GW` (`274.7–392.8 GW`), US–China gap `+0.48`, AL5 RSI `45.4%` (`±15%` cutoff band `[23.7, 47.2, 78.9]%`), Cognitive AGI `67.5%`, Broad AGI deployed `64.1%` (`±15%` band `[21.4, 64.1, 93.5]%`), Normal-Tech plateau `15.9%` (`4.71×` PRIM lift), Rollover Cliff ever-active `5.7%`, systemic credit collapse `1.03%`, Taiwan rupture `20.7%` (Subset Sim `21.05%`), unipolar ASI escape `0.283% [0.236%, 0.339%]`, and **catastrophic alignment/bio tail `0.533% [0.447%, 0.635%]`** (with `do(Mandatory Safety Eval Gate)` cutting 10yr catastrophe by `-0.54%` and raising alignment by `+0.076`, and `do(Compute Licensing Cap)` cutting catastrophe by `-0.54%` at `-24.2%` RSI / `-$246.3B` revenue).

---

## Repository Structure

| Directory | Description |
|---|---|
| [`v5/`](v5/) | **Flagship Production GPU Engine (`v5.3`)** — Documented (not yet per-value cited) 2022–2026 calibration series ([`v5/data/`](v5/data/)), multi-chain quarterly SMC, in-model parameter check, 7-agent IPPO + shift-invariant BR guard + Stage 2B continuity audit, 20k micro-contagion, seed-clustered `do()` counterfactuals, exact external-prior worldview invariance, BIC-GMM/PRIM/CART, bootstrap Sobol + LTV parameter share, 12/24m ledger, browser Prior Explorer ([`v5/explorer/index.html`](v5/explorer/index.html)), full L4 GPU results ([`v5/results/`](v5/results/)), and 51-item three-round adversarial audit trail ([`v5/REDTEAM_V5_AUDIT.md`](v5/REDTEAM_V5_AUDIT.md)). |
| [`v4/`](v4/) | **Prior Production GPU Engine (`v4.2`)** — Bayesian SMC calibration, 7-agent MARL self-play, 20k-node micro-contagion graph, batched Neural/PUCT MCTS, Au & Beck splitting, unsupervised clustering, Sobol sensitivity, plus full L4 results & checkpoints (`v4/results/`). See [`v4/AUDIT_REPORT.md`](v4/AUDIT_REPORT.md) and [`v4/REDTEAM_V41_FIXES.md`](v4/REDTEAM_V41_FIXES.md). |
| [`v3/`](v3/) | Multi-core CPU Node.js (`worker_threads`) Stock-Flow + 6-agent QRE game-theoretic prototype with 2022–2026 hindcast validator and unsupervised clustering. |
| [`v2/`](v2/) | Baseline annual-step MCTS + 1.635M-rollout Monte Carlo + 5-worldview Bayesian sensitivity engine (`mcts_engine.mjs`), empirical November 2026 anchor (`baseline_2026.json`), and ranked trajectory catalog (`v2/results/FULL_TRAJECTORY_CATALOG.md`). |
| [`scripts/`](scripts/) | Behavioral physics test suite (`test_v5_physics.py`, 11 tests), static schema/JAX-purity/red-team/LF verifiers (`verify_v5_static.mjs`, `verify_v4_static.mjs`), and closed-domain CRPS/Brier ledger scorer (`score_ledger.py`). |
| [`docs/`](docs/) | `v5` architecture & physics roadmap ([`docs/V5_PLAN.md`](docs/V5_PLAN.md)) and scientific validation / peer-review protocol ([`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md)). |

---

## Reproduction Quickstart

### Flagship `v5` (NVIDIA CUDA 12+ GPU, e.g., L4 24 GB)
```bash
cd v5
bash setup_vm.sh
source .venv_v5/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Behavioral physics regression suite (11 tests)
python ../scripts/test_v5_physics.py

# Fast ~6-minute sanity check
python -u run_v5.py --preset smoke --worldview empirical_baseline

# Full ~11-minute L4 GPU production sweep (65,536 20k-node rollouts/horizon)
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
