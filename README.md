# `ai-race-sim` — Multi-Agent Stock-Flow & Scenario Simulation of the Global AI Race

A multi-horizon **prior-conditioned scenario & policy simulation engine** exploring how the global AI race unfolds over **3-year (2026–2029)**, **5-year (2026–2031)**, and **10-year (2026–2036)** horizons, anchored to empirical 2022–2026 ground truth ([`v5/data/historical_2022_2026.csv`](v5/data/historical_2022_2026.csv)).

> [!IMPORTANT]
> **Current version: `v5.6`** (branch `v5.4-hardening`). The code, the results under [`v5/results/`](v5/results/) and the headline numbers below are all from the same v5.6 full run on an NVIDIA L4. Change logs: [`v5/CHANGES_V5.4.md`](v5/CHANGES_V5.4.md), [`v5/CHANGES_V5.6.md`](v5/CHANGES_V5.6.md). Limitations: [`v5/LIMITATIONS.md`](v5/LIMITATIONS.md).

> **Epistemic scope:** Seven parameters are fitted by quarterly SMC to 2023–2026 data. The capex series is sourced from company filings; the other seven series are still author estimates (see [`v5/data/SOURCES.md`](v5/data/SOURCES.md)). Eight long-horizon parameters (`paradigm_ceiling`, `rlvr_to_rd_generalization`, `taiwan_base_hazard`, …) are **unfitted external priors**, so 10-year RSI, Broad AGI and catastrophe rates are **assumption-conditional scenario projections**, reported with ±15% threshold-sensitivity bands. Stage 1B is an in-model parameter check, not an untouched out-of-sample test. Stage 2 agents are **behaviour-anchored** (KL prior toward the calibrated heuristic) and are **not** an equilibrium: the measured best-response gain is about 1 SD of episode return. Stage 3B is a two-stage fork tree, not Monte Carlo tree search.

The flagship **`v5/` (`v5.6`)** engine runs end-to-end in about **15 minutes on a single NVIDIA L4 (24 GB)** using pure JAX/CUDA 12. It passes a 14-test pytest suite ([`v5/tests/`](v5/tests/)) and an 11-test behavioural script ([`scripts/test_v5_physics.py`](scripts/test_v5_physics.py)). The component descriptions below date from v5.3; see the change logs for what v5.4–v5.6 changed.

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

## Headline `v5.6` Results (L4 GPU, `65,536` rollouts per horizon)

Full metrics: [`v5/results/empirical_baseline/v5_emergent_report.md`](v5/results/empirical_baseline/v5_emergent_report.md). Ledger: [`prediction_ledger.md`](v5/results/empirical_baseline/prediction_ledger.md). Validation: [`results/validation/`](v5/results/validation/). Ablations: [`empirical_baseline__ablation_table.md`](v5/results/empirical_baseline__ablation_table.md).

**Validation**

| Check | Result |
|---|---|
| Agents replay 2022–2026 (continuity gate) | **CONSISTENT**: 7/7 targets in band; Q4-2026 capex, revenue and GW within e^−0.15, e^−0.13 and e^−0.01 of target |
| Parameter recovery (20 synthetic truths) | 6/7 fitted parameters identified; `china_indigenization_rate` is not |
| Posterior predictive checks | 9/10 (miss: 2024-Q4 capex, model $465B vs real $334B; see LIMITATIONS) |
| Backtest, capex (fit 2023–24, score 2025–26) | Beats linear trend (+0.52), random walk with drift (+0.41) and no-change (+0.66) on CRPS |
| Backtest, all 8 series | Slightly worse than simple baselines (−0.07 vs linear trend, −0.04 vs random walk with drift); 7 of 8 series are still unsourced |
| Rare-event cross-check (subset sim vs direct MC) | Taiwan agrees at all horizons; catastrophe agrees at 3 and 10 years, disagrees at 5 years (both < 0.07%) |

**Near-term ledger (falsifiable)**

| Series | 12m (Q4 2027) P10 / P50 / P90 | 24m (Q4 2028) P10 / P50 / P90 |
|---|---|---|
| Big-5 AI capex ($B/yr) | 804 / **1,015** / 1,153 | 734 / **1,095** / 1,265 |
| Direct AI revenue ($B/yr, unsourced series) | 246 / **305** / 355 | 359 / **452** / 534 |
| Energized DC power (GW, total-DC concept) | 119 / **130** / 142 | 142 / **161** / 179 |
| AI credit spread (bps) | 133 / **169** / 320 | 123 / **164** / 310 |

**Scenario projections (assumption-conditional)**

| | 3-year (2029) | 5-year (2031) | 10-year (2036) |
|---|---:|---:|---:|
| RSI (±15% threshold band) | 0.02% [0.0, 1.95] | 1.6% [0.3, 15.5] | 20.7% [8.0, 54.7] |
| Broad AGI deployed (±15% band) | 0.0% | 0.02% [0.0, 2.7] | 20.4% [3.0, 74.7] |
| Catastrophic alignment/bio | 0.002% | 0.017% | 0.33% |
| Taiwan rupture | 6.1% | 10.3% | 19.2% |
| Refinancing cliff ever active* | 37% | 75% | ~100% |
| Systemic credit collapse* | 7.9% | 11.9% | 35.7% |

\* **Credit-stress results are conditional and fragile.** With sourced capex (~$950B run-rate) far above the model's AI revenue ($245–450B), debt accumulates. The direction matches IMF/BIS reports of negative hyperscaler FCF, but the size depends on the unsourced revenue series and the hand-set credit thresholds (see LIMITATIONS).

**What drives the 10-year headlines (ablations, fixed policies)**

| 10-year | Full | Heuristic agents | No paradigm jumps | No RSI boost | No ceiling floor |
|---|---:|---:|---:|---:|---:|
| Broad AGI | 20.4% | 11.9% | 16.2% | 19.8% | 20.4% |
| RSI | 20.7% | 15.0% | 17.5% | 20.7% | 20.7% |

**Policy counterfactuals (10-year, seed-clustered, above placebo):**
- Compute licensing cap: RSI −14.3 pp, catastrophe −0.27 pp, revenue −$198B.
- Mandatory safety eval gate: RSI −5.4 pp, catastrophe −0.27 pp, alignment +0.03, revenue −$41B.
- Export controls and fab subsidies: effects mostly below placebo noise.

---

## Repository Structure

| Directory | Description |
|---|---|
| [`v5/`](v5/) | **Flagship GPU Engine (`v5.6`)** — Calibration data with sourced Big-5 capex ([`v5/data/`](v5/data/)), pytest suite ([`v5/tests/`](v5/tests/)), validation harnesses ([`v5/validation/`](v5/validation/)), ([`v5/data/`](v5/data/)), multi-chain quarterly SMC, in-model parameter check, 7-agent IPPO + shift-invariant BR guard + Stage 2B continuity audit, 20k micro-contagion, seed-clustered `do()` counterfactuals, exact external-prior worldview invariance, BIC-GMM/PRIM/CART, bootstrap Sobol + LTV parameter share, 12/24m ledger, browser Prior Explorer ([`v5/explorer/index.html`](v5/explorer/index.html)), full L4 GPU results ([`v5/results/`](v5/results/)), and 51-item three-round adversarial audit trail ([`v5/REDTEAM_V5_AUDIT.md`](v5/REDTEAM_V5_AUDIT.md)). |
| [`v4/`](v4/) | **Prior Production GPU Engine (`v4.2`)** — Bayesian SMC calibration, 7-agent MARL self-play, 20k-node micro-contagion graph, batched Neural/PUCT MCTS, Au & Beck splitting, unsupervised clustering, Sobol sensitivity, plus full L4 results & checkpoints (`v4/results/`). See [`v4/AUDIT_REPORT.md`](v4/AUDIT_REPORT.md) and [`v4/REDTEAM_V41_FIXES.md`](v4/REDTEAM_V41_FIXES.md). |
| [`v3/`](v3/) | Multi-core CPU Node.js (`worker_threads`) Stock-Flow + 6-agent QRE game-theoretic prototype with 2022–2026 hindcast validator and unsupervised clustering. |
| [`v2/`](v2/) | Baseline annual-step MCTS + 1.635M-rollout Monte Carlo + 5-worldview Bayesian sensitivity engine (`mcts_engine.mjs`), empirical November 2026 anchor (`baseline_2026.json`), and ranked trajectory catalog (`v2/results/FULL_TRAJECTORY_CATALOG.md`). |
| [`scripts/`](scripts/) | Behavioural physics script (`test_v5_physics.py`, 11 tests), ablation table builder (`compare_ablations.py`), static schema/JAX-purity/red-team/LF verifiers (`verify_v5_static.mjs`, `verify_v4_static.mjs`), and closed-domain CRPS/Brier ledger scorer (`score_ledger.py`). |
| [`docs/`](docs/) | `v5` architecture & physics roadmap ([`docs/V5_PLAN.md`](docs/V5_PLAN.md)) and scientific validation / peer-review protocol ([`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md)). |

---

## Reproduction Quickstart

### Flagship `v5` (NVIDIA CUDA 12+ GPU, e.g., L4 24 GB)
```bash
cd v5
bash setup_vm.sh
source .venv_v5/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Tests: pytest suite (14) + behavioural script (11)
JAX_PLATFORMS=cpu pytest tests -q
python ../scripts/test_v5_physics.py

# Fast ~6-minute sanity check
python -u run_v5.py --preset smoke --worldview empirical_baseline

# Full ~15-minute L4 GPU production sweep (65,536 20k-node rollouts/horizon)
# Validation: python -u validation/param_recovery.py; python -u validation/tune_behavior_prior.py --configs 0.50:0.50:1
# Ablations: python -u run_v5.py --preset full --stage eval --ablate rsi_boost  (then ../scripts/compare_ablations.py)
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
