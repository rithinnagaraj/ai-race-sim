# AI Race Simulation Engine — v3 Architecture

Adversarial upgrade over v2 (`../v2/mcts_engine.mjs`), replacing passive annual event rolls and hand-coded scenario labels with **quarterly stock-flow physics**, **6-player bounded-rationality game theory**, **unsupervised emergent trajectory discovery**, **multi-agent strategic MCTS**, **rare-event subset simulation**, **historical 2022–2026 hindcast validation**, and **Sobol global sensitivity analysis**.

Zero external dependencies — runs purely on Node.js (`v24+`) using multi-core `node:worker_threads`.

## Module Map

| File | Responsibility |
|---|---|
| `config.mjs` | Explicit physical/financial initial conditions for **Q4 2022** (hindcast) and **Q4 2026** (forecast), 10 Sobol structural uncertainty bounds, 5 expert worldviews, and 8 empirical Q4 2026 validation targets. |
| `sfc_physics.mjs` | Quarterly (`dt = 0.25 yr`) Stock-Flow Consistent engine: 16-quarter GW power FIFO pipeline, 20-quarter allied/China fab FIFO pipelines, 16-quarter GPU vintage depreciation, training-vs-inference compute cannibalization, endogenous revenue/FCF/circular-financing balance sheet & credit spreads, 5-axis jagged capability vectors (`code_math`, `long_horizon_agency`, `ai_rd`, `cyber_bio`, `physical_wetlab`), state weight-exfiltration/espionage, Hawkes self-exciting crisis jump cascades, macro rates/GDP cycle, and US election/demographic clocks. |
| `agents.mjs` | 6-actor Quantal Response Equilibrium (QRE) strategic decision layer (`us_closed`, `open_disruptors`, `china_stack`, `capital_markets`, `us_gov`, `middle_powers`) choosing concrete moves each quarter via noisy expected-utility best-response. |
| `mcts_strategic.mjs` | **Multi-Agent Strategic MCTS** (PUCT over annual coalition strategic forks with counterfactual leverage scoring) + **Au & Beck Multilevel Subset Simulation** (variance-reduced probability estimation for rare tails down to ~1e-4). |
| `clustering_and_sobol.mjs` | **Zero-Prior Unsupervised Emergent Clustering** (18-D standardized path features, multi-start K-Means++ with Silhouette auto-selection of `K ∈ [6, 10]`, exact medoid extraction, a-posteriori descriptor generation) + **Saltelli/Sobol Global Sensitivity** (`S_1` & `S_T` via Halton quasi-random sequences + common random numbers). |
| `hindcast.mjs` | **Historical Hindcast Validator (Q4 2022 → Q4 2026)**: rolls forward 16 quarters from Nov 2022 and scores simulated Q4 2026 distributions against 8 real empirical targets via z-score, 80% cone coverage, and CRPS. |
| `worker.mjs` | Multi-core `worker_threads` rollout worker. |
| `run_v3.mjs` | End-to-end 6-stage CLI orchestrator exporting JSON, CSVs, and Markdown reports to `v3/results/`. |

## How to Run (when ready)

```bash
# 1. Validate historical physics only (Q4 2022 → Q4 2026)
node v3/run_v3.mjs --hindcast-only

# 2. Fast end-to-end test across all 6 stages (~15-25s)
node v3/run_v3.mjs --fast

# 3. Full production multi-core sweep across 3-, 5-, and 10-year horizons
node v3/run_v3.mjs
```
