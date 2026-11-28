# `ai-race-sim` — Multi-Agent MCTS & Stock-Flow Simulation of the Global AI Race

A multi-horizon forecasting engine predicting how the global AI race unfolds over **3-year (2026–2029)**, **5-year (2026–2031)**, and **10-year (2026–2036)** horizons, anchored to empirical late-November 2026 ground truth.

The flagship **`v4/` ("Lean+" v4.2)** architecture runs end-to-end in **~6 minutes on a single NVIDIA L4 (24 GB) GPU** using pure JAX/CUDA 12:

1. **Quarterly Stock-Flow Consistent (SFC) World Physics (`dt = 0.25 yr`):** Explicit 16-quarter power/DC FIFO queues, 20-quarter allied vs. China fab pipelines, 16-quarter GPU vintage depreciation, training-vs-inference compute cannibalization, endogenous revenue/FCF/circular-financing balance sheets, Jevons-vs-commoditization token price elasticity, latent Transformer/RLVR architectural ceilings (`paradigm_ceiling`), 5-axis jagged capability vectors, weight exfiltration/espionage, Hawkes self-exciting crisis jump cascades, and macro/election/demographic clocks.
2. **Stage 1 — 2022–2026 Historical Bayesian Calibration:** Differentiable MAP warm-start (`optax.adam`) + GPU-vectorized **Adaptive Tempered SMC** (`8,192` particles) fitting 12 structural parameters against empirical Q4 2024 and Q4 2026 checkpoints.
3. **Stage 2 — 7-Agent Multi-Seed Deep MARL Self-Play:** Pure-JAX vectorized IPPO across **5 distinct institutional trade-off archetypes** (*Empirical Balanced*, *Hubristic FOMO Race*, *Precautionary Safety*, *Geopolitical Hardline*, *Frugal ROI-Disciplined*) with bounded sectoral observability (`~90M` environment steps).
4. **Stage 3 — Eval-Only 20,000-Node Heterogeneous Micro-Contagion + Neural/PUCT MCTS + Rare Tails + Emergent Clustering + Sobol Sensitivity:**
   - **20,000-node micro-economy** (`80` neoclouds/labs + `200` lenders in a 3-round DebtRank circular-financing cascade, `4,720` multi-sector enterprises, `15,000` heterogeneous labor cohorts).
   - **Batched Neural/PUCT Strategic MCTS** evaluating Year-1 coalition forks and Year-2 counter-moves.
   - **Au & Beck Multilevel Subset Simulation** for rare tail risks (alignment/bio catastrophe, Taiwan rupture, systemic credit collapse).
   - **Zero-Prior Unsupervised Emergent Clustering** (GPU K-Means++ with Silhouette selection over 24-D macro+micro features — no hand-coded scenario buckets).
   - **Saltelli/Sobol Global Sensitivity** (`S_1`, `S_T`) over the calibrated `[P02, P98]` posterior.

---

## Headline De-Biased `v4.2` Findings (L4 GPU Production Sweep)

Full metrics, centroids, medoid paths, MCTS forks, rare-event tails, and Sobol drivers are in [`v4/results/v4_emergent_report.md`](v4/results/v4_emergent_report.md).

### 3-Year Horizon (Q4 2026 → Q4 2029)
- **#1 (`21.36%`):** *Inference-Saturated Fleet + Open-Weight Commoditization + K-Shaped Labor Polarization* — \$571B/yr AI rev, +1.01% GDP lift, 203 GW, US lead `+0.66`.
- **#2 (`20.45%`):** *High-ROI Post-Normalization Expansion + Accelerated Frontier Scaling + US Frontier Lead* — \$640B/yr rev, +1.13% GDP lift, widest US lead `+0.80`.
- **#3 (`16.87%`):** *Training-Heavy Compute Allocation + Broadly Absorbed Labor Transition + US Frontier Lead* — \$516B/yr rev, slower adoption (`42.9%`), US lead `+0.77`.
- *Notable tails:* Architectural Scaling Plateau (`12.62%`), Populist Backlash & Eroded Alignment (`10.41%`), Taiwan Silicon Rupture & Stagflation (`8.76%`, `-0.15%` GDP, `35.4%` DebtRank credit defaults).

### 5-Year Horizon (Q4 2026 → Q4 2031)
- **#1 (`22.13%`):** *High-ROI Post-Normalization Expansion + Inference-Saturated Fleet + K-Shaped Labor Polarization* — \$997B/yr rev, +1.43% GDP lift, 261 GW, US lead `+0.45`.
- **#2 (`17.63%`):** *Architectural Scaling Plateau ("Normal Technology") + Open-Weight Commoditization + High Alignment Assurance* — `AI R&D = 2.66`, \$844B/yr rev, `alignment = 0.773`.
- **#3 (`16.47%`):** *High-ROI Expansion + Accelerated Frontier Scaling + US Frontier Lead* — \$1.06T/yr rev, +1.54% GDP lift, `AI R&D = 3.52`, US lead `+0.57`.
- *Notable tails:* Populist Backlash & Regulatory Drag (`14.52%`), Taiwan Silicon Rupture & Stagflation (`15.12%` combined across 2 clusters, `20–22%` DebtRank defaults).

### 10-Year Horizon (Q4 2026 → Q4 2036)
- **#1 (`27.59%`):** *Managed Bipolar Equilibrium + Multilateral Compute Governance* — \$1.54T/yr rev, +1.22% electrification-scale GDP lift, 349 GW, near US–China parity (`+0.09`).
- **#2 (`15.81%`):** *Architectural Scaling Plateau ("Normal Technology") + Open-Weight Commoditization* — `AI R&D = 3.09`, \$1.25T/yr rev, +0.93% GDP lift, US–China parity (`+0.05`).
- **#3 (`14.06%`):** *Low-Friction Enterprise Diffusion + High Alignment Assurance + Unregulated Competitive Market* — `77.9%` adoption, \$1.52T/yr rev, `alignment = 0.662`.
- *Notable runner-ups & tails:* **#4 (`12.04%`)** *AL5 RSI / Frontier Breakout* (`AI R&D = 4.81`, \$1.74T/yr, eroded alignment `0.281`), Taiwan Silicon Rupture & Stagflationary Blocs (`30.50%` combined across `#5–#7`), and **Au & Beck Catastrophic Alignment/Bio Tail = `8.97%`**.

---

## Repository Structure

| Directory | Description |
|---|---|
| [`v4/`](v4/) | **Flagship GPU-Accelerated JAX Engine (`v4.2`)** — Bayesian SMC calibration, 7-agent MARL self-play, 20k-node micro-contagion graph, batched Neural/PUCT MCTS, Au & Beck splitting, unsupervised clustering, Sobol sensitivity, plus full L4 results & checkpoints (`v4/results/`). See [`v4/AUDIT_REPORT.md`](v4/AUDIT_REPORT.md) and [`v4/REDTEAM_V41_FIXES.md`](v4/REDTEAM_V41_FIXES.md) for the full adversarial audit trail. |
| [`v3/`](v3/) | Multi-core CPU Node.js (`worker_threads`) Stock-Flow + 6-agent QRE game-theoretic prototype with 2022–2026 hindcast validator and unsupervised clustering. |
| [`v2/`](v2/) | Baseline annual-step MCTS + 1.635M-rollout Monte Carlo + 5-worldview Bayesian sensitivity engine (`mcts_engine.mjs`), empirical November 2026 anchor (`baseline_2026.json`), and ranked trajectory catalog (`v2/results/FULL_TRAJECTORY_CATALOG.md`). |
| [`scripts/`](scripts/) | Static schema, import, delimiter, and Linux LF verification script (`verify_v4_static.mjs`). |
| [`docs/`](docs/) | Proposed `v5` engine & physics roadmap ([`docs/V5_PLAN.md`](docs/V5_PLAN.md)) and scientific validation / peer-review protocol ([`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md)). |

---

## Reproduction Quickstart

### Flagship `v4` (NVIDIA CUDA 12+ GPU, e.g., L4 24 GB)
```bash
cd v4
bash setup_vm.sh
source .venv_v4/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Fast 3-minute sanity check
python run_v4.py --preset smoke

# Full ~6-minute L4 GPU production sweep
python run_v4.py --preset full
```

### Static Verification & Legacy CPU Sweeps (Node.js 20+)
```bash
# Static schema & import verifier for v4
node scripts/verify_v4_static.mjs

# Legacy v2 MCTS sweep (~23s)
node v2/mcts_engine.mjs && node v2/summarize_results.mjs

# Legacy v3 multi-core CPU engine
node v3/run_v3.mjs --fast
```

## License

[MIT](LICENSE)
