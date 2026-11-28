# AI Race Simulation Engine — `v5` Engine & Physics Roadmap

> **Status:** Proposed Architecture Plan (not yet implemented).
> **Companion Document:** [`docs/RESEARCH_PLAN.md`](RESEARCH_PLAN.md) (Scientific Rigor, Validation & Peer-Review Protocol).
> **Baseline:** Audited against the `v4.2` NVIDIA L4 production sweep ([`v4/results/v4_emergent_report.md`](../v4/results/v4_emergent_report.md) and [`v4/results/calibration_diagnostics.json`](../v4/results/calibration_diagnostics.json)).

## Objective

Upgrade `ai-race-sim` from the `v4.2` GPU-accelerated research prototype into a **decision-grade, physically realistic, causally testable forecasting engine**. Every workstream below focuses specifically on engine mechanics, calibration fidelity, physical/financial/geopolitical dynamics, strategic equilibrium quality, and operational forecasting utility.

---

## 1. Diagnostic Baseline from `v4.2`

### Strengths to Preserve
- **Quarterly Stock-Flow Consistency (SFC):** 16-quarter power/DC FIFO queues, 20-quarter allied vs. China fab pipelines, 16-quarter GPU vintage depreciation, training-vs-inference compute cannibalization, and circular-financing balance sheets.
- **20,000-Node Heterogeneous Micro-Economy:** 3-round DebtRank neocloud/lender contagion cascade, 4,720 multi-sector enterprises, and 15,000 labor cohorts.
- **Emergent Structural Findings:**
  - *Sobol Horizon-Flip:* 3-year AI revenue variance is governed by `enterprise_overhead_mult` ($S_T = 0.722$), flipping by Year 10 to `algo_efficiency_rate` ($S_T = 0.432$) and `paradigm_ceiling` ($S_T = 0.429$).
  - *Export-Control Decay Curve:* US–China frontier lead narrows from `+0.65` (3yr) → `+0.40` (5yr) → `+0.07` (10yr) as `china_indigenization_rate` reaches $S_T = 0.893$ of 10-year gap variance.
  - *RSI Alignment Cliff:* 10-year AL5 RSI breakout (`13.32%`) couples nonlinearly with alignment erosion and an `8.97%` Au & Beck catastrophic alignment/bio tail.
- **Bayesian Identifiability Transparency:** Stage 1 Tempered SMC (`8,192` particles) honestly distinguishes parameters constrained by 2022–2026 history from prior-dominated future parameters.

### Concrete `v4.2` Empirical & Structural Gaps
1. **Partial Historical Calibration (`6/10` PPC targets in 90% CI) & Weak Identifiability:**
   - Q4 2026 AI cloud/API revenue is under-predicted (median `\$138.8B`, 90% CI `[\$73.2B, \$203.3B]` vs. empirical `\$245.0B`, $z = +2.70$).
   - Q4 2026 labor displacement is under-predicted (`1.5%`, 90% CI `[0.6%, 2.4%]` vs. empirical `3.5%`, $z = +3.82$).
   - Q4 2026 open-weight lag is over-predicted (`0.494`, 90% CI `[0.424, 0.568]` vs. empirical `0.400`, $z = -2.13$) and Q4 2024 capex overshoots (`\$425.5B` vs. `\$360.0B`, $z = -2.34$).
   - **8 of 12 structural parameters** barely move from their priors because Stage 1 only conditions on sparse Q8/Q16 scalar snapshots.
2. **Low Cluster Separation (`Silhouette = 0.112–0.135` at `K = 7`):**
   - Forced k-means partitions a mostly continuous bulk manifold rather than isolating discrete multimodal attractors (Taiwan rupture, DebtRank credit freeze, AL5 RSI breakout) from continuous variation.
3. **Under-Dispersed State Variables & `RSI` vs. `Broad AGI` Cliff:**
   - At 3 years, cluster-mean `Energized GW` spans only `200.1–203.3 GW` and `K-Gini` spans `0.194–0.198`.
   - At 10 years, `RSI = 13.32%` while `Broad AGI = 0.04%` — an unmechanistic threshold disconnect.
4. **Missing Realism Channels:**
   - Single-channel Taiwan shock (conflates frontier training compute with broad mature-silicon electronics trade).
   - Smooth/linear neocloud credit drain rather than sharp solvency-triggered contract voiding and debt-rollover cliffs.
   - Unverified MARL convergence (no NashConv exploitability gate), fixed Year-1 MCTS move perturbations instead of equilibrium `do()` interventions, exogenous interest rates, and a single default prior set without a blind temporal backtest.

---

## 2. Quarterly Time-Series Calibration & Blind Out-of-Sample Backtest

### Structural Fixes & Likelihood Upgrade
- **Fix revenue, displacement, and open-weight scaling (`sfc_physics.py`):**
  - Re-calibrate enterprise AI monetization / token-volume scaling to match the empirical Q4 2026 `\$245B` run-rate while preserving realistic negative-FCF pressure across hyperscalers/labs.
  - Re-calibrate task-exposure and junior-cohort displacement elasticity to match the Q4 2026 `3.5%` empirical displacement anchor.
  - Refine open-weight distillation/diffusion lag and 2023–2024 capex ramp dynamics so 2022–2026 in-sample PPC reaches **`9/10`–`10/10`** within the 90% posterior predictive interval.
- **Quarterly time-series likelihoods (`calibration.py`):**
  - Upgrade Stage 1 SMC from Q8/Q16 scalar endpoints to **full 16-quarter trajectories (Q1 2023 → Q4 2026)** across:
    1. Big-5 hyperscaler AI capex (`\$/yr`)
    2. Inference token price deflation (`\$/M` tokens)
    3. METR / SWE-bench autonomous task-horizon doubling
    4. Energized datacenter GW
    5. HBM utilization / tightness
    6. US–China open-weight frontier lag
  - Conditioning on trajectory *slopes, inflections, and curvatures* sharpens posterior shrinkage on historically active parameters (`algo_efficiency_rate`, `enterprise_overhead_mult`, `grid_fab_lead_friction`, `price_erosion_elasticity`, `china_indigenization_rate`).
- **Strict Blind Temporal Backtest (`--backtest`):**
  - Calibrate Stage 1 SMC **strictly on Q4 2022 → Q4 2024** (zero access to 2025–2026 data), roll forward 8 quarters, and score out-of-sample forecasts against 2025–2026 actuals (capex surge to `\$800B`, HBM shortage, open-weight compression, Q4 2026 revenue/GW) using CRPS, log-score, and 90% cone coverage.

> **Identifiability Guardrail:** Keep Stage 1 SMC focused **strictly on parameters identifiable from 2022–2026 history**. Do **not** bloat SMC dimensionality with future-only shock parameters (e.g., Taiwan kinetic hazard, post-RSI alignment scaling, neocloud rollover cliff thresholds, paradigm jump hazards); anchor those externally via Workstream 3.

---

## 3. Worldview Prior Presets & External Empirical/Market Anchors

- **External Empirical & Market Anchoring (`config.py`):**
  - Anchor future-only parameters to explicit, versioned external benchmarks:
    - *Geopolitical hazard:* Prediction-market / base-rate distributions for `taiwan_base_hazard`.
    - *Scaling & compute trade:* Epoch AI compute/data-wall studies and Oct 2026 semiconductor trade-shock analyses for `paradigm_ceiling`, `rlvr_to_rd_generalization`, and dual-channel Taiwan shock elasticities.
    - *AI credit fragility:* 2026 balance-sheet / commercial real-estate & neocloud credit literature for refinancing-cliff thresholds and lender loss-given-default parameters.
- **4 Runnable Worldview Presets (`--worldview <preset>`):**
  1. `scaling_maximalist` — higher `paradigm_ceiling`, stronger `rlvr_to_rd_generalization`, higher algorithmic paradigm-jump hazard.
  2. `normal_tech_skeptic` — tighter `paradigm_ceiling`, higher `enterprise_overhead_mult`, low paradigm-jump weight, slower R&D feedback.
  3. `fast_takeoff` — high `rlvr_to_rd_generalization`, compressed software-to-hardware takeoff lag, lower `safety_defense_scaling`.
  4. `geopolitical_decoupling` — elevated `taiwan_base_hazard`, accelerated `china_indigenization_rate`, higher `espionage_leak_rate` and export-control friction.
- **Worldview-Invariance Matrix:**
  - Automatically summarize which qualitative/quantitative conclusions are **worldview-invariant** (hold across all 4 presets + default empirical posterior) versus **prior-sensitive**.

---

## 4. Upgraded Physical, Financial & Geopolitical Dynamics (New Physics)

### 4.1 Dual-Channel Taiwan Shock Physics
- Split Taiwan contingency physics into two distinct, non-overlapping channels:
  1. **Frontier AI Training-Compute Disruption:** Loss of TSMC leading-edge logic + CoWoS packaging capacity hits TSMC-dependent **US/allied frontier training clusters hardest**, delaying frontier scaling and widening near-term compute scarcity.
  2. **Broad Electronics / Mature-Silicon GNE & Trade Shock:** Disruption to broader semiconductor trade, assembly, and maritime supply chains hits **China's broader manufacturing economy and global trade volumes harder** (consistent with Epoch AI Oct 2026 semiconductor trade-shock modeling).
- **Accounting Guardrail:** Explicitly partition GDP impact weights between the Taiwan trade/silicon shock and energy/grid shocks so aggregate GDP contraction is **never double-counted**.

### 4.2 Sharp Neocloud / Lab-Solvency Debt-Rollover Cliff
- Upgrade `contagion_network.py` and `sfc_physics.py` from linear credit-equity drain to model realistic AI-infrastructure financing fragility:
  - **Thresholded contract voiding:** When frontier-lab solvency or enterprise inference-demand shortfall crosses a critical distress band, take-or-pay neocloud leases experience nonlinear renegotiation/default spikes.
  - **Non-recourse debt-rollover freeze:** Refinancing spreads and rollover refusal rates couple directly to the endogenous policy/sovereign interest rate (Workstream 5) and GPU collateral resale haircuts.
- **JAX Differentiability Guardrail:** Implement the cliff using a **steep smooth logistic sigmoid** (`~2–3%` transition width around the solvency/spread threshold) rather than a hard discontinuous step function so JAX autodiff gradients and MARL value critics remain numerically stable.

### 4.3 Energy/Grid Regimes & Responsive `K-Gini`
- **Endogenous Energy/Grid Regime Branching (`Energized GW`):**
  - Replace near-deterministic queue throughput with branching energy regimes:
    - *Unlock regime:* Permitting reform + behind-the-meter natural gas turbines + accelerated SMR / nuclear uprates.
    - *Bottleneck regime:* High-voltage transformer shortages, regional interconnect backlogs, and local datacenter power moratoria.
  - Target realistic multi-branch 3-year and 5-year dispersion across `Energized GW` (eliminating the `v4.2` 3-year `200–203 GW` compression).
- **Market-Structure Feedback into `K-Gini`:**
  - Couple market structure directly into capital vs. labor income shares, junior-vs-senior wage polarization, and fiscal transfer pressure: closed-weight oligopoly rents widen `K-Gini`, open-weight commoditization compresses frontier rents while broadening SME diffusion, and capex busts trigger cyclical capital-share compression alongside localized tech layoffs.

### 4.4 Alternative Capability-Scaling & `RSI` → `Broad AGI` Alignment
- **Discrete Paradigm-Jump Hazards Alongside Smooth Saturation:**
  - Support a mixture of smooth saturation (`paradigm_ceiling`) and stochastic **discrete algorithmic paradigm-jump hazards** (weighted across the Worldview Presets in Workstream 3) so breakthroughs beyond pure Transformer/RLVR scaling are structurally representable without hardcoding inevitability.
- **Mechanistic `RSI` → `Broad AGI` Linkage:**
  - Define `Broad AGI` transparently as an interpretable **capability + deployment milestone**: cross-domain autonomous task horizon exceeding human-expert thresholds across software/R&D, scientific reasoning, and real-world/embodied orchestration, damped by organizational integration and regulatory verification lags.
  - Eliminates the unexplained `v4.2` gap (`13.32%` RSI vs. `0.04%` Broad AGI at 10yr) so any gap is explicitly attributable to observable embodiment and organizational-diffusion bottlenecks.

---

## 5. MARL Convergence Guard, Equilibrium `do()` Counterfactuals & Macro Block

### 5.1 MARL NashConv Training Guard
- Add an explicit **NashConv / exploitability convergence gate** at the end of Stage 2 training: freeze 6 agents and evaluate whether an unrestricted best-response learner for the 7th agent can meaningfully improve return, verifying trajectories are not distorted by unconverged "dumb agent" artifacts.
- **Compute Guardrail:** Run full 7-agent NashConv verification as a **Stage 2 training gate**, and use lighter warm-started best-response fine-tuning inside downstream counterfactual sweeps to preserve practical L4 GPU runtimes.

### 5.2 Equilibrium Counterfactual Policy Mode (`do()`-Calculus)
- Replace static Year-1 MCTS opening-move perturbations with an explicit causal intervention API (`counterfactuals.py`):
  - `do(strict_export_controls)`
  - `do(allied_fab_subsidy)`
  - `do(compute_licensing_cap)`
  - `do(mandatory_safety_eval_gate)`
- Under each `do()` intervention, **re-optimize rival MARL policies** (mitigating Lucas-critique bias where rivals fail to adapt to policy shifts) and compute equilibrium **Average Treatment Effects (ATE)** with 90% confidence intervals across paired posterior draws.

### 5.3 Lightweight Endogenous Macro Block
- Add a compact Taylor-rule monetary policy rate and sovereign-yield / term-premium feedback loop in `sfc_physics.py`:
  - AI productivity booms generate disinflationary pressure (lowering neutral/policy rates and easing capex financing).
  - Energy bottlenecks or Taiwan silicon/trade ruptures generate stagflationary supply shocks (pushing up yields and directly triggering the Workstream 4.2 neocloud debt-rollover cliff).

---

## 6. RAND-Style Scenario Discovery, Falsifiable Prediction Ledger & Interactive Explorer

- **Density/BIC Regime Detection + Rule Induction (`clustering_and_sobol.py`):**
  - Replace forced `K = 7` k-means with **HDBSCAN** (explicitly separating discrete multimodal attractors from continuous bulk) and/or **BIC-selected GMM**.
  - Add **PRIM (Patient Rule Induction Method) / CART** rule induction to emit actionable, human-readable threshold boxes with coverage, density, and lift (e.g., *"When `enterprise_overhead_mult > X` AND `china_indigenization_rate > Y`, Regime Z occurs with P% probability"*).
- **Falsifiable 12- and 24-Month Prediction Ledger (`v5/results/prediction_ledger.json` + `.md`):**
  - Auto-export date-stamped quarterly P10/P50/P90 forecasts and event probabilities for externally observable series: Big-5 AI capex, AI cloud/API revenue, energized GW, open-weight frontier lag, HBM utilization, and neocloud credit spreads.
  - Ship `scripts/score_ledger.py` to compute live **Brier** and **CRPS** scores as real 2027–2028 data arrives.
- **Interactive Prior Explorer:**
  - Build a lightweight static web UI or notebook consuming saved `v5` rollout artifacts and performing fast importance-reweighting over user-adjusted priors so researchers can explore shifts in regime odds, Sobol drivers, PRIM boxes, and `do()` policy leverage live without re-running the GPU sweep.

---

## Suggested Implementation Phases & Engineering Acceptance Gates

| Phase | Included Workstreams | Target Acceptance Gate |
|---|---|---|
| **Phase A — Physics & Calibration** | Workstreams 2 & 4 | In-sample 2022–2026 PPC ≥ `9/10`; blind 2022–2024 → 2025–2026 backtest ≥ `75%` coverage beating naive drift on CRPS; 3yr `Energized GW` P10–P90 spread ≥ `30 GW`; smooth logistic refinancing cliff gradient-stable in JAX; dual-channel Taiwan shock double-count check = `0`. |
| **Phase B — Worldviews & Scenario Discovery** | Workstreams 3 & 6 | All 4 worldview presets + empirical baseline run from CLI with Worldview-Invariance Matrix; HDBSCAN/GMM isolates discrete tails vs. continuous bulk; PRIM/CART outputs high-lift (`≥ 2.0`) boxes per major tail; prediction ledger + explorer export cleanly. |
| **Phase C — Equilibrium Policy & Macro** | Workstream 5 | Stage 2 NashConv gate passes across all 7 agents; endogenous Taylor-rule rate feeds into neocloud rollover spreads; 4 `do()` counterfactuals report adapted-rival ATEs with 90% CIs. |
