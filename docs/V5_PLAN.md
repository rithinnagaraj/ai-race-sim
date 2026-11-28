# AI Race Simulation Engine — Proposed `v5` Upgrade Roadmap

> **Status:** Potential / Proposed Architecture Plan (not yet implemented).
> **Baseline:** Audited against the `v4.2` NVIDIA L4 production sweep ([`v4/results/v4_emergent_report.md`](../v4/results/v4_emergent_report.md) and [`v4/results/calibration_diagnostics.json`](../v4/results/calibration_diagnostics.json)).

## Objective

Evolve `ai-race-sim` from a strong GPU-accelerated research prototype (`v4.2`) into a **rigorous, decision-grade forecasting and scenario-analysis workbench**. Rather than adding raw complexity for its own sake, every `v5` workstream targets a concrete methodological, statistical, or structural limitation exposed by auditing `v4.2`.

---

## Diagnostic Baseline: What `v4.2` Revealed

### Strengths to Preserve
- **Stock-flow physical & financial consistency:** Explicit 16-quarter power/DC FIFO queues, 20-quarter allied vs. China fab pipelines, GPU vintage depreciation, training-vs-inference compute cannibalization, and circular-financing balance sheets.
- **20,000-node heterogeneous micro-economy:** 3-round DebtRank neocloud/lender contagion cascade, multi-sector enterprise adoption, and 15,000-cohort labor distribution.
- **Structural emergent discoveries:**
  - *Sobol horizon-flip:* Near-term (3-year) AI revenue variance is dominated by `enterprise_overhead_mult` ($S_T = 0.722$), while 10-year variance flips to `algo_efficiency_rate` ($S_T = 0.432$) and `paradigm_ceiling` ($S_T = 0.429$).
  - *Export-control decay curve:* US–China frontier lead decays from `+0.65` (3yr) → `+0.40` (5yr) → `+0.07` (10yr) as `china_indigenization_rate` rises to $S_T = 0.893$ of 10-year gap variance.
  - *RSI alignment phase transition:* 10-year AL5 RSI breakout (`13.32%`) couples nonlinearly with alignment erosion and an `8.97%` Au & Beck catastrophic alignment/bio tail.
- **Honest Bayesian identifiability diagnostics:** Tempered SMC (`8,192` particles) explicitly exposes which parameters the 2022–2026 historical record can vs. cannot identify.

### Concrete `v4.2` Limitations to Fix in `v5`
1. **Partial historical calibration (`6/10` PPC targets in 90% CI) & weak parameter identifiability:**
   - Q4 2026 AI cloud/API revenue is materially under-predicted (median `\$138.8B`, 90% CI `[\$73.2B, \$203.3B]` vs. empirical `\$245.0B`, $z = +2.70$).
   - Q4 2026 labor displacement is under-predicted (`1.5%`, 90% CI `[0.6%, 2.4%]` vs. empirical `3.5%`, $z = +3.82$).
   - Q4 2026 open-weight lag is over-predicted (`0.494`, 90% CI `[0.424, 0.568]` vs. empirical `0.400`, $z = -2.13$), and Q4 2024 capex overshoots (`\$425.5B` vs. `\$360.0B`, $z = -2.34$).
   - **8 of 12 structural parameters** (`rlvr_to_rd_generalization`, `credit_crunch_sensitivity`, `china_indigenization_rate`, `taiwan_base_hazard`, `espionage_leak_rate`, `cyber_offense_asymmetry`, `safety_defense_scaling`, `paradigm_ceiling`, `price_erosion_elasticity`) barely shift from their priors because Stage 1 only fits sparse Q8/Q16 scalar snapshots.
2. **Low cluster separation on a continuous manifold:**
   - Silhouette scores at `K = 7` are `0.135` (3yr), `0.124` (5yr), and `0.112` (10yr). Forced k-means partitions a mostly continuous bulk manifold rather than separating true discrete attractors (e.g., Taiwan rupture, AL5 RSI breakout, credit cascade) from continuous variation.
3. **Under-dispersed state variables & `RSI` vs. `Broad AGI` definition mismatch:**
   - At 3 years, cluster-mean `Energized GW` spans only `200.1–203.3 GW` and `K-Gini` spans `0.194–0.198`, indicating missing regime-level physical and distributional variance.
   - At 10 years, `RSI = 13.32%` while `Broad AGI = 0.04%` — an awkward threshold gap caused by decoupled milestone criteria rather than an interpretable capability-to-deployment mechanism.
4. **Single prior set, no blind out-of-sample test, fixed MCTS forks, and exogenous macro:**
   - Only one default prior specification is evaluated (no cross-worldview invariance report).
   - Calibration is purely in-sample (no blind 2022–2024 → 2025–2026 temporal holdout).
   - Year-1 MCTS forks perturb fixed opening moves without re-solving rival equilibrium responses (`do()`-calculus), and interest rates / sovereign yields lack an endogenous monetary-fiscal feedback loop.

---

## Prioritized `v5` Workstreams

### Priority 1 — Calibration Integrity & Epistemic Transparency

#### 1. Time-Series Bayesian Calibration & Blind Out-of-Sample Backtest
- **Fix structural scaling biases in `sfc_physics.py`:**
  - Re-calibrate enterprise AI revenue monetization / token-volume scaling so simulated Q4 2026 revenue captures the empirical `\$245B` run-rate without inflating capex-to-revenue ratios artificially.
  - Re-calibrate task-exposure and junior-cohort displacement elasticity so Q4 2026 labor displacement aligns with the `3.5%` empirical anchor.
  - Refine open-weight distillation/diffusion lag dynamics and 2024 capex ramp-in so in-sample 2022–2026 PPC clears **`9/10`–`10/10`** targets within the 90% posterior predictive interval.
- **Upgrade Stage 1 likelihood from Q8/Q16 scalars to quarterly time series (Q1 2023 → Q4 2026):**
  - Fit full 16-quarter trajectories for Big-5 hyperscaler capex, inference token price deflation (`\$/M` tokens), METR/SWE-bench autonomous task-horizon doubling, energized datacenter GW, HBM utilization/tightness, and US–China open-weight frontier lag.
  - Matching *slopes, inflection points, and curvatures* sharply improves posterior shrinkage on `algo_efficiency_rate`, `enterprise_overhead_mult`, `grid_fab_lead_friction`, `price_erosion_elasticity`, and `china_indigenization_rate`.
- **Implement a strict blind temporal backtest (`--backtest` mode):**
  - Run Tempered SMC **strictly on Q4 2022 → Q4 2024 data** (blind to 2025–2026), roll forward 8 quarters, and score out-of-sample predictions against 2025–2026 actuals (capex surge to `\$800B`, HBM shortage, open-weight compression, and Q4 2026 revenue/GW) via CRPS, log-score, and 90% cone coverage.

#### 2. Worldview Prior Presets & External Empirical Anchors
- **Anchor weakly identified future parameters to explicit external evidence:**
  - Document every prior source in `config.py` (e.g., prediction-market / geopolitical base rates for `taiwan_base_hazard`; Epoch AI compute/data-wall & scaling-law literature for `paradigm_ceiling` and `rlvr_to_rd_generalization`; historical semiconductor catch-up curves for `china_indigenization_rate`).
- **Add 4 runnable worldview prior presets (`--worldview <preset>`):**
  1. `scaling_maximalist` — higher `paradigm_ceiling`, stronger `rlvr_to_rd_generalization`, faster algorithmic compounding.
  2. `normal_tech_skeptic` — tighter `paradigm_ceiling`, higher `enterprise_overhead_mult`, slower autonomous R&D transfer.
  3. `fast_takeoff` — high `rlvr_to_rd_generalization`, low `safety_defense_scaling`, compressed hardware-to-software takeoff lag.
  4. `geopolitical_decoupling` — elevated `taiwan_base_hazard`, faster `china_indigenization_rate`, higher `espionage_leak_rate` and export-control friction.
- **Worldview-Invariance Matrix:**
  - Automatically run all presets + default empirical posterior and publish a summary table separating **worldview-invariant findings** (conclusions that hold across all 5 priors) from **prior-sensitive divergences**.

---

### Priority 2 — Regime Discovery & State-Space Realism

#### 3. RAND-Style Scenario Discovery (`HDBSCAN` / `GMM` + `PRIM` / `CART`)
- **Replace forced `K = 7` k-means with structure-aware regime detection:**
  - Use **HDBSCAN** (density-based clustering with explicit noise/continuum handling) and/or **BIC-selected Gaussian Mixture Models (GMM)** over the 24-D standardized macro+micro feature space.
  - Explicitly distinguish **discrete multimodal attractors** (e.g., Taiwan silicon rupture, systemic DebtRank credit freeze, AL5 RSI breakout) from the **continuous baseline manifold** instead of slicing a unimodal cloud into arbitrary Voronoi cells.
- **Add PRIM (Patient Rule Induction Method) & CART rule induction:**
  - For each target regime of interest (Capex Bust, Taiwan Stagflation, AL5 RSI Breakout, High-ROI Supercycle, Normal-Tech Plateau), automatically extract interpretable parameter/state threshold boxes with **coverage**, **density**, and **lift**, e.g.:
    > *"When `enterprise_overhead_mult > 2.65` AND `paradigm_ceiling < 4.2`, the Architectural Scaling Plateau regime occurs with `74%` density (`61%` coverage)."*

#### 4. State-Variable Dispersion & `RSI` vs. `Broad AGI` Alignment
- **Endogenous energy & grid regime branching (`Energized GW`):**
  - Replace near-deterministic power queue throughput with stochastic/policy-driven energy regimes:
    - *Unlock branch:* Federal permitting reform + behind-the-meter natural gas turbines + accelerated SMR/nuclear uprates.
    - *Bottleneck branch:* High-voltage transformer shortages, regional interconnect queues, and local datacenter power moratoria.
  - Target realistic multi-branch 3-year and 5-year dispersion across `Energized GW` instead of the `v4.2` 3-year `200–203 GW` compression.
- **Mechanistic `RSI` → `Broad AGI` linkage:**
  - Define `Broad AGI` explicitly as an interpretable capability + deployment milestone: autonomous cross-domain task horizon surpassing human-expert threshold across code/R&D, scientific reasoning, and real-world/embodied orchestration, damped by organizational/regulatory verification lag.
  - Eliminates the unexplained `v4.2` cliff (`13.32%` RSI vs. `0.04%` Broad AGI at 10yr) so the gap reflects transparent, inspectable deployment and embodiment bottlenecks.
- **Distributional feedback into `K-Gini`:**
  - Couple market structure (closed-weight oligopoly rents vs. open-weight commoditization vs. capex bust) directly to capital/labor income shares, senior-vs-junior wage dispersion, and sovereign/fiscal redistribution transfers so `K-Gini` exhibits meaningful divergence across economic regimes.

---

### Priority 3 — Causal Policy Evaluation, Macro Coupling & Public Accountability

#### 5. Equilibrium Counterfactual Policy Testing (`do()`-Calculus) & Endogenous Macro Block
- **Equilibrium `do()`-intervention API (`counterfactuals.py`):**
  - Replace static Year-1 MCTS move perturbations with structured policy interventions:
    - `do(strict_export_controls)`
    - `do(allied_fab_subsidy)`
    - `do(compute_licensing_cap)`
    - `do(mandatory_safety_eval_gate)`
  - For each intervention, **fine-tune / re-solve rival MARL best-response policies** (preventing Lucas-critique bias where rivals fail to adapt to a policy change) and report equilibrium **Average Treatment Effects (ATE)** with 90% confidence intervals across the calibrated posterior ensemble.
- **Lightweight endogenous macro block (`sfc_physics.py`):**
  - Add a compact Taylor-rule policy rate reacting to AI-driven disinflationary productivity booms vs. energy/Taiwan supply-shock stagflation, coupled with sovereign debt-service / term-premium feedback on hyperscaler WACC and neocloud credit spreads.

#### 6. Falsifiable Prediction Ledger & Interactive Prior Explorer
- **Versioned 12- and 24-month observable prediction ledger (`v5/results/prediction_ledger.json` + `.md`):**
  - Auto-export falsifiable, date-stamped quarterly forecast distributions (P10 / P50 / P90 + probability thresholds) for real-world observables: Big-5 AI capex, AI cloud/API revenue, energized datacenter GW, open-weight frontier lag, HBM utilization, and white-collar entry-level displacement.
  - Include a scoring script (`scripts/score_ledger.py`) computing **Brier scores** and **CRPS** as real-world 2027–2028 quarters arrive.
- **Interactive Prior & Policy Explorer:**
  - Ship a lightweight static HTML/JS dashboard (or zero-setup notebook) consuming exported `v5` JSON artifacts so researchers can adjust 4–5 key priors (e.g., `paradigm_ceiling`, `taiwan_base_hazard`, `enterprise_overhead_mult`, `china_indigenization_rate`) via importance-reweighting over the saved 65k rollout ensemble — instantly visualizing shifts in regime probabilities, Sobol drivers, PRIM failure boxes, and `do()` policy leverage without re-running the GPU sweep.

---

## Verification Gates & Target Acceptance Criteria

| Workstream | Concrete Acceptance Gate |
|---|---|
| **1. Time-Series Calibration & Backtest** | In-sample 2022–2026 PPC ≥ `9/10` within 90% CI; blind 2022–2024 → 2025–2026 backtest achieves ≥ `75%` empirical coverage and beats naive drift baseline on CRPS; ≥ `6/12` parameters show measurable posterior variance reduction (`post_std / prior_std < 0.85`). |
| **2. Worldview Presets** | All 4 presets + empirical baseline run reproducibly from CLI; automated Worldview-Invariance Matrix generated in final report. |
| **3. Scenario Discovery** | Discrete attractors vs. continuous bulk cleanly separated (GMM BIC / HDBSCAN diagnostics reported); PRIM/CART exports ≥ 1 high-lift rule box per major tail regime (`lift ≥ 2.0`). |
| **4. Dispersion & AGI Alignment** | 3-year `Energized GW` P10–P90 spread ≥ `30 GW`; `K-Gini` differs meaningfully across oligopoly vs. open-weight vs. bust clusters; `RSI` → `Broad AGI` gap decomposed explicitly by capability vs. embodiment/adoption lag. |
| **5. `do()`-Calculus & Macro Block** | At least 4 policy interventions evaluated with adapted MARL responses and paired-seed ATE 90% CIs; macro policy rate and term spreads respond endogenously to Taiwan stagflation vs. AI productivity disinflation. |
| **6. Ledger & Explorer** | Machine-readable 12/24-month prediction ledger + `score_ledger.py` shipped; importance-reweighted interactive explorer loads exported JSON cleanly in-browser with zero backend dependencies. |

---

## Suggested Implementation Sequence & Compute Budget

1. **Phase A (Physics & Calibration — Workstreams 1 & 4):** Update `sfc_physics.py` and `calibration.py` with quarterly time-series likelihoods, blind 2022–2024 backtest, grid/energy regime branching, `K-Gini` market-structure feedback, and mechanistic `Broad AGI` linkage. *(Target L4 runtime: ~2 min calibration + backtest.)*
2. **Phase B (Scenario Discovery & Worldviews — Workstreams 2 & 3):** Add worldview presets, HDBSCAN/GMM regime detection, and PRIM/CART rule induction into `clustering_and_sobol.py` and `config.py`. *(Target L4 runtime: ~15–20 min across all 5 worldviews.)*
3. **Phase C (Equilibrium Counterfactuals & Tooling — Workstreams 5 & 6):** Add endogenous macro block, `do()`-calculus MARL fine-tuning + ATE evaluator, prediction ledger exporter/scorer, and static importance-reweighting Prior Explorer. *(Target L4 runtime: ~10–15 min for 4 adapted counterfactuals.)*
