# Scientific Rigor, Validation & Peer-Review Protocol (`RESEARCH_PLAN.md`)

> **Status:** Proposed Research & Validation Protocol (not yet executed).
> **Companion Document:** [`docs/V5_PLAN.md`](V5_PLAN.md) (Engine & Physics Roadmap).

## Objective

Define the experimental design, ablation suite, equilibrium diagnostics, structural-form robustness checks, parameter provenance auditing, and reproducibility standards required to turn `ai-race-sim` (`v5`) into a **rigorous, publishable research artifact** (ML/complex-systems workshop paper, arXiv preprint, or policy think-tank whitepaper) capable of withstanding adversarial peer review.

---

## 1. Focused Research Thesis & Literature Positioning

### Central Falsifiable Thesis
Rather than framing the paper as an open-ended attempt to "predict everything about AI," anchor the manuscript on a sharp, testable structural claim:

> **"Coupled Physical-Financial-Strategic Modeling of the AI Race: How Credit Contagion, Compute Supply Chains, and Horizon Flips Reshape AI Racing Equilibria."**

Specifically, demonstrate empirically and via ablations that **cross-domain feedback loops**—between power/fab physical queues, circular neocloud/hyperscaler balance-sheet contagion, dual-channel Taiwan silicon shocks, and bounded-rationality multi-agent strategy—produce qualitatively different regime probabilities, tail risks, and policy Average Treatment Effects (ATEs) than any single-silo model predicts in isolation.

### Explicit Positioning Against the 4 Existing Single-Silo Literatures

| Existing Literature Silo | Representative Work | What It Models Well | What Cross-Domain Coupling in `v5` Adds |
|---|---|---|---|
| **1. Compute & Macro Takeoff Models** | Epoch GATE, Davidson Full Takeoff Model (FTM), AI Futures Model | Compute scaling laws, algorithmic progress, macro TFP/GDP takeoff dynamics | Couples scaling trajectories to finite power/fab FIFO bottlenecks, circular-financing balance sheets, and endogenous multi-agent racing/governance |
| **2. AI Financial & Infrastructure Contagion** | Van Nieuwerburgh & Su (NBER 2026), Khalil (2026), Yang & Lin (2026) | Hyperscaler/neocloud capex financing, real-estate/datacenter credit risk, balance-sheet fragility | Connects credit-rollover cliffs endogenously to capability plateaus, open-weight price erosion, Taylor-rule rates, and strategic capex/credit-freeze moves |
| **3. Abstract AI-Race Game Theory** | RAND (2025), `apart_system_dynamics`, `nested-races` | Strategic racing incentives, safety-vs-speed dilemmas, regulatory/treaty dynamics | Replaces stylized payoff matrices with calibrated 55-state physical/financial physics and 7-agent partial-observability MARL policies verified by NashConv |
| **4. Semiconductor & Geopolitical Trade Shocks** | Epoch AI (Oct 2026) semiconductor trade-shock analyses | Quantitative GNE/trade impacts of Taiwan contingencies and export controls | Separates frontier training-compute disruption from mature-silicon trade contraction and traces dynamic 3/5/10-year spillover into neocloud DebtRank defaults, capex drawdowns, and strategic racing |

---

## 2. Coupled vs. Uncoupled Ablation Suite

To prove which emergent findings are genuine consequences of cross-domain coupling (rather than single-module assumptions), run a controlled **paired-seed ablation matrix** comparing Full Coupled `v5` against four disabled-coupling baselines using identical calibrated posterior draws:

| Ablation Variant | Disabled Mechanism | Core Hypothesis Tested |
|---|---|---|
| **`Full-v5` (Baseline)** | None (all couplings active) | Reference coupled physical-financial-strategic equilibrium |
| **`No-MARL`** | Replace converged 7-agent MARL policies with fixed heuristic rules | Quantifies how strategic adaptation alters capex booms/busts, safety erosion, export-control leakage, and `do()` policy ATEs (Lucas-critique magnitude) |
| **`No-DebtRank`** | Macro-only credit balance sheet; disable 20k-node neocloud/lender contagion & refinancing cliff | Quantifies how micro-level circular-financing cascades amplify capex drawdowns, tail defaults, and post-shock recovery lag |
| **`No-Physical-Bottlenecks`** | Unconstrained power/grid, HBM, and fab FIFO lead times | Quantifies how physical buildout lags suppress near-term takeoff, shift the 3yr→10yr Sobol horizon flip, and moderate early capex saturation |
| **`No-Taiwan-Shock`** | Decouple geopolitics from TSMC frontier compute & mature-silicon trade | Quantifies the exact contribution of silicon-supply geopolitics to US–China parity timing, stagflationary rate spikes, and credit contagion tails |

**Required Ablation Metrics Table (3-, 5-, and 10-Year Horizons):**
- Exact $\Delta$ (with 90% paired bootstrap CIs) on: `RSI%`, `Broad AGI%`, `Capex Bust%`, `Max Capex Drawdown`, `Mean/P95 Micro Credit Default%`, `US–China Frontier Gap`, `Alignment Assurance`, `Au & Beck Catastrophic Tail%`, and `do()` Policy ATEs.

---

## 3. MARL Equilibrium & Incentive Robustness

Peer reviewers routinely scrutinize MARL-based world models for unconverged policies, seed luck, or cherry-picked utility weights. Address all three systematically:

1. **Full 7-Agent NashConv / Exploitability Table:**
   - For each trained population checkpoint, freeze 6 agents and train an unrestricted RL best-responder for agent $i \in \{1, \dots, 7\}$.
   - Report per-agent exploitability $\epsilon_i = J_i(\pi_i^{\text{BR}}, \pi_{-i}) - J_i(\pi_i, \pi_{-i})$ and total $\text{NashConv} = \sum_{i=1}^{7} \epsilon_i$ (normalized by reward scale), demonstrating approximate equilibrium convergence prior to any forecasting claim.
2. **Multi-Seed-Per-Archetype Variance Decomposition:**
   - Train **$\ge 3$ independent random seeds per institutional archetype** (e.g., 5 archetypes $\times$ 3 seeds = 15 MARL runs) instead of 1 seed per archetype.
   - Run an ANOVA / variance decomposition separating **between-archetype strategic variance** from **within-archetype neural-network training variance**.
3. **Reward-Weight Perturbation Sensitivity:**
   - Perturb each agent's utility weights by $\pm 20\%$ (e.g., safety penalty vs. market-share weight for US labs; geopolitical parity vs. fiscal stability for Beijing/US Gov; ROI vs. FOMO weight for capital markets).
   - Report rank-order stability (Spearman $\rho$) of top emergent regimes, Sobol drivers, and `do()` policy ATE signs to verify qualitative conclusions are not brittle artifacts of hand-tuned payoffs.

---

## 4. Structural-Form Robustness Tests (Model Misspecification Checks)

Even well-calibrated parameters can mislead if a high-leverage functional form is misspecified. Run side-by-side structural-form comparisons on the **4 highest-leverage equations**, holding calibrated priors and random seeds constant:

| Equation / Mechanism | Functional Form A (Baseline `v5`) | Functional Form B (Alternative) | Target Sensitivity Metric |
|---|---|---|---|
| **1. Taiwan Silicon Shock** | Dual-channel (frontier compute hit to US/allies + mature-silicon GNE hit to China) | Single-channel uniform symmetric shock (`v4.2` form) | US–China gap trajectory, China/US GDP delta, DebtRank default asymmetry |
| **2. Credit-Rollover Cliff** | Steep smooth logistic sigmoid (`~2–3%` transition band) tied to policy rate | Smooth linear credit-equity drain (`v4.2` form) | Capex bust depth, P95 neocloud defaults, systemic credit collapse tail |
| **3. Capability Scaling** | Smooth saturation (`paradigm_ceiling`) + discrete paradigm-jump hazard | Pure smooth saturation (no jumps) vs. unbounded power-law scaling | 5yr/10yr `RSI%`, `Broad AGI%`, Sobol dominance of `paradigm_ceiling` |
| **4. RSI Alignment Erosion** | Superlinear safety-margin erosion once `AI R&D` crosses RSI threshold | Linear / proportional alignment drift | Au & Beck `catastrophic_alignment_or_bio` tail probability & `do(safety_eval_gate)` ATE |

Publish a **Robustness Summary Matrix** showing which headline paper claims remain invariant across both functional forms and which explicitly depend on structural assumptions.

---

## 5. Complete Constant & Prior Provenance Table

Before submission, audit **every** fixed constant, initial condition (Q4 2022 & Q4 2026), transition elasticity, and prior distribution in `config.py`, `sfc_physics.py`, and `contagion_network.py` into an exhaustive appendix table (`docs/PROVENANCE_TABLE.md` or paper Appendix A).

Every entry must include:
- **Symbol / Parameter Name & File Location**
- **Value or Prior Distribution**
- **Provenance Tag** (strictly one of three categories):
  1. `[Empirical Data + Source Citation]` — directly measured from public financial filings, grid/fab capacity trackers, benchmarks, or published studies (with exact citation & date).
  2. `[SMC Calibrated]` — inferred from the 2022–2026 quarterly time-series posterior (linked to KL divergence & posterior CI).
  3. `[Stylized Assumption]` — structural modeling choice without direct empirical measurement (explicitly flagged and cross-referenced to Workstream 3 Worldview Presets or Section 4 Structural-Form Tests).

---

## 6. Statistical Convergence & Reproducibility Diagnostics

### Quantitative Convergence & Uncertainty Reporting
- **Sobol Global Sensitivity ($S_1$, $S_T$):** Compute **1,000-resample bootstrap 95% confidence intervals** on every reported $S_1$ and $S_T$ index (verifying rank stability of top drivers across horizons).
- **Au & Beck Multilevel Subset Simulation:** Report **level-by-level conditional probabilities, effective sample sizes, and bootstrap 95% CIs** (plus empirical coefficient of variation) for every rare tail event.
- **Multi-Chain Tempered SMC Diagnostics:** Run $\ge 4$ independent SMC chains and report:
  - Split-$\hat{R}$ convergence statistics across all calibrated parameters (target $\hat{R} < 1.02$).
  - Full ESS and Metropolis-Hastings acceptance traces across tempering stages $\beta_0 \to \beta_T = 1$.
  - **Prior → Posterior KL Divergence $D_{\text{KL}}(p(\theta \mid y) \,\|\, p(\theta))$** and posterior-to-prior standard deviation ratio ($\sigma_{\text{post}} / \sigma_{\text{prior}}$) per parameter so readers can inspect quantitative identifiability at a glance.

### Open-Source Reproducibility Package
- **Deterministic Seed Manifest (`v5/results/repro_manifest.json`):** Record exact JAX/CUDA/cuDNN/XLA versions, GPU SKU, wall-clock timings per stage, PRNG keys for every stage/chain/ablation, and git commit SHA.
- **One-Command Paper Reproduction (`scripts/reproduce_paper_artifacts.py`):** Deterministic pipeline regenerating every table, figure, ablation delta, PRIM rule box, and provenance summary directly from committed/re-run JSON artifacts without manual post-editing.
- **Pre-Registered Prediction Ledger Snapshot:** Archive the timestamped `v5` 12- and 24-month prediction ledger alongside the paper release (e.g., via Zenodo DOI or immutable git tag) so future out-of-sample Brier/CRPS scoring is genuinely pre-registered and auditable.
