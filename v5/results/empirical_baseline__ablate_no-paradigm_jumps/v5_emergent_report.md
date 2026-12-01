# AI Race `v5.6` GPU Sweep — Prior-Conditioned Scenario & Policy Report
**Preset:** `full` | **Worldview:** `empirical_baseline` | **Backend:** `gpu` | **Wall Time:** `408.74s`

> **Epistemic Scope Disclosure:** Six historical parameters are fitted via quarterly SMC against `v5/data/historical_2022_2026.csv`; the remaining eight long-horizon parameters (`paradigm_ceiling`, `rlvr_to_rd_generalization`, `taiwan_base_hazard`, etc.) are **unfitted external priors**. Accordingly, 10-year RSI, Broad AGI, and Catastrophe rates are **prior-conditioned scenario projections** (with `+/-15%` cutoff sensitivity bands reported below), Stage 1B is an **in-model parameter sensitivity check** (not untouched out-of-sample), Stage 2 checks **approximate IPPO best-response stability** (not guaranteed Nash equilibrium), and Stage 3B is a **2-Stage Paired-CRN Strategic Fork Tree** (not Monte Carlo Tree Search).

> **Ablation run:** disabled switches = `['paradigm_jumps']`, heuristic agents = `False`, policies = `full-model policies (fixed-policy ablation)`. Compare against the full-model run with `scripts/compare_ablations.py`.

---

## Stage 1A: Quarterly Time-Series Bayesian Calibration (Multi-Chain SMC)
- **Particles:** 4096 (4 chains) | **Max Split-R_hat:** `1.005` | **PPC 90% CI:** `9/10` | **Shrunk Historical Params (<0.85):** `3/7`
| Parameter | Group | Prior Mean | Post Mean | Eff WV Mean | Std Shrink | KL (nats) | Split-Rhat | 90% CI |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `algo_efficiency_rate` | smc_calibrated | 2.15 | **2.1803** | 2.1803 | 0.684 | 0.1163 | 1.0004 | [1.7474, 2.6466] |
| `enterprise_overhead_mult` | smc_calibrated | 2.75 | **2.5108** | 2.5108 | 0.865 | 0.1138 | 1.005 | [1.7763, 3.3381] |
| `grid_fab_lead_friction` | smc_calibrated | 1.05 | **1.0672** | 1.0672 | 0.448 | 0.4066 | 1.0019 | [0.9108, 1.2303] |
| `price_erosion_elasticity` | smc_calibrated | 0.38 | **0.3934** | 0.3934 | 0.868 | 0.0222 | 1.0018 | [0.1778, 0.614] |
| `china_indigenization_rate` | smc_calibrated | 1.02 | **1.0215** | 1.0215 | 0.939 | 0.0038 | 1.0 | [0.6375, 1.4206] |
| `labor_displacement_elasticity` | smc_calibrated | 1.05 | **1.0382** | 1.0382 | 0.762 | 0.0626 | 1.0032 | [0.6557, 1.4591] |
| `capex_saturation_level` | smc_calibrated | 1400.0 | **1364.4437** | 1364.4437 | 0.855 | 0.0254 | 1.0038 | [805.7354, 2047.2169] |
| `rlvr_to_rd_generalization` | external_worldview:empirical_baseline | 0.48 | **0.4935** | 0.4935 | 1.0 | 0.0 | — | [0.2165, 0.7872] |
| `paradigm_ceiling` | external_worldview:empirical_baseline | 5.4 | **5.6622** | 5.6622 | 1.0 | 0.0 | — | [3.3301, 8.3259] |
| `paradigm_jump_hazard` | external_worldview:empirical_baseline | 0.045 | **0.0536** | 0.0536 | 1.0 | 0.0 | — | [0.0116, 0.1062] |
| `credit_crunch_sensitivity` | external_worldview:empirical_baseline | 1.05 | **1.0655** | 1.0655 | 1.0 | 0.0 | — | [0.6765, 1.481] |
| `taiwan_base_hazard` | external_worldview:empirical_baseline | 0.02 | **0.021** | 0.021 | 1.0 | 0.0 | — | [0.0081, 0.035] |
| `espionage_leak_rate` | external_worldview:empirical_baseline | 0.085 | **0.0896** | 0.0896 | 1.0 | 0.0 | — | [0.0371, 0.149] |
| `cyber_offense_asymmetry` | external_worldview:empirical_baseline | 1.1 | **1.11** | 1.11 | 1.0 | 0.0 | — | [0.8369, 1.412] |
| `safety_defense_scaling` | external_worldview:empirical_baseline | 0.96 | **0.9695** | 0.9695 | 1.0 | 0.0 | — | [0.5985, 1.349] |

## Stage 1B: In-Model Parameter Sensitivity Check (Train 2022–2024 → Score 2025–2026)
- **90% Coverage:** `82.8%` | **Mean CRPS Skill vs OLS Drift:** `-0.068` | **Series Beating OLS:** `5/8`
| Series | Q4 2026 Actual | Holdout Median | Holdout 90% CI | Cov | CRPS Skill |
|---|---:|---:|---:|---:|---:|
| `capex_annual` | 948.9 | 932.709 | [781.473, 1093.459] | 38% | +0.522 |
| `gw_energized` | 105.0 | 106.59 | [90.615, 130.415] | 100% | -0.898 |
| `ai_revenue_annual` | 245.0 | 215.358 | [157.981, 285.897] | 50% | +0.222 |
| `log_token_price` | 0.0 | 0.008 | [-0.199, 0.221] | 100% | +0.066 |
| `us_code_math` | 2.35 | 2.483 | [1.954, 3.039] | 100% | -1.095 |
| `hbm_adequacy` | 0.76 | 0.745 | [0.699, 0.793] | 100% | -0.660 |
| `us_open_gap` | 0.4 | 0.349 | [0.239, 0.491] | 75% | +0.790 |
| `displacement_rate` | 0.035 | 0.037 | [0.02, 0.062] | 100% | +0.510 |

---

## Stage 2: 7-Agent IPPO Self-Play & Approximate Best-Response Stability Check
- Seed `203611` (`empirical_balanced`): entropy=`1.0441`, KL=`0.00077`, BR-Gain=`5.0702` (`1.004σ` shift-invariant / `30.27%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `203712` (`hubristic_fomo_race`): entropy=`1.0402`, KL=`0.0009`, BR-Gain=`4.115` (`0.868σ` shift-invariant / `21.44%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `203813` (`precautionary_safety`): entropy=`1.0494`, KL=`0.00053`, BR-Gain=`5.4332` (`1.004σ` shift-invariant / `27.89%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `203914` (`geopolitical_hardline`): entropy=`1.0418`, KL=`0.00051`, BR-Gain=`4.9759` (`0.984σ` shift-invariant / `27.25%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `204015` (`frugal_roi_disciplined`): entropy=`1.0442`, KL=`0.00076`, BR-Gain=`6.1564` (`1.136σ` shift-invariant / `45.4%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `204116` (`empirical_balanced`): entropy=`1.0464`, KL=`0.00051`, BR-Gain=`4.9702` (`0.992σ` shift-invariant / `29.51%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `204217` (`hubristic_fomo_race`): entropy=`1.0362`, KL=`0.00089`, BR-Gain=`4.1253` (`0.867σ` shift-invariant / `21.45%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `204318` (`precautionary_safety`): entropy=`1.0513`, KL=`0.00068`, BR-Gain=`5.424` (`1.007σ` shift-invariant / `27.8%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `204419` (`geopolitical_hardline`): entropy=`1.0429`, KL=`0.00079`, BR-Gain=`5.0233` (`0.998σ` shift-invariant / `27.38%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `204520` (`frugal_roi_disciplined`): entropy=`1.0432`, KL=`0.00037`, BR-Gain=`6.222` (`1.157σ` shift-invariant / `46.17%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- **Stage 1→2 Policy Continuity Diagnostic (MARL rolled on 2022–2026):** `7/7` Q4 2026 targets inside MARL 90% band (capex P50=`$814.005B`, rev P50=`$215.807B`, GW P50=`104.138`)
- **Continuity gate:** `CONSISTENT` (needs >= 6/7 targets in band and |log(median/target)| <= 0.35 for capex & revenue; observed log-ratios: `{'q16_capex': -0.153, 'q16_rev': -0.127, 'q16_gw': -0.008}`). If INCONSISTENT, forecasts reflect agent behaviour that does not reproduce 2023-2026.

---

## 3-Year Horizon (Q4 2026 → Q4 2029)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 0.02% (±15% cutoff band: `[0.0, 0.05, 1.63]%`) | **Cognitive AGI:** 0.0% | **Broad AGI Deployed:** 0.0% (±15% band: `[0.0, 0.0, 0.0]%`, Lag Gap: 0.0%) | **Taiwan Rupture:** 6.13%
- **Energized GW (P10/P50/P90):** `[167.5, 193.7, 220.2]` (Spread: `52.7 GW`) | **K-Gini (P10/P50/P90):** `[0.167, 0.175, 0.183]` | **Rollover Cliff Ever Active:** `37.31%` | **Catastrophic Direct:** `0.002%`

### BIC-GMM Regime Discovery (K=9, BIC=869110.3 | Discrete Attractors: 6.13% vs Continuous Bulk: 93.87%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **High-ROI Post-Normalization Expansion + Accelerated Frontier Scaling + K-Shaped Labor Polarization** (`G_9`) | **17.30%** | 2.996 | $714.204B | 199.437 | 11.0% | 1.2% | 0.177 | 0.727 |
| 2 | `continuous_bulk` | **Unregulated Racing Regime** (`G_5`) | **15.68%** | 2.721 | $644.66B | 196.62 | 12.6% | 2.1% | 0.176 | 0.646 |
| 3 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Architectural Scaling Plateau (Normal Tech) + Broadly Absorbed Labor Transition** (`G_3`) | **14.52%** | 2.52 | $522.282B | 188.343 | 34.8% | 12.0% | 0.171 | 0.643 |
| 4 | `continuous_bulk` | **US Frontier Lead** (`G_7`) | **14.48%** | 2.872 | $664.968B | 198.062 | 15.5% | 3.3% | 0.176 | 0.77 |
| 5 | `continuous_bulk` | **Multilateral Compute Governance + Populist Backlash & Regulatory Drag** (`G_4`) | **14.02%** | 2.791 | $633.472B | 192.789 | 23.3% | 7.1% | 0.175 | 0.659 |
| 6 | `continuous_bulk` | **Bipolar US–China Parity + Open-Weight Commoditization** (`G_8`) | **13.45%** | 2.547 | $608.33B | 194.187 | 12.2% | 2.2% | 0.175 | 0.59 |
| 7 | `continuous_bulk` | **High-ROI Post-Normalization Expansion + Accelerated Frontier Scaling + US Frontier Lead** (`G_1`) | **4.41%** | 3.311 | $783.747B | 201.876 | 10.7% | 1.0% | 0.179 | 0.854 |
| 8 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Transformer/Interconnect Grid Bottleneck** (`G_2`) | **3.68%** | 2.772 | $536.077B | 179.696 | 39.0% | 31.2% | 0.174 | 0.664 |
| 9 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Transformer/Interconnect Grid Bottleneck** (`G_6`) | **2.45%** | 2.646 | $402.58B | 157.544 | 79.3% | 78.1% | 0.168 | 0.679 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=16.3%): When credit_crunch_sensitivity >= 0.912 -> regime density 18.2% (1.12x lift, 80.0% coverage)
- **`taiwan_silicon_stagflation`** (base=5.93%): When taiwan_base_hazard >= 0.017 -> regime density 6.8% (1.14x lift, 75.5% coverage)
- **`al5_rsi_breakout`** (base=0.01%): When No single narrow parameter box isolates this regime -> regime density 0.0% (1.00x lift, 100.0% coverage)
- **`broad_agi_deployed`** (base=0.0%): Regime too rare or universal for non-trivial PRIM box
- **`normal_tech_plateau`** (base=49.98%): When rlvr_to_rd_generalization <= 0.497 -> regime density 66.0% (1.32x lift, 67.8% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.019 [+0.017, +0.022] | +0.17% | +0.00% | +0.000 (noise) | +0.00% (noise) | $-0.3B |
| **do(Allied Fab & Grid Subsidy)** | +0.007 [+0.005, +0.010] | +0.00% | +0.00% | -0.001 (noise) | +0.00% (noise) | $+6.9B |
| **do(Compute Licensing Cap)** | -0.158 [-0.161, -0.155] | +0.00% | -0.02% | +0.020 | +0.00% (noise) | $-45.6B |
| **do(Mandatory Safety Eval Gate)** | -0.072 [-0.075, -0.069] | +0.02% | +0.00% | +0.163 | +0.00% (noise) | $-7.3B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.18%, `scaling_maximalist`=20.55%, `normal_tech_skeptic`=12.25%, `fast_takeoff`=12.97%, `geopolitical_decoupling`=16.68%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_us_ai_rd`, `mean_us_china_gap`, `mean_gw_energized`, `broad_agi_pct`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `rsi_activated_pct`, `taiwan_ruptured_pct`, `capex_drawdown_35_pct`

### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.000%** | [0.000, 0.000] | 5 |
| `unipolar_asi_escape` | **0.000%** | [0.000, 0.000] | 5 |
| `systemic_credit_collapse` | **7.640%** | [6.950, 8.398] | 2 |
| `taiwan_kinetic_rupture` | **6.375%** | [5.684, 7.150] | 2 |

**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):

| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |
|---|---:|---:|---:|---|
| `catastrophic_alignment_or_bio` | 0.000 | 0.002 [0.000, 0.005] | -1.09 | AGREE |
| `taiwan_kinetic_rupture` | 6.375 | 6.130 [5.946, 6.314] | 0.64 | AGREE |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=2.773, std=0.2519, param_var_share=36.8%): `rlvr_to_rd_generalization` (S_T=0.6785 [0.6072, 0.7604]), `algo_efficiency_rate` (S_T=0.1589 [0.1371, 0.1842]), `paradigm_ceiling` (S_T=0.0907 [0.0701, 0.114])
- **ai_revenue_usd_b** (mean=634.672, std=55.9291, param_var_share=30.9%): `enterprise_overhead_mult` (S_T=0.493 [0.4407, 0.5584]), `algo_efficiency_rate` (S_T=0.3027 [0.2627, 0.3465]), `paradigm_ceiling` (S_T=0.0703 [0.0544, 0.087])
- **us_china_gap** (mean=0.684, std=0.0723, param_var_share=22.5%): `paradigm_ceiling` (S_T=0.4195 [0.3408, 0.5034]), `algo_efficiency_rate` (S_T=0.2407 [0.208, 0.2791]), `enterprise_overhead_mult` (S_T=0.0941 [0.0808, 0.1092])
- **gw_energized** (mean=194.4812, std=9.9624, param_var_share=24.4%): `grid_fab_lead_friction` (S_T=0.719 [0.6383, 0.8078]), `credit_crunch_sensitivity` (S_T=0.0085 [0.0072, 0.0098]), `taiwan_base_hazard` (S_T=0.0032 [0.0023, 0.0042])
- **max_capex_drawdown** (mean=0.1861, std=0.0471, param_var_share=9.5%): `credit_crunch_sensitivity` (S_T=0.2391 [0.2041, 0.275]), `capex_saturation_level` (S_T=0.1222 [0.1034, 0.1441]), `enterprise_overhead_mult` (S_T=0.0734 [0.0611, 0.0877])
- **alignment_assurance** (mean=0.7797, std=0.05, param_var_share=60.2%): `safety_defense_scaling` (S_T=0.9298 [0.8463, 1.0]), `algo_efficiency_rate` (S_T=0.0249 [0.0214, 0.0293]), `paradigm_ceiling` (S_T=0.012 [0.0092, 0.0148])
- **taiwan_rupture_prob** (mean=0.0633, std=0.0626, param_var_share=6.6%): `taiwan_base_hazard` (S_T=0.2047 [0.1602, 0.2549]), `safety_defense_scaling` (S_T=0.0019 [0.0, 0.0051]), `labor_displacement_elasticity` (S_T=0.001 [0.0, 0.0031])
- **broad_agi_prob** (mean=0.0, std=0.0, param_var_share=0.0%): N/A (near-zero variance)

---

## 5-Year Horizon (Q4 2026 → Q4 2031)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 1.22% (±15% cutoff band: `[0.19, 1.63, 13.7]%`) | **Cognitive AGI:** 0.5% | **Broad AGI Deployed:** 0.01% (±15% band: `[0.0, 0.01, 2.2]%`, Lag Gap: 0.49%) | **Taiwan Rupture:** 10.25%
- **Energized GW (P10/P50/P90):** `[214.6, 254.8, 295.6]` (Spread: `81.0 GW`) | **K-Gini (P10/P50/P90):** `[0.185, 0.2, 0.215]` | **Rollover Cliff Ever Active:** `74.86%` | **Catastrophic Direct:** `0.011%`

### BIC-GMM Regime Discovery (K=9, BIC=926711.9 | Discrete Attractors: 15.01% vs Continuous Bulk: 84.99%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_1`) | **20.04%** | 3.116 | $1000.026B | 259.99 | 21.5% | 2.9% | 0.2 | 0.53 |
| 2 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_6`) | **18.88%** | 3.288 | $1057.299B | 261.1 | 20.9% | 3.4% | 0.202 | 0.57 |
| 3 | `continuous_bulk` | **High-ROI Post-Normalization Expansion + Accelerated Frontier Scaling + US Frontier Lead** (`G_5`) | **15.42%** | 3.507 | $1129.611B | 263.292 | 19.9% | 4.2% | 0.205 | 0.618 |
| 4 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Bipolar US–China Parity + Multilateral Compute Governance** (`G_3`) | **13.71%** | 2.882 | $899.128B | 250.663 | 25.8% | 9.1% | 0.198 | 0.426 |
| 5 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Low-Friction Enterprise Diffusion + Broadly Absorbed Labor Transition** (`G_7`) | **12.46%** | 2.852 | $885.363B | 256.296 | 29.2% | 3.4% | 0.194 | 0.495 |
| 6 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Unregulated Racing Regime** (`G_2`) | **5.73%** | 3.229 | $839.145B | 238.314 | 48.4% | 30.1% | 0.198 | 0.552 |
| 7 | `discrete_attractor` | **High-ROI Post-Normalization Expansion + Accelerated Frontier Scaling + US Frontier Lead** (`G_4`) | **4.75%** | 4.024 | $1229.092B | 265.253 | 19.6% | 4.8% | 0.209 | 0.705 |
| 8 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Transformer/Interconnect Grid Bottleneck** (`G_8`) | **4.52%** | 3.039 | $578.834B | 207.606 | 84.8% | 62.0% | 0.182 | 0.525 |
| 9 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Populist Backlash & Regulatory Drag** (`G_9`) | **4.48%** | 3.246 | $996.427B | 246.172 | 39.5% | 21.8% | 0.203 | 0.527 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=44.12%): When No single narrow parameter box isolates this regime -> regime density 44.1% (1.00x lift, 100.0% coverage)
- **`taiwan_silicon_stagflation`** (base=10.3%): When taiwan_base_hazard >= 0.017 -> regime density 12.1% (1.17x lift, 77.4% coverage)
- **`al5_rsi_breakout`** (base=1.18%): When algo_efficiency_rate >= 2.142 AND rlvr_to_rd_generalization >= 0.641 AND paradigm_ceiling >= 4.890 -> regime density 11.1% (9.44x lift, 66.8% coverage)
- **`broad_agi_deployed`** (base=0.01%): When No single narrow parameter box isolates this regime -> regime density 0.0% (1.00x lift, 100.0% coverage)
- **`normal_tech_plateau`** (base=49.84%): When algo_efficiency_rate <= 2.593 AND rlvr_to_rd_generalization <= 0.460 -> regime density 73.4% (1.47x lift, 59.2% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.014 [+0.012, +0.015] | +0.22% | +0.05% | +0.000 (noise) | +0.00% (noise) | $-0.9B |
| **do(Allied Fab & Grid Subsidy)** | +0.005 [+0.003, +0.007] | -0.02% | +0.17% | +0.000 (noise) | +0.00% (noise) | $+11.8B |
| **do(Compute Licensing Cap)** | -0.123 [-0.126, -0.121] | -0.17% | -1.20% | +0.024 | +0.00% (noise) | $-104.9B |
| **do(Mandatory Safety Eval Gate)** | -0.068 [-0.071, -0.066] | -0.20% | -0.73% | +0.085 | +0.00% (noise) | $-18.9B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.72%, `scaling_maximalist`=21.18%, `normal_tech_skeptic`=12.05%, `fast_takeoff`=13.39%, `geopolitical_decoupling`=17.14%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_gw_energized`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_us_ai_rd`, `mean_us_china_gap`, `rsi_activated_pct`, `broad_agi_pct`, `taiwan_ruptured_pct`, `capex_drawdown_35_pct`

### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.058%** | [0.047, 0.073] | 5 |
| `unipolar_asi_escape` | **0.000%** | [0.000, 0.000] | 5 |
| `systemic_credit_collapse` | **11.975%** | [11.088, 12.933] | 2 |
| `taiwan_kinetic_rupture` | **9.970%** | [9.105, 10.918] | 2 |

**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):

| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |
|---|---:|---:|---:|---|
| `catastrophic_alignment_or_bio` | 0.058 | 0.011 [0.003, 0.019] | 6.07 | DISAGREE |
| `taiwan_kinetic_rupture` | 9.970 | 10.250 [10.018, 10.482] | -0.59 | AGREE |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=3.1961, std=0.3765, param_var_share=55.3%): `rlvr_to_rd_generalization` (S_T=0.5931 [0.5259, 0.6704]), `algo_efficiency_rate` (S_T=0.1684 [0.1423, 0.1956]), `paradigm_ceiling` (S_T=0.1283 [0.1027, 0.1598])
- **ai_revenue_usd_b** (mean=995.487, std=107.3164, param_var_share=43.6%): `algo_efficiency_rate` (S_T=0.3026 [0.2613, 0.343]), `enterprise_overhead_mult` (S_T=0.2766 [0.2447, 0.3158]), `paradigm_ceiling` (S_T=0.1605 [0.1302, 0.196])
- **us_china_gap** (mean=0.5441, std=0.0836, param_var_share=34.0%): `paradigm_ceiling` (S_T=0.4258 [0.3533, 0.5052]), `enterprise_overhead_mult` (S_T=0.2105 [0.1792, 0.2458]), `algo_efficiency_rate` (S_T=0.1196 [0.0965, 0.1433])
- **gw_energized** (mean=256.2171, std=16.3858, param_var_share=28.6%): `grid_fab_lead_friction` (S_T=0.7906 [0.7081, 0.8768]), `credit_crunch_sensitivity` (S_T=0.0172 [0.0148, 0.02]), `taiwan_base_hazard` (S_T=0.0039 [0.0031, 0.005])
- **max_capex_drawdown** (mean=0.2602, std=0.0522, param_var_share=9.7%): `capex_saturation_level` (S_T=0.2671 [0.2284, 0.3116]), `credit_crunch_sensitivity` (S_T=0.1837 [0.1548, 0.216]), `taiwan_base_hazard` (S_T=0.0704 [0.0554, 0.087])
- **alignment_assurance** (mean=0.8761, std=0.0617, param_var_share=56.9%): `safety_defense_scaling` (S_T=0.9544 [0.8705, 1.0]), `algo_efficiency_rate` (S_T=0.0352 [0.0286, 0.0427]), `paradigm_ceiling` (S_T=0.0205 [0.016, 0.0257])
- **taiwan_rupture_prob** (mean=0.1067, std=0.0807, param_var_share=6.8%): `taiwan_base_hazard` (S_T=0.2969 [0.2427, 0.3581]), `espionage_leak_rate` (S_T=0.0012 [0.0, 0.0031]), `algo_efficiency_rate` (S_T=0.0006 [0.0, 0.0018])
- **broad_agi_prob** (mean=0.0003, std=0.0044, param_var_share=6.2%): N/A (near-zero variance)

---

## 10-Year Horizon (Q4 2026 → Q4 2036)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 17.49% (±15% cutoff band: `[6.27, 18.51, 49.94]%`) | **Cognitive AGI:** 21.37% | **Broad AGI Deployed:** 16.17% (±15% band: `[2.15, 16.17, 69.3]%`, Lag Gap: 5.2%) | **Taiwan Rupture:** 19.22%
- **Energized GW (P10/P50/P90):** `[320.6, 405.7, 483.0]` (Spread: `162.4 GW`) | **K-Gini (P10/P50/P90):** `[0.218, 0.246, 0.274]` | **Rollover Cliff Ever Active:** `99.95%` | **Catastrophic Direct:** `0.218%`

### BIC-GMM Regime Discovery (K=9, BIC=909213.9 | Discrete Attractors: 36.15% vs Continuous Bulk: 63.85%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Bipolar US–China Parity + Open-Weight Commoditization** (`G_5`) | **18.88%** | 3.463 | $1484.339B | 411.473 | 40.2% | 14.5% | 0.244 | 0.239 |
| 2 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Unregulated Racing Regime** (`G_6`) | **13.89%** | 3.56 | $1279.43B | 346.406 | 69.0% | 17.9% | 0.228 | 0.314 |
| 3 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Architectural Scaling Plateau (Normal Tech) + Open-Weight Commoditization** (`G_4`) | **12.17%** | 3.172 | $1327.576B | 406.608 | 41.8% | 13.7% | 0.237 | 0.202 |
| 4 | `discrete_attractor` | **Debt-Rollover Cliff & Credit Contagion + Broad Deployed AGI Transition + K-Shaped Labor Polarization** (`G_3`) | **11.73%** | 4.441 | $1811.603B | 428.565 | 36.6% | 13.2% | 0.258 | 0.35 |
| 5 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Multilateral Compute Governance + Populist Backlash & Regulatory Drag** (`G_1`) | **11.55%** | 3.927 | $1499.788B | 386.684 | 40.3% | 15.4% | 0.251 | 0.28 |
| 6 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + BTM Gas/SMR Grid Unlock + Low-Friction Enterprise Diffusion** (`G_2`) | **10.76%** | 3.708 | $1629.11B | 427.878 | 38.0% | 18.6% | 0.251 | 0.287 |
| 7 | `continuous_bulk` | **BTM Gas/SMR Grid Unlock + Low-Friction Enterprise Diffusion** (`G_9`) | **10.49%** | 3.74 | $1743.776B | 434.354 | 37.5% | 8.1% | 0.25 | 0.272 |
| 8 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Broad Deployed AGI Transition** (`G_8`) | **5.34%** | 4.764 | $1620.131B | 345.185 | 66.8% | 15.6% | 0.239 | 0.491 |
| 9 | `discrete_attractor` | **Broad Deployed AGI Transition + Eroded Alignment Margin + Closed-Weight Oligopoly Moat** (`G_7`) | **5.19%** | 5.502 | $2092.689B | 432.69 | 34.8% | 11.7% | 0.272 | 0.523 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=63.26%): When capex_saturation_level >= 973.543 -> regime density 67.0% (1.06x lift, 89.6% coverage)
- **`taiwan_silicon_stagflation`** (base=18.57%): When taiwan_base_hazard >= 0.018 -> regime density 22.0% (1.18x lift, 71.8% coverage)
- **`al5_rsi_breakout`** (base=17.54%): When algo_efficiency_rate >= 2.145 AND rlvr_to_rd_generalization >= 0.620 AND paradigm_ceiling >= 4.895 -> regime density 78.0% (4.45x lift, 36.8% coverage)
- **`broad_agi_deployed`** (base=16.39%): When algo_efficiency_rate >= 2.336 AND rlvr_to_rd_generalization >= 0.302 AND paradigm_ceiling >= 5.328 -> regime density 55.5% (3.38x lift, 42.4% coverage)
- **`normal_tech_plateau`** (base=43.52%): When algo_efficiency_rate <= 2.593 AND rlvr_to_rd_generalization <= 0.429 -> regime density 73.4% (1.69x lift, 57.3% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.005 [+0.004, +0.007] | +0.15% | +0.32% | -0.000 (noise) | +0.00% (noise) | $-0.9B |
| **do(Allied Fab & Grid Subsidy)** | +0.008 [+0.005, +0.011] | +0.02% | +0.15% | -0.000 (noise) | +0.02% | $+14.3B |
| **do(Compute Licensing Cap)** | -0.092 [-0.094, -0.088] | -0.05% | -12.04% | +0.019 | -0.20% | $-183.3B |
| **do(Mandatory Safety Eval Gate)** | -0.046 [-0.048, -0.044] | +0.02% | -4.64% | +0.025 | -0.17% | $-36.0B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.36%, `scaling_maximalist`=21.29%, `normal_tech_skeptic`=11.82%, `fast_takeoff`=13.41%, `geopolitical_decoupling`=17.56%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_gw_energized`, `capex_drawdown_35_pct`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_us_ai_rd`, `mean_us_china_gap`, `rsi_activated_pct`, `broad_agi_pct`, `taiwan_ruptured_pct`

### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.174%** | [0.143, 0.213] | 4 |
| `unipolar_asi_escape` | **0.011%** | [0.008, 0.014] | 5 |
| `systemic_credit_collapse` | **36.475%** | [35.013, 37.998] | 1 |
| `taiwan_kinetic_rupture` | **19.500%** | [18.312, 20.765] | 2 |

**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):

| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |
|---|---:|---:|---:|---|
| `catastrophic_alignment_or_bio` | 0.174 | 0.218 [0.182, 0.254] | -1.71 | AGREE |
| `taiwan_kinetic_rupture` | 19.500 | 19.220 [18.918, 19.522] | 0.43 | AGREE |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=3.8427, std=0.6304, param_var_share=73.3%): `rlvr_to_rd_generalization` (S_T=0.5864 [0.5007, 0.6852]), `paradigm_ceiling` (S_T=0.295 [0.2357, 0.3625]), `algo_efficiency_rate` (S_T=0.146 [0.1182, 0.1784])
- **ai_revenue_usd_b** (mean=1575.4998, std=182.2286, param_var_share=49.0%): `paradigm_ceiling` (S_T=0.5374 [0.4461, 0.6414]), `algo_efficiency_rate` (S_T=0.2601 [0.2179, 0.3108]), `price_erosion_elasticity` (S_T=0.1168 [0.1002, 0.1364])
- **us_china_gap** (mean=0.2922, std=0.0824, param_var_share=39.5%): `paradigm_ceiling` (S_T=0.5042 [0.3959, 0.6408]), `enterprise_overhead_mult` (S_T=0.3168 [0.2566, 0.3905]), `rlvr_to_rd_generalization` (S_T=0.2331 [0.1634, 0.3148])
- **gw_energized** (mean=407.0498, std=35.5617, param_var_share=36.0%): `grid_fab_lead_friction` (S_T=0.8169 [0.7415, 0.8941]), `credit_crunch_sensitivity` (S_T=0.0296 [0.0248, 0.0347]), `labor_displacement_elasticity` (S_T=0.0115 [0.0097, 0.0136])
- **max_capex_drawdown** (mean=0.4217, std=0.0525, param_var_share=10.6%): `capex_saturation_level` (S_T=0.4143 [0.358, 0.4763]), `taiwan_base_hazard` (S_T=0.125 [0.0991, 0.1522]), `credit_crunch_sensitivity` (S_T=0.0891 [0.0754, 0.1049])
- **alignment_assurance** (mean=0.9319, std=0.0453, param_var_share=32.4%): `rlvr_to_rd_generalization` (S_T=0.7214 [0.506, 1.0]), `algo_efficiency_rate` (S_T=0.3811 [0.2495, 0.5464]), `safety_defense_scaling` (S_T=0.3029 [0.2066, 0.4313])
- **taiwan_rupture_prob** (mean=0.197, std=0.1124, param_var_share=8.0%): `taiwan_base_hazard` (S_T=0.4178 [0.3515, 0.4972]), `cyber_offense_asymmetry` (S_T=0.0082 [0.0042, 0.0128]), `algo_efficiency_rate` (S_T=0.0054 [0.0026, 0.0092])
- **broad_agi_prob** (mean=0.1671, std=0.2317, param_var_share=38.6%): `paradigm_ceiling` (S_T=0.5196 [0.4249, 0.6245]), `algo_efficiency_rate` (S_T=0.4514 [0.3799, 0.5454]), `rlvr_to_rd_generalization` (S_T=0.2788 [0.2219, 0.3385])
