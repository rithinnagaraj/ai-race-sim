# AI Race `v5.7` GPU Sweep — Prior-Conditioned Scenario & Policy Report
**Preset:** `full` | **Worldview:** `empirical_baseline` | **Backend:** `gpu` | **Wall Time:** `413.24s`

> **Epistemic Scope Disclosure:** Six historical parameters are fitted via quarterly SMC against `v5/data/historical_2022_2026.csv`; the remaining eight long-horizon parameters (`paradigm_ceiling`, `rlvr_to_rd_generalization`, `taiwan_base_hazard`, etc.) are **unfitted external priors**. Accordingly, 10-year RSI, Broad AGI, and Catastrophe rates are **prior-conditioned scenario projections** (with `+/-15%` cutoff sensitivity bands reported below), Stage 1B is an **in-model parameter sensitivity check** (not untouched out-of-sample), Stage 2 checks **approximate IPPO best-response stability** (not guaranteed Nash equilibrium), and Stage 3B is a **2-Stage Paired-CRN Strategic Fork Tree** (not Monte Carlo Tree Search).

> **Ablation run:** disabled switches = `['paradigm_jumps']`, heuristic agents = `False`, policies = `full-model policies (fixed-policy ablation)`. Compare against the full-model run with `scripts/compare_ablations.py`.

---

## Stage 1A: Quarterly Time-Series Bayesian Calibration (Multi-Chain SMC)
- **Particles:** 4096 (4 chains) | **Max Split-R_hat:** `1.013` | **PPC 90% CI:** `9/10` | **Shrunk Historical Params (<0.85):** `5/9`
| Parameter | Group | Prior Mean | Post Mean | Eff WV Mean | Std Shrink | KL (nats) | Split-Rhat | 90% CI |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `algo_efficiency_rate` | smc_calibrated | 2.15 | **2.1962** | 2.1962 | 0.637 | 0.1606 | 1.0034 | [1.8065, 2.6349] |
| `enterprise_overhead_mult` | smc_calibrated | 2.75 | **2.7025** | 2.7025 | 0.926 | 0.0093 | 1.0052 | [1.8693, 3.5544] |
| `grid_fab_lead_friction` | smc_calibrated | 1.05 | **1.0734** | 1.0734 | 0.455 | 0.397 | 1.0043 | [0.916, 1.2455] |
| `price_erosion_elasticity` | smc_calibrated | 0.38 | **0.3925** | 0.3925 | 0.868 | 0.0218 | 1.0031 | [0.1825, 0.6181] |
| `china_indigenization_rate` | smc_calibrated | 1.02 | **1.0341** | 1.0341 | 0.904 | 0.011 | 1.0005 | [0.6578, 1.4222] |
| `labor_displacement_elasticity` | smc_calibrated | 1.05 | **1.0851** | 1.0851 | 0.761 | 0.0689 | 1.0002 | [0.6931, 1.4894] |
| `capex_saturation_level` | smc_calibrated | 1400.0 | **1395.1697** | 1395.1697 | 0.866 | 0.019 | 1.013 | [819.9288, 2110.1475] |
| `ai_rev_level` | smc_calibrated | 180.0 | **207.9652** | 207.9652 | 0.816 | 0.1162 | 1.0028 | [119.0714, 306.9726] |
| `ai_rev_cap_elasticity` | smc_calibrated | 2.4 | **2.4604** | 2.4604 | 0.413 | 0.473 | 1.0026 | [1.9849, 2.9346] |
| `rlvr_to_rd_generalization` | external_worldview:empirical_baseline | 0.48 | **0.4935** | 0.4935 | 1.0 | 0.0 | — | [0.2165, 0.7872] |
| `paradigm_ceiling` | external_worldview:empirical_baseline | 5.4 | **5.6622** | 5.6622 | 1.0 | 0.0 | — | [3.3301, 8.3259] |
| `paradigm_jump_hazard` | external_worldview:empirical_baseline | 0.045 | **0.0536** | 0.0536 | 1.0 | 0.0 | — | [0.0116, 0.1062] |
| `credit_crunch_sensitivity` | external_worldview:empirical_baseline | 1.05 | **1.0655** | 1.0655 | 1.0 | 0.0 | — | [0.6765, 1.481] |
| `taiwan_base_hazard` | external_worldview:empirical_baseline | 0.02 | **0.021** | 0.021 | 1.0 | 0.0 | — | [0.0081, 0.035] |
| `espionage_leak_rate` | external_worldview:empirical_baseline | 0.085 | **0.0896** | 0.0896 | 1.0 | 0.0 | — | [0.0371, 0.149] |
| `cyber_offense_asymmetry` | external_worldview:empirical_baseline | 1.1 | **1.11** | 1.11 | 1.0 | 0.0 | — | [0.8369, 1.412] |
| `safety_defense_scaling` | external_worldview:empirical_baseline | 0.96 | **0.9695** | 0.9695 | 1.0 | 0.0 | — | [0.5985, 1.349] |

## Stage 1B: In-Model Parameter Sensitivity Check (Train 2022–2024 → Score 2025–2026)
- **90% Coverage:** `87.5%` | **Mean CRPS Skill vs OLS Drift:** `-0.106` | **Series Beating OLS:** `4/8`
| Series | Q4 2026 Actual | Holdout Median | Holdout 90% CI | Cov | CRPS Skill |
|---|---:|---:|---:|---:|---:|
| `capex_annual` | 948.9 | 915.849 | [732.754, 1116.356] | 38% | +0.531 |
| `gw_energized` | 105.0 | 106.979 | [90.606, 130.357] | 100% | -0.840 |
| `ai_revenue_annual` | 130.0 | 103.584 | [33.001, 276.054] | 100% | -0.582 |
| `log_token_price` | 0.0 | 0.01 | [-0.199, 0.224] | 100% | +0.045 |
| `us_code_math` | 2.35 | 2.431 | [1.904, 2.989] | 100% | -0.648 |
| `hbm_adequacy` | 0.76 | 0.748 | [0.698, 0.795] | 100% | -0.578 |
| `us_open_gap` | 0.4 | 0.346 | [0.235, 0.491] | 62% | +0.762 |
| `displacement_rate` | 0.035 | 0.035 | [0.019, 0.06] | 100% | +0.467 |

---

## Stage 2: 7-Agent IPPO Self-Play & Approximate Best-Response Stability Check
- Seed `203611` (`empirical_balanced`): entropy=`0.957`, KL=`0.00053`, BR-Gain=`3.9784` (`0.625σ` shift-invariant / `15.39%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `203712` (`hubristic_fomo_race`): entropy=`0.9505`, KL=`0.00034`, BR-Gain=`3.3396` (`0.598σ` shift-invariant / `10.94%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `203813` (`precautionary_safety`): entropy=`0.9587`, KL=`0.00076`, BR-Gain=`4.3238` (`0.663σ` shift-invariant / `15.62%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `203914` (`geopolitical_hardline`): entropy=`0.954`, KL=`0.00047`, BR-Gain=`4.1674` (`0.653σ` shift-invariant / `15.23%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `204015` (`frugal_roi_disciplined`): entropy=`0.9604`, KL=`0.00108`, BR-Gain=`4.9036` (`0.871σ` shift-invariant / `23.59%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `204116` (`empirical_balanced`): entropy=`0.958`, KL=`0.00057`, BR-Gain=`4.0326` (`0.641σ` shift-invariant / `15.54%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `204217` (`hubristic_fomo_race`): entropy=`0.9521`, KL=`0.00083`, BR-Gain=`3.2653` (`0.581σ` shift-invariant / `10.76%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `204318` (`precautionary_safety`): entropy=`0.9642`, KL=`0.00076`, BR-Gain=`4.3483` (`0.67σ` shift-invariant / `15.67%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `204419` (`geopolitical_hardline`): entropy=`0.9557`, KL=`0.00066`, BR-Gain=`3.9402` (`0.633σ` shift-invariant / `14.36%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- Seed `204520` (`frugal_roi_disciplined`): entropy=`0.9594`, KL=`0.00051`, BR-Gain=`4.9726` (`0.871σ` shift-invariant / `23.94%` norm, gate=`WARN_HIGH_EXPLOITABILITY`)
- **Stage 1→2 Policy Continuity Diagnostic (MARL rolled on 2022–2026):** `7/7` Q4 2026 targets inside MARL 90% band (capex P50=`$863.405B`, rev P50=`$138.779B`, GW P50=`103.26`)
- **Continuity gate:** `CONSISTENT` (needs >= 6/7 targets in band and |log(median/target)| <= 0.35 for capex & revenue; observed log-ratios: `{'q16_capex': -0.094, 'q16_rev': 0.065, 'q16_gw': -0.017}`). If INCONSISTENT, forecasts reflect agent behaviour that does not reproduce 2023-2026.

---

## 3-Year Horizon (Q4 2026 → Q4 2029)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 0.02% (±15% cutoff band: `[0.0, 0.04, 1.5]%`) | **Cognitive AGI:** 0.0% | **Broad AGI Deployed:** 0.0% (±15% band: `[0.0, 0.0, 0.0]%`, Lag Gap: 0.0%) | **Taiwan Rupture:** 6.13%
- **Energized GW (P10/P50/P90):** `[166.3, 191.3, 217.6]` (Spread: `51.4 GW`) | **K-Gini (P10/P50/P90):** `[0.169, 0.178, 0.186]` | **Rollover Cliff Ever Active:** `78.7%` | **Catastrophic Direct:** `0.003%`

### BIC-GMM Regime Discovery (K=9, BIC=978448.2 | Discrete Attractors: 6.13% vs Continuous Bulk: 93.87%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **US Frontier Lead** (`G_1`) | **14.98%** | 2.909 | $1021.004B | 194.707 | 16.4% | 4.9% | 0.179 | 0.777 |
| 2 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_4`) | **14.74%** | 2.763 | $988.319B | 193.177 | 11.5% | 0.6% | 0.178 | 0.687 |
| 3 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_2`) | **14.60%** | 2.66 | $954.396B | 190.981 | 18.1% | 5.8% | 0.177 | 0.645 |
| 4 | `continuous_bulk` | **Multilateral Compute Governance + Populist Backlash & Regulatory Drag + Bipolar US–China Parity** (`G_8`) | **14.41%** | 2.808 | $993.591B | 191.151 | 20.0% | 7.8% | 0.178 | 0.625 |
| 5 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Bipolar US–China Parity + Open-Weight Commoditization** (`G_6`) | **10.41%** | 2.55 | $934.211B | 189.562 | 11.1% | 0.6% | 0.177 | 0.597 |
| 6 | `continuous_bulk` | **Accelerated Frontier Scaling + US Frontier Lead + BTM Gas/SMR Grid Unlock** (`G_9`) | **9.57%** | 3.182 | $1084.754B | 200.236 | 17.1% | 5.5% | 0.18 | 0.758 |
| 7 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Bipolar US–China Parity + Broadly Absorbed Labor Transition** (`G_3`) | **8.06%** | 2.421 | $861.082B | 186.41 | 22.4% | 6.7% | 0.174 | 0.562 |
| 8 | `continuous_bulk` | **Accelerated Frontier Scaling + US Frontier Lead + Closed-Weight Oligopoly Moat** (`G_7`) | **7.10%** | 3.034 | $1043.899B | 196.084 | 16.7% | 5.1% | 0.18 | 0.816 |
| 9 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Transformer/Interconnect Grid Bottleneck** (`G_5`) | **6.13%** | 2.742 | $845.064B | 176.282 | 36.9% | 25.2% | 0.175 | 0.678 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=44.94%): When No single narrow parameter box isolates this regime -> regime density 44.9% (1.00x lift, 100.0% coverage)
- **`taiwan_silicon_stagflation`** (base=5.92%): When taiwan_base_hazard >= 0.017 -> regime density 6.8% (1.15x lift, 75.6% coverage)
- **`al5_rsi_breakout`** (base=0.01%): Regime too rare or universal for non-trivial PRIM box
- **`broad_agi_deployed`** (base=0.0%): Regime too rare or universal for non-trivial PRIM box
- **`normal_tech_plateau`** (base=48.83%): When rlvr_to_rd_generalization <= 0.497 -> regime density 65.2% (1.34x lift, 68.7% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.020 [+0.018, +0.023] | +0.20% | +0.00% | +0.001 (noise) | +0.00% (noise) | $-0.2B |
| **do(Allied Fab & Grid Subsidy)** | +0.004 [+0.003, +0.006] | +0.00% | +0.00% | -0.001 (noise) | +0.00% (noise) | $+36.4B |
| **do(Compute Licensing Cap)** | -0.151 [-0.153, -0.149] | +0.00% | +0.00% | +0.019 | +0.00% (noise) | $-23.9B |
| **do(Mandatory Safety Eval Gate)** | -0.070 [-0.072, -0.069] | -0.02% | +0.00% | +0.160 | +0.00% (noise) | $+8.5B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.18%, `scaling_maximalist`=20.55%, `normal_tech_skeptic`=12.25%, `fast_takeoff`=12.97%, `geopolitical_decoupling`=16.68%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_us_ai_rd`, `mean_us_china_gap`, `mean_gw_energized`, `broad_agi_pct`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `rsi_activated_pct`, `taiwan_ruptured_pct`, `capex_drawdown_35_pct`

### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.025%** | [0.020, 0.032] | 5 |
| `unipolar_asi_escape` | **0.000%** | [0.000, 0.000] | 5 |
| `systemic_credit_collapse` | **4.565%** | [4.062, 5.130] | 2 |
| `taiwan_kinetic_rupture` | **6.410%** | [5.718, 7.186] | 2 |

**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):

| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |
|---|---:|---:|---:|---|
| `catastrophic_alignment_or_bio` | 0.025 | 0.003 [0.000, 0.007] | 5.92 | DISAGREE |
| `taiwan_kinetic_rupture` | 6.410 | 6.130 [5.946, 6.314] | 0.73 | AGREE |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=2.7812, std=0.2476, param_var_share=37.4%): `rlvr_to_rd_generalization` (S_T=0.6815 [0.6127, 0.76]), `algo_efficiency_rate` (S_T=0.1187 [0.1026, 0.1385]), `paradigm_ceiling` (S_T=0.0707 [0.0542, 0.0884])
- **ai_revenue_usd_b** (mean=977.4851, std=92.8489, param_var_share=37.7%): `algo_efficiency_rate` (S_T=0.5125 [0.4533, 0.5797]), `grid_fab_lead_friction` (S_T=0.2004 [0.1746, 0.2286]), `enterprise_overhead_mult` (S_T=0.0999 [0.085, 0.1171])
- **us_china_gap** (mean=0.6813, std=0.071, param_var_share=22.1%): `paradigm_ceiling` (S_T=0.3181 [0.2627, 0.3735]), `algo_efficiency_rate` (S_T=0.1595 [0.1351, 0.1901]), `enterprise_overhead_mult` (S_T=0.0893 [0.0749, 0.1054])
- **gw_energized** (mean=191.2079, std=9.679, param_var_share=23.3%): `grid_fab_lead_friction` (S_T=0.7537 [0.6695, 0.8395]), `credit_crunch_sensitivity` (S_T=0.0182 [0.0154, 0.0212]), `capex_saturation_level` (S_T=0.005 [0.0042, 0.0059])
- **max_capex_drawdown** (mean=0.1863, std=0.0464, param_var_share=12.8%): `credit_crunch_sensitivity` (S_T=0.3014 [0.2579, 0.3502]), `capex_saturation_level` (S_T=0.2318 [0.2, 0.2679]), `ai_rev_level` (S_T=0.1198 [0.0953, 0.1455])
- **alignment_assurance** (mean=0.7781, std=0.051, param_var_share=60.5%): `safety_defense_scaling` (S_T=0.9452 [0.859, 1.0]), `algo_efficiency_rate` (S_T=0.0155 [0.0134, 0.0179]), `paradigm_ceiling` (S_T=0.0094 [0.0074, 0.0116])
- **taiwan_rupture_prob** (mean=0.0638, std=0.064, param_var_share=6.9%): `taiwan_base_hazard` (S_T=0.2021 [0.157, 0.2525]), `espionage_leak_rate` (S_T=0.0009 [0.0, 0.0029]), `cyber_offense_asymmetry` (S_T=0.0009 [0.0, 0.003])
- **broad_agi_prob** (mean=0.0, std=0.0, param_var_share=0.0%): N/A (near-zero variance)

---

## 5-Year Horizon (Q4 2026 → Q4 2031)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 1.07% (±15% cutoff band: `[0.15, 1.44, 13.45]%`) | **Cognitive AGI:** 0.34% | **Broad AGI Deployed:** 0.0% (±15% band: `[0.0, 0.0, 0.77]%`, Lag Gap: 0.34%) | **Taiwan Rupture:** 10.23%
- **Energized GW (P10/P50/P90):** `[211.8, 250.4, 292.4]` (Spread: `80.5 GW`) | **K-Gini (P10/P50/P90):** `[0.191, 0.206, 0.22]` | **Rollover Cliff Ever Active:** `98.67%` | **Catastrophic Direct:** `0.011%`

### BIC-GMM Regime Discovery (K=9, BIC=1014379.3 | Discrete Attractors: 24.12% vs Continuous Bulk: 75.88%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_5`) | **17.18%** | 3.328 | $2279.092B | 256.401 | 20.3% | 10.9% | 0.208 | 0.576 |
| 2 | `continuous_bulk` | **Unregulated Racing Regime + Low-Friction Enterprise Diffusion** (`G_7`) | **17.04%** | 3.168 | $2184.337B | 255.195 | 20.7% | 11.1% | 0.206 | 0.543 |
| 3 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_4`) | **15.98%** | 2.995 | $2055.439B | 250.458 | 21.2% | 11.2% | 0.205 | 0.492 |
| 4 | `continuous_bulk` | **Accelerated Frontier Scaling + US Frontier Lead** (`G_3`) | **13.36%** | 3.506 | $2401.703B | 259.36 | 19.9% | 11.1% | 0.209 | 0.605 |
| 5 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Bipolar US–China Parity + Open-Weight Commoditization** (`G_9`) | **12.33%** | 2.806 | $1894.785B | 245.726 | 23.1% | 10.8% | 0.202 | 0.417 |
| 6 | `discrete_attractor` | **Debt-Rollover Cliff & Credit Contagion + Multilateral Compute Governance + Populist Backlash & Regulatory Drag** (`G_6`) | **9.51%** | 3.147 | $2104.352B | 243.503 | 20.8% | 12.0% | 0.206 | 0.466 |
| 7 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Broadly Absorbed Labor Transition** (`G_8`) | **6.18%** | 3.172 | $1738.69B | 232.894 | 41.8% | 19.1% | 0.194 | 0.592 |
| 8 | `discrete_attractor` | **Accelerated Frontier Scaling + US Frontier Lead + Closed-Weight Oligopoly Moat** (`G_1`) | **4.37%** | 4.005 | $2634.405B | 267.243 | 19.2% | 10.3% | 0.211 | 0.684 |
| 9 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Unregulated Racing Regime** (`G_2`) | **4.05%** | 3.201 | $2034.331B | 240.861 | 27.0% | 23.7% | 0.206 | 0.527 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=45.31%): When algo_efficiency_rate <= 2.564 AND capex_saturation_level >= 883.575 -> regime density 47.5% (1.05x lift, 88.8% coverage)
- **`taiwan_silicon_stagflation`** (base=10.27%): When taiwan_base_hazard >= 0.017 -> regime density 12.1% (1.17x lift, 77.4% coverage)
- **`al5_rsi_breakout`** (base=1.17%): When algo_efficiency_rate >= 2.072 AND rlvr_to_rd_generalization >= 0.673 AND paradigm_ceiling >= 4.833 -> regime density 11.0% (9.42x lift, 67.0% coverage)
- **`broad_agi_deployed`** (base=0.0%): Regime too rare or universal for non-trivial PRIM box
- **`normal_tech_plateau`** (base=48.69%): When algo_efficiency_rate <= 2.577 AND rlvr_to_rd_generalization <= 0.459 -> regime density 72.8% (1.50x lift, 59.9% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.012 [+0.010, +0.014] | +0.22% | +0.07% | +0.001 (noise) | +0.00% (noise) | $+0.1B |
| **do(Allied Fab & Grid Subsidy)** | +0.005 [+0.003, +0.006] | -0.02% | +0.15% | -0.001 (noise) | +0.00% (noise) | $+116.1B |
| **do(Compute Licensing Cap)** | -0.126 [-0.128, -0.124] | -0.07% | -0.83% | +0.022 | +0.00% (noise) | $-29.1B |
| **do(Mandatory Safety Eval Gate)** | -0.065 [-0.068, -0.063] | -0.10% | -0.44% | +0.079 | +0.00% (noise) | $+30.3B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.72%, `scaling_maximalist`=21.18%, `normal_tech_skeptic`=12.05%, `fast_takeoff`=13.39%, `geopolitical_decoupling`=17.14%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_gw_energized`, `broad_agi_pct`, `capex_drawdown_35_pct`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_us_ai_rd`, `mean_us_china_gap`, `rsi_activated_pct`, `taiwan_ruptured_pct`

### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.042%** | [0.034, 0.053] | 5 |
| `unipolar_asi_escape` | **0.000%** | [0.000, 0.000] | 5 |
| `systemic_credit_collapse` | **5.510%** | [4.944, 6.141] | 2 |
| `taiwan_kinetic_rupture` | **10.220%** | [9.345, 11.177] | 2 |

**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):

| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |
|---|---:|---:|---:|---|
| `catastrophic_alignment_or_bio` | 0.043 | 0.011 [0.003, 0.019] | 4.96 | DISAGREE |
| `taiwan_kinetic_rupture` | 10.220 | 10.230 [9.998, 10.462] | -0.02 | AGREE |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=3.1988, std=0.3535, param_var_share=53.9%): `rlvr_to_rd_generalization` (S_T=0.6776 [0.5981, 0.7651]), `paradigm_ceiling` (S_T=0.1547 [0.1242, 0.1884]), `algo_efficiency_rate` (S_T=0.1394 [0.1175, 0.1647])
- **ai_revenue_usd_b** (mean=2155.8485, std=299.2773, param_var_share=52.6%): `algo_efficiency_rate` (S_T=0.621 [0.5582, 0.6988]), `grid_fab_lead_friction` (S_T=0.1913 [0.1668, 0.2185]), `enterprise_overhead_mult` (S_T=0.082 [0.0701, 0.0955])
- **us_china_gap** (mean=0.5344, std=0.0773, param_var_share=31.4%): `paradigm_ceiling` (S_T=0.5201 [0.4425, 0.6006]), `enterprise_overhead_mult` (S_T=0.2048 [0.1755, 0.2393]), `algo_efficiency_rate` (S_T=0.0809 [0.0654, 0.0989])
- **gw_energized** (mean=252.075, std=16.0105, param_var_share=26.4%): `grid_fab_lead_friction` (S_T=0.8742 [0.7866, 0.9598]), `credit_crunch_sensitivity` (S_T=0.0063 [0.0053, 0.0075]), `capex_saturation_level` (S_T=0.0048 [0.004, 0.0058])
- **max_capex_drawdown** (mean=0.2307, std=0.0414, param_var_share=12.3%): `capex_saturation_level` (S_T=0.3194 [0.2732, 0.3726]), `credit_crunch_sensitivity` (S_T=0.1869 [0.1551, 0.224]), `algo_efficiency_rate` (S_T=0.1735 [0.1456, 0.2124])
- **alignment_assurance** (mean=0.8774, std=0.0615, param_var_share=58.0%): `safety_defense_scaling` (S_T=0.9372 [0.8486, 1.0]), `algo_efficiency_rate` (S_T=0.0235 [0.0182, 0.0296]), `paradigm_ceiling` (S_T=0.0217 [0.0166, 0.0272])
- **taiwan_rupture_prob** (mean=0.1061, std=0.0802, param_var_share=6.8%): `taiwan_base_hazard` (S_T=0.2412 [0.1906, 0.2981]), `cyber_offense_asymmetry` (S_T=0.0024 [0.0, 0.0051]), `espionage_leak_rate` (S_T=0.0018 [0.0, 0.0039])
- **broad_agi_prob** (mean=0.0, std=0.0, param_var_share=0.0%): N/A (near-zero variance)

---

## 10-Year Horizon (Q4 2026 → Q4 2036)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 18.28% (±15% cutoff band: `[6.36, 19.46, 52.27]%`) | **Cognitive AGI:** 22.39% | **Broad AGI Deployed:** 12.76% (±15% band: `[1.32, 12.75, 65.34]%`, Lag Gap: 9.63%) | **Taiwan Rupture:** 19.16%
- **Energized GW (P10/P50/P90):** `[359.1, 444.6, 541.4]` (Spread: `182.3 GW`) | **K-Gini (P10/P50/P90):** `[0.23, 0.255, 0.284]` | **Rollover Cliff Ever Active:** `99.19%` | **Catastrophic Direct:** `0.198%`

### BIC-GMM Regime Discovery (K=9, BIC=817790.2 | Discrete Attractors: 33.2% vs Continuous Bulk: 66.8%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **Low-Friction Enterprise Diffusion + BTM Gas/SMR Grid Unlock + Unregulated Racing Regime** (`G_5`) | **15.31%** | 3.713 | $6788.336B | 498.455 | 20.5% | 1.0% | 0.262 | 0.298 |
| 2 | `continuous_bulk` | **Multilateral Compute Governance + Bipolar US–China Parity + Open-Weight Commoditization** (`G_4`) | **14.43%** | 3.612 | $6766.629B | 455.231 | 20.8% | 1.2% | 0.255 | 0.245 |
| 3 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Unregulated Racing Regime** (`G_6`) | **14.19%** | 3.615 | $6158.41B | 412.191 | 29.8% | 8.8% | 0.244 | 0.307 |
| 4 | `continuous_bulk` | **Multilateral Compute Governance + Populist Backlash & Regulatory Drag** (`G_1`) | **13.41%** | 4.154 | $6771.19B | 443.853 | 20.5% | 1.2% | 0.261 | 0.313 |
| 5 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Open-Weight Commoditization + Bipolar US–China Parity** (`G_9`) | **12.35%** | 3.264 | $6438.825B | 461.48 | 22.6% | 1.5% | 0.248 | 0.216 |
| 6 | `continuous_bulk` | **Populist Backlash & Regulatory Drag + Transformer/Interconnect Grid Bottleneck + Multilateral Compute Governance** (`G_8`) | **11.30%** | 3.483 | $5677.274B | 380.626 | 24.0% | 2.5% | 0.249 | 0.254 |
| 7 | `discrete_attractor` | **Broad Deployed AGI Transition + BTM Gas/SMR Grid Unlock + K-Shaped Labor Polarization** (`G_3`) | **9.10%** | 4.543 | $6797.294B | 494.381 | 19.6% | 0.9% | 0.271 | 0.371 |
| 8 | `discrete_attractor` | **Broad Deployed AGI Transition + Eroded Alignment Margin + US Frontier Lead** (`G_7`) | **5.47%** | 5.528 | $6792.205B | 452.408 | 24.0% | 1.5% | 0.273 | 0.563 |
| 9 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + AL5 RSI / Frontier Breakout + Eroded Alignment Margin** (`G_2`) | **4.45%** | 4.572 | $6366.156B | 412.778 | 27.3% | 9.2% | 0.258 | 0.409 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=7.17%): When enterprise_overhead_mult >= 2.144 AND capex_saturation_level >= 1134.609 AND credit_crunch_sensitivity >= 0.912 -> regime density 9.5% (1.33x lift, 57.8% coverage)
- **`taiwan_silicon_stagflation`** (base=18.57%): When taiwan_base_hazard >= 0.018 -> regime density 22.0% (1.18x lift, 71.7% coverage)
- **`al5_rsi_breakout`** (base=18.24%): When algo_efficiency_rate >= 2.023 AND rlvr_to_rd_generalization >= 0.597 AND paradigm_ceiling >= 4.884 -> regime density 70.8% (3.88x lift, 52.9% coverage)
- **`broad_agi_deployed`** (base=12.65%): When algo_efficiency_rate >= 2.282 AND rlvr_to_rd_generalization >= 0.531 AND paradigm_ceiling >= 5.594 -> regime density 50.7% (4.01x lift, 28.4% coverage)
- **`normal_tech_plateau`** (base=41.38%): When algo_efficiency_rate <= 2.414 AND rlvr_to_rd_generalization <= 0.429 -> regime density 74.9% (1.81x lift, 52.0% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.006 [+0.005, +0.007] | +0.24% | +0.07% | +0.000 (noise) | +0.00% (noise) | $-0.6B |
| **do(Allied Fab & Grid Subsidy)** | +0.010 [+0.007, +0.013] | +0.12% | +0.59% | -0.001 | +0.00% (noise) | $+156.0B |
| **do(Compute Licensing Cap)** | -0.094 [-0.096, -0.091] | -0.17% | -12.67% | +0.015 | -0.15% | $-2.0B |
| **do(Mandatory Safety Eval Gate)** | -0.042 [-0.044, -0.041] | +0.07% | -4.91% | +0.020 | -0.12% | $+46.8B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.36%, `scaling_maximalist`=21.29%, `normal_tech_skeptic`=11.82%, `fast_takeoff`=13.41%, `geopolitical_decoupling`=17.56%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_gw_energized`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_us_ai_rd`, `mean_us_china_gap`, `rsi_activated_pct`, `broad_agi_pct`, `taiwan_ruptured_pct`, `capex_drawdown_35_pct`

### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.175%** | [0.143, 0.214] | 4 |
| `unipolar_asi_escape` | **0.007%** | [0.005, 0.009] | 5 |
| `systemic_credit_collapse` | **4.970%** | [4.440, 5.564] | 2 |
| `taiwan_kinetic_rupture` | **19.200%** | [18.021, 20.456] | 2 |

**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):

| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |
|---|---:|---:|---:|---|
| `catastrophic_alignment_or_bio` | 0.175 | 0.198 [0.164, 0.232] | -0.92 | AGREE |
| `taiwan_kinetic_rupture` | 19.200 | 19.160 [18.859, 19.461] | 0.06 | AGREE |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=3.8781, std=0.6241, param_var_share=74.5%): `rlvr_to_rd_generalization` (S_T=0.5973 [0.523, 0.682]), `paradigm_ceiling` (S_T=0.3843 [0.3054, 0.4752]), `algo_efficiency_rate` (S_T=0.1346 [0.1055, 0.1671])
- **ai_revenue_usd_b** (mean=6503.0561, std=434.0505, param_var_share=48.8%): `algo_efficiency_rate` (S_T=0.4282 [0.3483, 0.5329]), `paradigm_ceiling` (S_T=0.2867 [0.2259, 0.3613]), `grid_fab_lead_friction` (S_T=0.2734 [0.2148, 0.35])
- **us_china_gap** (mean=0.303, std=0.0878, param_var_share=45.5%): `paradigm_ceiling` (S_T=0.5899 [0.4666, 0.733]), `enterprise_overhead_mult` (S_T=0.2423 [0.2016, 0.2891]), `rlvr_to_rd_generalization` (S_T=0.2289 [0.177, 0.2881])
- **gw_energized** (mean=449.5148, std=44.7999, param_var_share=40.0%): `grid_fab_lead_friction` (S_T=0.8407 [0.7596, 0.9285]), `algo_efficiency_rate` (S_T=0.0292 [0.025, 0.0336]), `labor_displacement_elasticity` (S_T=0.0144 [0.0123, 0.0168])
- **max_capex_drawdown** (mean=0.2343, std=0.0436, param_var_share=14.2%): `capex_saturation_level` (S_T=0.2758 [0.2292, 0.3246]), `algo_efficiency_rate` (S_T=0.1938 [0.1655, 0.2258]), `credit_crunch_sensitivity` (S_T=0.1549 [0.1309, 0.1833])
- **alignment_assurance** (mean=0.9365, std=0.0421, param_var_share=35.5%): `rlvr_to_rd_generalization` (S_T=0.6311 [0.4165, 0.964]), `paradigm_ceiling` (S_T=0.4788 [0.2739, 0.8276]), `algo_efficiency_rate` (S_T=0.2383 [0.1412, 0.3776])
- **taiwan_rupture_prob** (mean=0.1915, std=0.1147, param_var_share=8.5%): `taiwan_base_hazard` (S_T=0.3981 [0.334, 0.4622]), `cyber_offense_asymmetry` (S_T=0.0102 [0.0068, 0.0145]), `safety_defense_scaling` (S_T=0.0087 [0.0058, 0.0118])
- **broad_agi_prob** (mean=0.1313, std=0.1869, param_var_share=30.6%): `paradigm_ceiling` (S_T=0.5264 [0.426, 0.6454]), `algo_efficiency_rate` (S_T=0.4703 [0.3799, 0.5673]), `rlvr_to_rd_generalization` (S_T=0.2533 [0.2056, 0.3033])
