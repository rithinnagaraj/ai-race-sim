# AI Race `v5.1` GPU Sweep — Decision-Grade Emergent Trajectory Report
**Preset:** `full` | **Worldview:** `empirical_baseline` | **Backend:** `gpu` | **Wall Time:** `628.11s`
Architecture: Quarterly Time-Series SMC (6 identifiable params + 8 external worldview priors) → Parameter-Holdout Backtest → 7-Agent MARL + Discounted NashConv Guard → 20k Micro-Contagion + Dual-Channel Taiwan + Leverage-Gated Rollover Cliff + BIC-GMM/PRIM/CART + Matched-Control `do()` Counterfactuals + Bootstrap Sobol + Ledger.

---

## Stage 1A: Quarterly Time-Series Bayesian Calibration (Multi-Chain SMC)
- **Particles:** 4096 (4 chains) | **Max Split-R_hat:** `1.0021` | **PPC 90% CI:** `10/10` | **Shrunk Historical Params (<0.85):** `3/6`
| Parameter | Group | Prior Mean | Post Mean | Eff WV Mean | Std Shrink | KL (nats) | Split-Rhat | 90% CI |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `algo_efficiency_rate` | smc_calibrated | 2.15 | **2.1023** | 2.1023 | 0.647 | 0.1515 | 1.0011 | [1.6975, 2.5396] |
| `enterprise_overhead_mult` | smc_calibrated | 2.75 | **2.6055** | 2.6055 | 0.861 | 0.0547 | 1.001 | [1.8446, 3.4189] |
| `grid_fab_lead_friction` | smc_calibrated | 1.05 | **1.0968** | 1.0968 | 0.456 | 0.4113 | 1.0001 | [0.942, 1.2739] |
| `price_erosion_elasticity` | smc_calibrated | 0.38 | **0.3961** | 0.3961 | 0.873 | 0.0227 | 1.0005 | [0.1834, 0.6244] |
| `china_indigenization_rate` | smc_calibrated | 1.02 | **1.0367** | 1.0367 | 0.941 | 0.0058 | 1.0006 | [0.6542, 1.4467] |
| `labor_displacement_elasticity` | smc_calibrated | 1.05 | **1.0559** | 1.0559 | 0.758 | 0.0645 | 1.0021 | [0.6654, 1.4655] |
| `rlvr_to_rd_generalization` | external_worldview:empirical_baseline | 0.48 | **0.4935** | 0.4935 | 1.0 | 0.0 | — | [0.2165, 0.7872] |
| `paradigm_ceiling` | external_worldview:empirical_baseline | 5.4 | **5.6622** | 5.6622 | 1.0 | 0.0 | — | [3.3301, 8.3259] |
| `paradigm_jump_hazard` | external_worldview:empirical_baseline | 0.045 | **0.0536** | 0.0536 | 1.0 | 0.0 | — | [0.0116, 0.1062] |
| `credit_crunch_sensitivity` | external_worldview:empirical_baseline | 1.05 | **1.0655** | 1.0655 | 1.0 | 0.0 | — | [0.6765, 1.481] |
| `taiwan_base_hazard` | external_worldview:empirical_baseline | 0.02 | **0.021** | 0.021 | 1.0 | 0.0 | — | [0.0081, 0.035] |
| `espionage_leak_rate` | external_worldview:empirical_baseline | 0.085 | **0.0896** | 0.0896 | 1.0 | 0.0 | — | [0.0371, 0.149] |
| `cyber_offense_asymmetry` | external_worldview:empirical_baseline | 1.1 | **1.11** | 1.11 | 1.0 | 0.0 | — | [0.8369, 1.412] |
| `safety_defense_scaling` | external_worldview:empirical_baseline | 0.96 | **0.9695** | 0.9695 | 1.0 | 0.0 | — | [0.5985, 1.349] |

## Stage 1B: In-Model Parameter-Only Temporal Holdout (Train 2022–2024 → Score 2025–2026)
- **Holdout 90% Coverage:** `96.9%` | **Mean CRPS Skill vs OLS Drift:** `+0.046` | **Series Beating OLS:** `5/8`
| Series | Q4 2026 Actual | Holdout Median | Holdout 90% CI | Cov | CRPS Skill |
|---|---:|---:|---:|---:|---:|
| `capex_annual` | 800.0 | 816.626 | [668.455, 915.806] | 100% | +0.783 |
| `gw_energized` | 105.0 | 109.445 | [92.326, 133.385] | 100% | -1.002 |
| `ai_revenue_annual` | 245.0 | 233.03 | [154.696, 321.034] | 88% | +0.498 |
| `log_token_price` | 0.0 | 0.0 | [-0.209, 0.217] | 100% | +0.097 |
| `us_code_math` | 2.35 | 2.488 | [1.865, 3.075] | 100% | -1.244 |
| `hbm_adequacy` | 0.76 | 0.764 | [0.704, 0.808] | 100% | -0.119 |
| `us_open_gap` | 0.4 | 0.379 | [0.253, 0.53] | 88% | +0.835 |
| `displacement_rate` | 0.035 | 0.037 | [0.019, 0.063] | 100% | +0.521 |

---

## Stage 2: 7-Agent MARL Self-Play & Discounted NashConv Guard
- Seed `203611` (`empirical_balanced`): entropy=`0.8738`, KL=`0.00093`, NashConv=`0.2894` (1.42% norm, gate=`PASS`)
- Seed `203712` (`hubristic_fomo_race`): entropy=`0.8746`, KL=`0.00049`, NashConv=`0.2252` (0.99% norm, gate=`PASS`)
- Seed `203813` (`precautionary_safety`): entropy=`0.8309`, KL=`0.00068`, NashConv=`0.2732` (1.2% norm, gate=`PASS`)
- Seed `203914` (`geopolitical_hardline`): entropy=`0.8455`, KL=`0.00113`, NashConv=`0.3064` (1.35% norm, gate=`PASS`)
- Seed `204015` (`frugal_roi_disciplined`): entropy=`0.8801`, KL=`0.00052`, NashConv=`0.2434` (1.34% norm, gate=`PASS`)

---

## 3-Year Horizon (Q4 2026 → Q4 2029)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 0.0% | **Cognitive AGI:** 0.0% | **Broad AGI Deployed:** 0.0% (Deployment Lag Gap: 0.0%) | **Taiwan Rupture:** 6.27%
- **Energized GW (P10/P50/P90):** `[173.1, 193.7, 215.8]` (Spread: `42.7 GW`) | **K-Gini (P10/P50/P90):** `[0.169, 0.177, 0.184]` | **Rollover Cliff Ever Active:** `0.14%`

### BIC-GMM Regime Discovery (K=9, BIC=845749.3 | Discrete Attractors: 6.27% vs Continuous Bulk: 93.73%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **US Frontier Lead** (`G_2`) | **18.15%** | 2.886 | $613.292B | 195.326 | 30.9% | 0.0% | 0.177 | 0.758 |
| 2 | `continuous_bulk` | **Bipolar US–China Parity** (`G_8`) | **16.67%** | 2.783 | $588.132B | 194.063 | 33.8% | 0.0% | 0.176 | 0.626 |
| 3 | `continuous_bulk` | **High-ROI Post-Normalization Expansion + Accelerated Frontier Scaling + US Frontier Lead** (`G_9`) | **13.84%** | 3.023 | $645.695B | 196.156 | 29.5% | 0.0% | 0.178 | 0.836 |
| 4 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_1`) | **12.57%** | 2.69 | $564.343B | 192.986 | 34.8% | 0.0% | 0.177 | 0.669 |
| 5 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Bipolar US–China Parity + Open-Weight Commoditization** (`G_4`) | **11.81%** | 2.565 | $537.214B | 192.715 | 36.5% | 0.0% | 0.176 | 0.528 |
| 6 | `continuous_bulk` | **Bipolar US–China Parity** (`G_7`) | **10.40%** | 2.958 | $617.411B | 194.184 | 32.7% | 0.0% | 0.177 | 0.631 |
| 7 | `continuous_bulk` | **High-ROI Post-Normalization Expansion + Accelerated Frontier Scaling + US Frontier Lead** (`G_6`) | **10.28%** | 3.23 | $686.904B | 198.003 | 27.2% | 0.0% | 0.178 | 0.859 |
| 8 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Architectural Scaling Plateau (Normal Tech)** (`G_3`) | **6.27%** | 2.579 | $465.2B | 185.101 | 45.0% | 20.4% | 0.174 | 0.524 |
| 9 | `discrete_attractor` | **High-ROI Post-Normalization Expansion + AL5 RSI / Frontier Breakout + US Frontier Lead** (`G_5`) | **0.00%** | 4.775 | $828.802B | 207.806 | 25.1% | 0.0% | 0.171 | 1.233 |

### PRIM & CART Actionable Scenario Boxes
- **`capex_bust_or_credit_cliff`** (base=15.89%): When enterprise_overhead_mult >= 2.106 -> regime density 16.9% (1.06x lift, 90.0% coverage)
- **`taiwan_silicon_stagflation`** (base=6.27%): When grid_fab_lead_friction >= 0.994 AND taiwan_base_hazard >= 0.019 -> regime density 8.1% (1.28x lift, 60.8% coverage)
- **`al5_rsi_breakout`** (base=0.01%): Regime too rare or universal for non-trivial PRIM box
- **`broad_agi_deployed`** (base=0.0%): Regime too rare or universal for non-trivial PRIM box
- **`normal_tech_plateau`** (base=25.0%): When algo_efficiency_rate <= 2.199 AND rlvr_to_rd_generalization <= 0.331 -> regime density 81.9% (3.27x lift, 41.1% coverage)

### Matched-Control Equilibrium `do()` Policy Counterfactuals (ATE & Lucas Delta)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.018 [+0.017, +0.019] | +0.12% | +0.02% | +0.001 | $+0.6B |
| **do(Allied Fab & Grid Subsidy)** | -0.005 [-0.006, -0.004] | +0.12% | +0.02% | -0.007 | $+4.8B |
| **do(Compute Licensing Cap)** | -0.138 [-0.140, -0.137] | +0.02% | +0.00% | +0.020 | $-56.8B |
| **do(Mandatory Safety Eval Gate)** | -0.070 [-0.071, -0.069] | +0.07% | +0.00% | +0.213 | $-21.3B |

### Worldview-Invariance Summary (Defensive-Mixture IS Across 5 Presets)
- **ESS Ratio by Worldview:** `empirical_baseline`=67.78%, `scaling_maximalist`=16.32%, `normal_tech_skeptic`=12.14%, `fast_takeoff`=12.21%, `geopolitical_decoupling`=13.18%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_gw_energized`, `broad_agi_pct`, `capex_drawdown_35_pct`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_us_ai_rd`, `mean_us_china_gap`, `rsi_activated_pct`, `taiwan_ruptured_pct`

### Au & Beck Rare-Event Tails (Exact Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.000%** | [0.000, 0.000] | 5 |
| `unipolar_asi_escape` | **0.000%** | [0.000, 0.000] | 5 |
| `systemic_credit_collapse` | **0.000%** | [0.000, 0.000] | 5 |
| `taiwan_kinetic_rupture` | **6.655%** | [5.947, 7.447] | 2 |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs)
- **us_ai_rd** (mean=2.8479, std=0.2565): `rlvr_to_rd_generalization` (S_T=0.7205 [0.641, 0.8052]), `algo_efficiency_rate` (S_T=0.2137 [0.1828, 0.2461]), `paradigm_ceiling` (S_T=0.0771 [0.0586, 0.0974])
- **ai_revenue_usd_b** (mean=596.435, std=54.1641): `enterprise_overhead_mult` (S_T=0.3993 [0.3528, 0.4532]), `algo_efficiency_rate` (S_T=0.3374 [0.2925, 0.387]), `price_erosion_elasticity` (S_T=0.1542 [0.1343, 0.1771])
- **us_china_gap** (mean=0.6907, std=0.072): `paradigm_ceiling` (S_T=0.3021 [0.2405, 0.3638]), `algo_efficiency_rate` (S_T=0.2818 [0.2435, 0.323]), `espionage_leak_rate` (S_T=0.087 [0.0708, 0.1048])
- **gw_energized** (mean=194.2661, std=9.1113): `grid_fab_lead_friction` (S_T=0.8034 [0.7322, 0.8755]), `taiwan_base_hazard` (S_T=0.0009 [0.0007, 0.0011]), `labor_displacement_elasticity` (S_T=0.0002 [0.0002, 0.0003])
- **max_capex_drawdown** (mean=0.3325, std=0.0231): `enterprise_overhead_mult` (S_T=0.1273 [0.109, 0.1473]), `algo_efficiency_rate` (S_T=0.0681 [0.058, 0.0793]), `price_erosion_elasticity` (S_T=0.0334 [0.0282, 0.0394])
- **alignment_assurance** (mean=0.6992, std=0.0634): `safety_defense_scaling` (S_T=0.7829 [0.6963, 0.8725]), `algo_efficiency_rate` (S_T=0.0115 [0.0094, 0.014]), `cyber_offense_asymmetry` (S_T=0.0096 [0.0078, 0.0116])
- **taiwan_rupture_prob** (mean=0.0635, std=0.0639): `taiwan_base_hazard` (S_T=0.2028 [0.1557, 0.2559]), `espionage_leak_rate` (S_T=0.0019 [0.0, 0.0049]), `safety_defense_scaling` (S_T=0.0009 [0.0, 0.003])
- **broad_agi_prob** (mean=0.0, std=0.0): `algo_efficiency_rate` (S_T=0.0 [0.0, 0.0]), `enterprise_overhead_mult` (S_T=0.0 [0.0, 0.0]), `grid_fab_lead_friction` (S_T=0.0 [0.0, 0.0])

---

## 5-Year Horizon (Q4 2026 → Q4 2031)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 1.41% | **Cognitive AGI:** 1.44% | **Broad AGI Deployed:** 0.01% (Deployment Lag Gap: 1.43%) | **Taiwan Rupture:** 10.49%
- **Energized GW (P10/P50/P90):** `[215.4, 247.5, 281.8]` (Spread: `66.4 GW`) | **K-Gini (P10/P50/P90):** `[0.195, 0.209, 0.222]` | **Rollover Cliff Ever Active:** `0.14%`

### BIC-GMM Regime Discovery (K=9, BIC=879957.2 | Discrete Attractors: 13.06% vs Continuous Bulk: 86.94%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_7`) | **22.97%** | 3.294 | $978.231B | 248.744 | 33.7% | 0.0% | 0.209 | 0.66 |
| 2 | `continuous_bulk` | **High-ROI Post-Normalization Expansion + US Frontier Lead** (`G_6`) | **21.68%** | 3.502 | $1050.356B | 249.911 | 31.7% | 0.0% | 0.211 | 0.72 |
| 3 | `continuous_bulk` | **Bipolar US–China Parity + Open-Weight Commoditization** (`G_2`) | **16.81%** | 3.12 | $907.422B | 247.461 | 35.6% | 0.0% | 0.208 | 0.595 |
| 4 | `continuous_bulk` | **High-ROI Post-Normalization Expansion + Accelerated Frontier Scaling + US Frontier Lead** (`G_1`) | **14.02%** | 3.763 | $1132.602B | 251.778 | 29.1% | 0.0% | 0.213 | 0.797 |
| 5 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Bipolar US–China Parity + Open-Weight Commoditization** (`G_3`) | **11.46%** | 2.882 | $822.511B | 247.864 | 36.9% | 0.0% | 0.206 | 0.508 |
| 6 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Architectural Scaling Plateau (Normal Tech)** (`G_9`) | **4.42%** | 2.852 | $658.296B | 234.665 | 51.1% | 12.9% | 0.19 | 0.509 |
| 7 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Unregulated Racing Regime** (`G_8`) | **4.40%** | 3.175 | $794.779B | 239.955 | 39.2% | 21.2% | 0.206 | 0.543 |
| 8 | `discrete_attractor` | **High-ROI Post-Normalization Expansion + AL5 RSI / Frontier Breakout + US Frontier Lead** (`G_5`) | **2.57%** | 4.49 | $1258.884B | 253.954 | 27.0% | 0.0% | 0.216 | 0.938 |
| 9 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Unregulated Racing Regime + Open-Weight Commoditization** (`G_4`) | **1.67%** | 3.333 | $883.551B | 246.466 | 33.5% | 1.5% | 0.21 | 0.601 |

### PRIM & CART Actionable Scenario Boxes
- **`capex_bust_or_credit_cliff`** (base=19.68%): When enterprise_overhead_mult >= 2.106 -> regime density 21.0% (1.06x lift, 90.1% coverage)
- **`taiwan_silicon_stagflation`** (base=10.73%): When taiwan_base_hazard >= 0.017 -> regime density 12.8% (1.20x lift, 78.9% coverage)
- **`al5_rsi_breakout`** (base=1.47%): When algo_efficiency_rate >= 2.081 AND rlvr_to_rd_generalization >= 0.662 AND paradigm_ceiling >= 4.260 -> regime density 16.7% (11.38x lift, 80.1% coverage)
- **`broad_agi_deployed`** (base=0.02%): When No single narrow parameter box isolates this regime -> regime density 0.0% (1.00x lift, 100.0% coverage)
- **`normal_tech_plateau`** (base=25.0%): When algo_efficiency_rate <= 2.202 AND rlvr_to_rd_generalization <= 0.299 -> regime density 86.3% (3.45x lift, 33.7% coverage)

### Matched-Control Equilibrium `do()` Policy Counterfactuals (ATE & Lucas Delta)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.005 [+0.003, +0.007] | +0.10% | -0.05% | -0.007 | $+3.3B |
| **do(Allied Fab & Grid Subsidy)** | +0.022 [+0.021, +0.024] | +0.20% | -0.02% | -0.010 | $-5.4B |
| **do(Compute Licensing Cap)** | -0.112 [-0.114, -0.110] | +0.05% | -2.42% | +0.031 | $-129.0B |
| **do(Mandatory Safety Eval Gate)** | -0.081 [-0.082, -0.079] | -0.20% | -1.51% | +0.319 | $-78.1B |

### Worldview-Invariance Summary (Defensive-Mixture IS Across 5 Presets)
- **ESS Ratio by Worldview:** `empirical_baseline`=68.07%, `scaling_maximalist`=16.31%, `normal_tech_skeptic`=11.76%, `fast_takeoff`=12.75%, `geopolitical_decoupling`=13.48%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_gw_energized`, `capex_drawdown_35_pct`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_ai_revenue_usd_b`, `mean_us_ai_rd`, `mean_us_china_gap`, `rsi_activated_pct`, `broad_agi_pct`, `taiwan_ruptured_pct`, `mean_alignment`

### Au & Beck Rare-Event Tails (Exact Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.118%** | [0.097, 0.144] | 5 |
| `unipolar_asi_escape` | **0.000%** | [0.000, 0.000] | 5 |
| `systemic_credit_collapse` | **0.000%** | [0.000, 0.001] | 5 |
| `taiwan_kinetic_rupture` | **10.620%** | [9.722, 11.601] | 2 |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs)
- **us_ai_rd** (mean=3.3276, std=0.3934): `rlvr_to_rd_generalization` (S_T=0.6619 [0.5914, 0.7371]), `algo_efficiency_rate` (S_T=0.2471 [0.2105, 0.2924]), `paradigm_ceiling` (S_T=0.1424 [0.1146, 0.1721])
- **ai_revenue_usd_b** (mean=967.7218, std=119.7033): `algo_efficiency_rate` (S_T=0.4252 [0.3729, 0.4874]), `enterprise_overhead_mult` (S_T=0.2634 [0.2295, 0.3041]), `paradigm_ceiling` (S_T=0.1497 [0.1229, 0.1787])
- **us_china_gap** (mean=0.6554, std=0.0893): `paradigm_ceiling` (S_T=0.3935 [0.3315, 0.458]), `algo_efficiency_rate` (S_T=0.2219 [0.183, 0.2692]), `espionage_leak_rate` (S_T=0.1002 [0.0841, 0.119])
- **gw_energized** (mean=248.4031, std=14.2832): `grid_fab_lead_friction` (S_T=0.794 [0.7216, 0.8707]), `taiwan_base_hazard` (S_T=0.0012 [0.0009, 0.0016]), `labor_displacement_elasticity` (S_T=0.0005 [0.0004, 0.0006])
- **max_capex_drawdown** (mean=0.3428, std=0.028): `enterprise_overhead_mult` (S_T=0.1745 [0.1505, 0.2007]), `algo_efficiency_rate` (S_T=0.1327 [0.1117, 0.1559]), `price_erosion_elasticity` (S_T=0.0553 [0.0472, 0.0645])
- **alignment_assurance** (mean=0.6578, std=0.1009): `safety_defense_scaling` (S_T=0.8404 [0.7505, 0.9267]), `algo_efficiency_rate` (S_T=0.0198 [0.0148, 0.0266]), `cyber_offense_asymmetry` (S_T=0.0148 [0.0125, 0.0174])
- **taiwan_rupture_prob** (mean=0.1081, std=0.0811): `taiwan_base_hazard` (S_T=0.3309 [0.2527, 0.4151]), `espionage_leak_rate` (S_T=0.0029 [0.0006, 0.0056]), `algo_efficiency_rate` (S_T=0.0023 [0.0006, 0.0048])
- **broad_agi_prob** (mean=0.0001, std=0.002): `algo_efficiency_rate` (S_T=1.0 [0.0, 1.0]), `enterprise_overhead_mult` (S_T=1.0 [0.0, 1.0]), `rlvr_to_rd_generalization` (S_T=1.0 [0.0, 1.0])

---

## 10-Year Horizon (Q4 2026 → Q4 2036)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 36.22% | **Cognitive AGI:** 53.06% | **Broad AGI Deployed:** 49.23% (Deployment Lag Gap: 3.83%) | **Taiwan Rupture:** 20.74%
- **Energized GW (P10/P50/P90):** `[291.3, 346.3, 407.9]` (Spread: `116.6 GW`) | **K-Gini (P10/P50/P90):** `[0.291, 0.325, 0.348]` | **Rollover Cliff Ever Active:** `0.12%`

### BIC-GMM Regime Discovery (K=9, BIC=878511.4 | Discrete Attractors: 34.41% vs Continuous Bulk: 65.59%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + High Alignment Assurance + Open-Weight Commoditization** (`G_6`) | **21.69%** | 3.78 | $2097.629B | 348.153 | 34.5% | 0.0% | 0.325 | 0.559 |
| 2 | `continuous_bulk` | **Broad Deployed AGI Transition** (`G_1`) | **17.70%** | 4.368 | $2293.629B | 354.08 | 33.1% | 0.0% | 0.33 | 0.608 |
| 3 | `continuous_bulk` | **High-ROI Post-Normalization Expansion + Broad Deployed AGI Transition + Eroded Alignment Margin** (`G_2`) | **13.95%** | 4.826 | $2490.313B | 360.925 | 31.2% | 0.0% | 0.333 | 0.726 |
| 4 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Open-Weight Commoditization + Bipolar US–China Parity** (`G_4`) | **12.24%** | 3.396 | $1783.134B | 341.823 | 35.2% | 0.0% | 0.316 | 0.439 |
| 5 | `discrete_attractor` | **High-ROI Post-Normalization Expansion + Broad Deployed AGI Transition + US Frontier Lead** (`G_3`) | **9.21%** | 6.268 | $2933.292B | 371.927 | 28.4% | 0.0% | 0.336 | 0.973 |
| 6 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Architectural Scaling Plateau (Normal Tech)** (`G_5`) | **7.87%** | 3.611 | $1791.656B | 315.702 | 44.0% | 2.3% | 0.281 | 0.536 |
| 7 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Unregulated Racing Regime + Populist Backlash & Regulatory Drag** (`G_8`) | **7.24%** | 3.886 | $1802.873B | 340.727 | 34.1% | 9.6% | 0.32 | 0.501 |
| 8 | `discrete_attractor` | **AL5 RSI / Frontier Breakout + Transformer/Interconnect Grid Bottleneck + Broadly Absorbed Labor Transition** (`G_9`) | **5.21%** | 4.515 | $2084.334B | 324.263 | 39.7% | 0.5% | 0.31 | 0.698 |
| 9 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Broad Deployed AGI Transition + Closed-Weight Oligopoly Moat** (`G_7`) | **4.88%** | 5.278 | $2343.998B | 351.028 | 31.8% | 5.6% | 0.321 | 0.792 |

### PRIM & CART Actionable Scenario Boxes
- **`capex_bust_or_credit_cliff`** (base=19.89%): When enterprise_overhead_mult >= 2.248 AND price_erosion_elasticity >= 0.251 -> regime density 22.8% (1.14x lift, 75.5% coverage)
- **`taiwan_silicon_stagflation`** (base=20.81%): When taiwan_base_hazard >= 0.016 -> regime density 23.9% (1.15x lift, 82.3% coverage)
- **`al5_rsi_breakout`** (base=36.55%): When algo_efficiency_rate >= 1.944 AND rlvr_to_rd_generalization >= 0.507 AND paradigm_ceiling >= 4.850 -> regime density 89.5% (2.45x lift, 54.8% coverage)
- **`broad_agi_deployed`** (base=49.26%): When algo_efficiency_rate >= 2.020 AND rlvr_to_rd_generalization >= 0.254 AND paradigm_ceiling >= 4.888 -> regime density 81.9% (1.66x lift, 61.3% coverage)
- **`normal_tech_plateau`** (base=25.0%): When algo_efficiency_rate <= 2.162 AND rlvr_to_rd_generalization <= 0.364 AND paradigm_ceiling <= 6.250 -> regime density 80.7% (3.23x lift, 31.5% coverage)

### Matched-Control Equilibrium `do()` Policy Counterfactuals (ATE & Lucas Delta)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.001 [-0.001, +0.002] | -0.05% | -0.66% | +0.013 | $+8.9B |
| **do(Allied Fab & Grid Subsidy)** | +0.014 [+0.012, +0.016] | -0.02% | -0.54% | -0.021 | $+17.8B |
| **do(Compute Licensing Cap)** | -0.096 [-0.099, -0.092] | +0.34% | -21.90% | +0.010 | $-271.7B |
| **do(Mandatory Safety Eval Gate)** | -0.053 [-0.056, -0.050] | +0.10% | -3.88% | +0.404 | $-112.5B |

### Worldview-Invariance Summary (Defensive-Mixture IS Across 5 Presets)
- **ESS Ratio by Worldview:** `empirical_baseline`=67.4%, `scaling_maximalist`=16.54%, `normal_tech_skeptic`=11.78%, `fast_takeoff`=12.72%, `geopolitical_decoupling`=13.23%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_gw_energized`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_ai_revenue_usd_b`, `mean_us_ai_rd`, `mean_us_china_gap`, `rsi_activated_pct`, `broad_agi_pct`, `taiwan_ruptured_pct`, `capex_drawdown_35_pct`, `mean_alignment`

### Au & Beck Rare-Event Tails (Exact Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **33.900%** | [32.464, 35.399] | 1 |
| `unipolar_asi_escape` | **1.257%** | [1.079, 1.464] | 3 |
| `systemic_credit_collapse` | **0.002%** | [0.001, 0.003] | 5 |
| `taiwan_kinetic_rupture` | **21.000%** | [19.775, 22.301] | 1 |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs)
- **us_ai_rd** (mean=4.3023, std=0.8496): `rlvr_to_rd_generalization` (S_T=0.5409 [0.4686, 0.633]), `paradigm_ceiling` (S_T=0.3 [0.2395, 0.3778]), `algo_efficiency_rate` (S_T=0.1632 [0.1338, 0.1942])
- **ai_revenue_usd_b** (mean=2183.6909, std=298.7989): `paradigm_ceiling` (S_T=0.5018 [0.4143, 0.6056]), `algo_efficiency_rate` (S_T=0.3425 [0.2906, 0.3979]), `rlvr_to_rd_generalization` (S_T=0.1369 [0.1094, 0.1723])
- **us_china_gap** (mean=0.6265, std=0.155): `paradigm_ceiling` (S_T=0.3662 [0.2945, 0.4456]), `rlvr_to_rd_generalization` (S_T=0.1997 [0.1617, 0.2493]), `espionage_leak_rate` (S_T=0.1792 [0.1516, 0.2101])
- **gw_energized** (mean=347.9258, std=25.78): `grid_fab_lead_friction` (S_T=0.7845 [0.7036, 0.8622]), `algo_efficiency_rate` (S_T=0.0273 [0.0234, 0.0317]), `enterprise_overhead_mult` (S_T=0.0239 [0.0202, 0.0283])
- **max_capex_drawdown** (mean=0.3425, std=0.0283): `enterprise_overhead_mult` (S_T=0.1697 [0.1432, 0.1991]), `algo_efficiency_rate` (S_T=0.1242 [0.1062, 0.1438]), `price_erosion_elasticity` (S_T=0.0513 [0.0434, 0.0602])
- **alignment_assurance** (mean=0.3022, std=0.1727): `safety_defense_scaling` (S_T=0.6038 [0.5287, 0.6803]), `rlvr_to_rd_generalization` (S_T=0.2425 [0.1961, 0.2947]), `paradigm_ceiling` (S_T=0.1521 [0.1108, 0.1996])
- **taiwan_rupture_prob** (mean=0.209, std=0.1192): `taiwan_base_hazard` (S_T=0.3735 [0.3146, 0.4388]), `safety_defense_scaling` (S_T=0.0067 [0.0038, 0.01]), `cyber_offense_asymmetry` (S_T=0.0064 [0.0038, 0.0098])
- **broad_agi_prob** (mean=0.4897, std=0.3549): `paradigm_ceiling` (S_T=0.4756 [0.4038, 0.5541]), `algo_efficiency_rate` (S_T=0.4285 [0.3642, 0.4941]), `rlvr_to_rd_generalization` (S_T=0.1638 [0.1311, 0.2006])
