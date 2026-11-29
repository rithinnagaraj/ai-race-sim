# AI Race `v5.3` GPU Sweep — Prior-Conditioned Scenario & Policy Report
**Preset:** `full` | **Worldview:** `empirical_baseline` | **Backend:** `gpu` | **Wall Time:** `665.39s`

> **Epistemic Scope Disclosure:** Six historical parameters are fitted via quarterly SMC against `v5/data/historical_2022_2026.csv`; the remaining eight long-horizon parameters (`paradigm_ceiling`, `rlvr_to_rd_generalization`, `taiwan_base_hazard`, etc.) are **unfitted external priors**. Accordingly, 10-year RSI, Broad AGI, and Catastrophe rates are **prior-conditioned scenario projections** (with `+/-15%` cutoff sensitivity bands reported below), Stage 1B is an **in-model parameter sensitivity check** (not untouched out-of-sample), Stage 2 checks **approximate IPPO best-response stability** (not guaranteed Nash equilibrium), and Stage 3B is a **2-Stage Paired-CRN Strategic Fork Tree** (not Monte Carlo Tree Search).

---

## Stage 1A: Quarterly Time-Series Bayesian Calibration (Multi-Chain SMC)
- **Particles:** 4096 (4 chains) | **Max Split-R_hat:** `1.0012` | **PPC 90% CI:** `9/10` | **Shrunk Historical Params (<0.85):** `3/6`
| Parameter | Group | Prior Mean | Post Mean | Eff WV Mean | Std Shrink | KL (nats) | Split-Rhat | 90% CI |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `algo_efficiency_rate` | smc_calibrated | 2.15 | **2.1755** | 2.1755 | 0.663 | 0.1331 | 1.001 | [1.7553, 2.6274] |
| `enterprise_overhead_mult` | smc_calibrated | 2.75 | **2.5564** | 2.5564 | 0.891 | 0.0743 | 1.0002 | [1.7753, 3.392] |
| `grid_fab_lead_friction` | smc_calibrated | 1.05 | **1.0657** | 1.0657 | 0.449 | 0.404 | 1.0 | [0.9139, 1.2304] |
| `price_erosion_elasticity` | smc_calibrated | 0.38 | **0.3948** | 0.3948 | 0.875 | 0.0213 | 1.0 | [0.181, 0.6207] |
| `china_indigenization_rate` | smc_calibrated | 1.02 | **1.0284** | 1.0284 | 0.925 | 0.0064 | 1.0012 | [0.6398, 1.4136] |
| `labor_displacement_elasticity` | smc_calibrated | 1.05 | **1.0527** | 1.0527 | 0.75 | 0.0691 | 1.0011 | [0.6714, 1.4608] |
| `rlvr_to_rd_generalization` | external_worldview:empirical_baseline | 0.48 | **0.4935** | 0.4935 | 1.0 | 0.0 | — | [0.2165, 0.7872] |
| `paradigm_ceiling` | external_worldview:empirical_baseline | 5.4 | **5.6622** | 5.6622 | 1.0 | 0.0 | — | [3.3301, 8.3259] |
| `paradigm_jump_hazard` | external_worldview:empirical_baseline | 0.045 | **0.0536** | 0.0536 | 1.0 | 0.0 | — | [0.0116, 0.1062] |
| `credit_crunch_sensitivity` | external_worldview:empirical_baseline | 1.05 | **1.0655** | 1.0655 | 1.0 | 0.0 | — | [0.6765, 1.481] |
| `taiwan_base_hazard` | external_worldview:empirical_baseline | 0.02 | **0.021** | 0.021 | 1.0 | 0.0 | — | [0.0081, 0.035] |
| `espionage_leak_rate` | external_worldview:empirical_baseline | 0.085 | **0.0896** | 0.0896 | 1.0 | 0.0 | — | [0.0371, 0.149] |
| `cyber_offense_asymmetry` | external_worldview:empirical_baseline | 1.1 | **1.11** | 1.11 | 1.0 | 0.0 | — | [0.8369, 1.412] |
| `safety_defense_scaling` | external_worldview:empirical_baseline | 0.96 | **0.9695** | 0.9695 | 1.0 | 0.0 | — | [0.5985, 1.349] |

## Stage 1B: In-Model Parameter Sensitivity Check (Train 2022–2024 → Score 2025–2026)
- **90% Coverage:** `89.1%` | **Mean CRPS Skill vs OLS Drift:** `+0.005` | **Series Beating OLS:** `5/8`
| Series | Q4 2026 Actual | Holdout Median | Holdout 90% CI | Cov | CRPS Skill |
|---|---:|---:|---:|---:|---:|
| `capex_annual` | 800.0 | 876.316 | [753.184, 966.612] | 88% | +0.635 |
| `gw_energized` | 105.0 | 106.677 | [89.913, 131.165] | 100% | -0.946 |
| `ai_revenue_annual` | 245.0 | 214.76 | [158.108, 286.588] | 50% | +0.204 |
| `log_token_price` | 0.0 | 0.01 | [-0.199, 0.222] | 100% | +0.065 |
| `us_code_math` | 2.35 | 2.496 | [1.964, 3.056] | 100% | -1.087 |
| `hbm_adequacy` | 0.76 | 0.757 | [0.715, 0.801] | 100% | -0.139 |
| `us_open_gap` | 0.4 | 0.353 | [0.243, 0.493] | 75% | +0.793 |
| `displacement_rate` | 0.035 | 0.037 | [0.02, 0.062] | 100% | +0.514 |

---

## Stage 2: 7-Agent IPPO Self-Play & Approximate Best-Response Stability Check
- Seed `203611` (`empirical_balanced`): entropy=`0.866`, KL=`0.00076`, BR-Gain=`0.1893` (`0.051σ` shift-invariant / `0.9%` norm, gate=`PASS`)
- Seed `203712` (`hubristic_fomo_race`): entropy=`0.8353`, KL=`0.00058`, BR-Gain=`0.1652` (`0.047σ` shift-invariant / `0.73%` norm, gate=`PASS`)
- Seed `203813` (`precautionary_safety`): entropy=`0.9439`, KL=`0.00083`, BR-Gain=`0.2342` (`0.058σ` shift-invariant / `0.97%` norm, gate=`PASS`)
- Seed `203914` (`geopolitical_hardline`): entropy=`0.8288`, KL=`0.00058`, BR-Gain=`0.1488` (`0.039σ` shift-invariant / `0.65%` norm, gate=`PASS`)
- Seed `204015` (`frugal_roi_disciplined`): entropy=`0.875`, KL=`0.00068`, BR-Gain=`0.1734` (`0.05σ` shift-invariant / `0.91%` norm, gate=`PASS`)
- **Stage 1→2 Policy Continuity Diagnostic (MARL rolled on 2022–2026):** `4/7` Q4 2026 targets inside MARL 90% band (capex P50=`$92.218B`, rev P50=`$84.036B`, GW P50=`97.226`)

---

## 3-Year Horizon (Q4 2026 → Q4 2029)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 0.01% (±15% cutoff band: `[0.0, 0.06, 2.27]%`) | **Cognitive AGI:** 0.0% | **Broad AGI Deployed:** 0.0% (±15% band: `[0.0, 0.0, 0.0]%`, Lag Gap: 0.0%) | **Taiwan Rupture:** 6.2%
- **Energized GW (P10/P50/P90):** `[165.8, 186.9, 209.8]` (Spread: `44.0 GW`) | **K-Gini (P10/P50/P90):** `[0.168, 0.175, 0.183]` | **Rollover Cliff Ever Active:** `5.3%` | **Catastrophic Direct:** `0.003%`

### BIC-GMM Regime Discovery (K=9, BIC=883023.6 | Discrete Attractors: 6.2% vs Continuous Bulk: 93.8%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_3`) | **16.53%** | 2.779 | $549.933B | 186.751 | 43.5% | 0.1% | 0.175 | 0.658 |
| 2 | `continuous_bulk` | **Unregulated Racing Regime** (`G_5`) | **14.25%** | 2.909 | $576.386B | 188.25 | 41.5% | 0.1% | 0.175 | 0.657 |
| 3 | `continuous_bulk` | **US Frontier Lead** (`G_9`) | **14.08%** | 2.996 | $595.898B | 189.073 | 40.4% | 0.1% | 0.176 | 0.736 |
| 4 | `continuous_bulk` | **High-ROI Post-Normalization Expansion** (`G_7`) | **14.00%** | 3.108 | $617.575B | 189.72 | 38.3% | 0.1% | 0.176 | 0.706 |
| 5 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Bipolar US–China Parity + Open-Weight Commoditization** (`G_2`) | **12.66%** | 2.575 | $501.506B | 184.755 | 47.4% | 0.4% | 0.174 | 0.553 |
| 6 | `continuous_bulk` | **Bipolar US–China Parity + Open-Weight Commoditization** (`G_8`) | **9.65%** | 2.806 | $557.593B | 185.951 | 44.8% | 0.2% | 0.175 | 0.557 |
| 7 | `continuous_bulk` | **High-ROI Post-Normalization Expansion + Accelerated Frontier Scaling + US Frontier Lead** (`G_1`) | **9.62%** | 3.251 | $649.219B | 191.222 | 35.8% | 0.1% | 0.177 | 0.779 |
| 8 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Unregulated Racing Regime** (`G_6`) | **6.20%** | 2.875 | $479.135B | 177.723 | 50.7% | 22.9% | 0.173 | 0.658 |
| 9 | `continuous_bulk` | **High-ROI Post-Normalization Expansion + Accelerated Frontier Scaling + US Frontier Lead** (`G_4`) | **3.00%** | 3.52 | $701.89B | 193.87 | 32.8% | 0.0% | 0.177 | 0.83 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=57.47%): When No single narrow parameter box isolates this regime -> regime density 57.5% (1.00x lift, 100.0% coverage)
- **`taiwan_silicon_stagflation`** (base=5.99%): When taiwan_base_hazard >= 0.017 -> regime density 6.9% (1.14x lift, 75.5% coverage)
- **`al5_rsi_breakout`** (base=0.01%): Regime too rare or universal for non-trivial PRIM box
- **`broad_agi_deployed`** (base=0.0%): Regime too rare or universal for non-trivial PRIM box
- **`normal_tech_plateau`** (base=33.99%): When algo_efficiency_rate <= 2.437 AND rlvr_to_rd_generalization <= 0.397 -> regime density 66.6% (1.96x lift, 51.8% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.004 [-0.002, +0.013] | +0.05% | +0.00% | -0.003 (noise) | +0.00% (noise) | $-1.3B |
| **do(Allied Fab & Grid Subsidy)** | +0.001 [-0.011, +0.012] | -0.05% | +0.02% | -0.000 (noise) | +0.00% (noise) | $+5.7B |
| **do(Compute Licensing Cap)** | -0.131 [-0.144, -0.117] | +0.00% | +0.00% | +0.013 | +0.00% (noise) | $-43.6B |
| **do(Mandatory Safety Eval Gate)** | -0.069 [-0.083, -0.056] | -0.20% | +0.00% | +0.124 | +0.00% (noise) | $-14.8B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.18%, `scaling_maximalist`=20.55%, `normal_tech_skeptic`=12.25%, `fast_takeoff`=12.97%, `geopolitical_decoupling`=16.68%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_us_china_gap`, `mean_gw_energized`, `broad_agi_pct`, `capex_drawdown_35_pct`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_us_ai_rd`, `rsi_activated_pct`, `taiwan_ruptured_pct`

### Au & Beck Rare-Event Tails (Exact Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.025%** | [0.020, 0.032] | 5 |
| `unipolar_asi_escape` | **0.000%** | [0.000, 0.000] | 5 |
| `systemic_credit_collapse` | **0.301%** | [0.248, 0.366] | 4 |
| `taiwan_kinetic_rupture` | **6.685%** | [5.974, 7.480] | 2 |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=2.927, std=0.2698, param_var_share=78.6%): `rlvr_to_rd_generalization` (S_T=0.7363 [0.6566, 0.8217]), `algo_efficiency_rate` (S_T=0.1862 [0.159, 0.2145]), `paradigm_ceiling` (S_T=0.0851 [0.0656, 0.1068])
- **ai_revenue_usd_b** (mean=575.4004, std=53.461, param_var_share=61.0%): `enterprise_overhead_mult` (S_T=0.3944 [0.3476, 0.4493]), `algo_efficiency_rate` (S_T=0.34 [0.2954, 0.3902]), `price_erosion_elasticity` (S_T=0.1732 [0.1502, 0.1984])
- **us_china_gap** (mean=0.6719, std=0.0691, param_var_share=27.6%): `paradigm_ceiling` (S_T=0.3914 [0.3207, 0.4608]), `algo_efficiency_rate` (S_T=0.2364 [0.2024, 0.2744]), `rlvr_to_rd_generalization` (S_T=0.0699 [0.0595, 0.0812])
- **gw_energized** (mean=187.4839, std=9.0912, param_var_share=29.4%): `grid_fab_lead_friction` (S_T=0.7968 [0.7238, 0.8701]), `enterprise_overhead_mult` (S_T=0.001 [0.0008, 0.0012]), `taiwan_base_hazard` (S_T=0.001 [0.0007, 0.0012])
- **max_capex_drawdown** (mean=0.4207, std=0.0309, param_var_share=7.1%): `enterprise_overhead_mult` (S_T=0.0826 [0.0708, 0.0963]), `algo_efficiency_rate` (S_T=0.0555 [0.0471, 0.0654]), `price_erosion_elasticity` (S_T=0.0179 [0.0148, 0.0216])
- **alignment_assurance** (mean=0.8195, std=0.051, param_var_share=43.7%): `safety_defense_scaling` (S_T=0.8048 [0.7195, 0.9011]), `algo_efficiency_rate` (S_T=0.0158 [0.0133, 0.0187]), `paradigm_ceiling` (S_T=0.009 [0.007, 0.0113])
- **taiwan_rupture_prob** (mean=0.0634, std=0.0637, param_var_share=6.8%): `taiwan_base_hazard` (S_T=0.1991 [0.1528, 0.25]), `safety_defense_scaling` (S_T=0.0019 [0.0, 0.005]), `enterprise_overhead_mult` (S_T=0.0009 [0.0, 0.003])
- **broad_agi_prob** (mean=0.0, std=0.0, param_var_share=0.0%): N/A (near-zero variance)

---

## 5-Year Horizon (Q4 2026 → Q4 2031)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 3.25% (±15% cutoff band: `[0.64, 4.5, 25.82]%`) | **Cognitive AGI:** 2.86% | **Broad AGI Deployed:** 0.02% (±15% band: `[0.0, 0.02, 4.25]%`, Lag Gap: 2.84%) | **Taiwan Rupture:** 10.46%
- **Energized GW (P10/P50/P90):** `[209.7, 242.2, 276.8]` (Spread: `67.1 GW`) | **K-Gini (P10/P50/P90):** `[0.189, 0.202, 0.215]` | **Rollover Cliff Ever Active:** `5.35%` | **Catastrophic Direct:** `0.015%`

### BIC-GMM Regime Discovery (K=9, BIC=911517.2 | Discrete Attractors: 13.45% vs Continuous Bulk: 86.55%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **High-ROI Post-Normalization Expansion** (`G_5`) | **19.23%** | 3.618 | $1008.465B | 244.533 | 40.4% | 0.0% | 0.204 | 0.587 |
| 2 | `continuous_bulk` | **Bipolar US–China Parity** (`G_1`) | **17.25%** | 3.18 | $870.075B | 243.174 | 44.1% | 0.1% | 0.201 | 0.5 |
| 3 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_9`) | **13.94%** | 3.422 | $966.943B | 249.042 | 36.4% | 0.0% | 0.203 | 0.548 |
| 4 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_7`) | **12.71%** | 3.36 | $914.586B | 238.205 | 48.1% | 0.1% | 0.203 | 0.55 |
| 5 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Bipolar US–China Parity + Open-Weight Commoditization** (`G_8`) | **11.73%** | 2.93 | $775.407B | 241.112 | 46.9% | 0.1% | 0.2 | 0.426 |
| 6 | `continuous_bulk` | **High-ROI Post-Normalization Expansion + Accelerated Frontier Scaling + US Frontier Lead** (`G_3`) | **11.68%** | 3.87 | $1091.552B | 248.345 | 35.6% | 0.0% | 0.206 | 0.638 |
| 7 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Broadly Absorbed Labor Transition** (`G_2`) | **6.70%** | 3.182 | $720.561B | 230.14 | 50.0% | 16.2% | 0.195 | 0.508 |
| 8 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Accelerated Frontier Scaling** (`G_4`) | **3.77%** | 3.776 | $875.571B | 233.487 | 43.6% | 15.0% | 0.197 | 0.622 |
| 9 | `discrete_attractor` | **High-ROI Post-Normalization Expansion + AL5 RSI / Frontier Breakout + Closed-Weight Oligopoly Moat** (`G_6`) | **2.98%** | 4.852 | $1165.231B | 248.259 | 35.9% | 0.0% | 0.208 | 0.751 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=58.14%): When No single narrow parameter box isolates this regime -> regime density 58.1% (1.00x lift, 100.0% coverage)
- **`taiwan_silicon_stagflation`** (base=10.5%): When taiwan_base_hazard >= 0.017 -> regime density 12.3% (1.18x lift, 77.5% coverage)
- **`al5_rsi_breakout`** (base=3.22%): When algo_efficiency_rate >= 2.060 AND rlvr_to_rd_generalization >= 0.685 AND paradigm_ceiling >= 4.520 -> regime density 27.5% (8.55x lift, 59.8% coverage)
- **`broad_agi_deployed`** (base=0.01%): Regime too rare or universal for non-trivial PRIM box
- **`normal_tech_plateau`** (base=30.54%): When algo_efficiency_rate <= 2.388 AND rlvr_to_rd_generalization <= 0.339 -> regime density 75.3% (2.47x lift, 39.5% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.009 [+0.003, +0.015] | +0.17% | +0.59% | -0.002 | +0.02% | $-5.7B |
| **do(Allied Fab & Grid Subsidy)** | -0.002 [-0.007, +0.003] | +0.05% | -0.22% | +0.002 (noise) | -0.02% | $+2.1B |
| **do(Compute Licensing Cap)** | -0.087 [-0.098, -0.075] | +0.02% | -3.30% | +0.015 | -0.02% | $-110.5B |
| **do(Mandatory Safety Eval Gate)** | -0.068 [-0.075, -0.061] | +0.12% | -0.88% | +0.077 | -0.02% | $-26.1B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.72%, `scaling_maximalist`=21.18%, `normal_tech_skeptic`=12.05%, `fast_takeoff`=13.39%, `geopolitical_decoupling`=17.14%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_gw_energized`, `capex_drawdown_35_pct`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_us_ai_rd`, `mean_us_china_gap`, `rsi_activated_pct`, `broad_agi_pct`, `taiwan_ruptured_pct`

### Au & Beck Rare-Event Tails (Exact Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.005%** | [0.004, 0.008] | 5 |
| `unipolar_asi_escape` | **0.000%** | [0.000, 0.000] | 5 |
| `systemic_credit_collapse` | **0.291%** | [0.239, 0.354] | 4 |
| `taiwan_kinetic_rupture` | **10.280%** | [9.398, 11.245] | 2 |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=3.4407, std=0.4164, param_var_share=83.6%): `rlvr_to_rd_generalization` (S_T=0.6865 [0.6133, 0.765]), `algo_efficiency_rate` (S_T=0.2047 [0.1741, 0.2427]), `paradigm_ceiling` (S_T=0.1621 [0.1302, 0.1954])
- **ai_revenue_usd_b** (mean=930.4045, std=119.1495, param_var_share=66.6%): `algo_efficiency_rate` (S_T=0.3709 [0.3211, 0.4265]), `enterprise_overhead_mult` (S_T=0.2424 [0.2134, 0.2787]), `paradigm_ceiling` (S_T=0.1591 [0.1305, 0.1898])
- **us_china_gap** (mean=0.5479, std=0.0772, param_var_share=42.0%): `paradigm_ceiling` (S_T=0.5431 [0.4543, 0.6314]), `algo_efficiency_rate` (S_T=0.1645 [0.1315, 0.2058]), `enterprise_overhead_mult` (S_T=0.1199 [0.0992, 0.1419])
- **gw_energized** (mean=243.2753, std=14.6045, param_var_share=32.3%): `grid_fab_lead_friction` (S_T=0.7993 [0.726, 0.8756]), `taiwan_base_hazard` (S_T=0.0014 [0.0011, 0.0018]), `labor_displacement_elasticity` (S_T=0.0013 [0.0011, 0.0016])
- **max_capex_drawdown** (mean=0.4223, std=0.0312, param_var_share=7.5%): `enterprise_overhead_mult` (S_T=0.0951 [0.0819, 0.1096]), `algo_efficiency_rate` (S_T=0.068 [0.0554, 0.0813]), `price_erosion_elasticity` (S_T=0.0201 [0.0167, 0.0241])
- **alignment_assurance** (mean=0.8805, std=0.0552, param_var_share=43.3%): `safety_defense_scaling` (S_T=0.884 [0.801, 0.9734]), `algo_efficiency_rate` (S_T=0.0256 [0.0189, 0.0337]), `paradigm_ceiling` (S_T=0.0187 [0.0145, 0.0234])
- **taiwan_rupture_prob** (mean=0.1081, std=0.0813, param_var_share=6.9%): `taiwan_base_hazard` (S_T=0.3228 [0.2503, 0.399]), `espionage_leak_rate` (S_T=0.0023 [0.0006, 0.005]), `labor_displacement_elasticity` (S_T=0.0017 [0.0, 0.0039])
- **broad_agi_prob** (mean=0.0001, std=0.002, param_var_share=6.2%): N/A (near-zero variance)

---

## 10-Year Horizon (Q4 2026 → Q4 2036)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 45.41% (±15% cutoff band: `[23.68, 47.24, 78.87]%`) | **Cognitive AGI:** 67.48% | **Broad AGI Deployed:** 64.13% (±15% band: `[21.37, 64.11, 93.45]%`, Lag Gap: 3.35%) | **Taiwan Rupture:** 20.69%
- **Energized GW (P10/P50/P90):** `[274.7, 330.3, 392.8]` (Spread: `118.1 GW`) | **K-Gini (P10/P50/P90):** `[0.256, 0.283, 0.306]` | **Rollover Cliff Ever Active:** `5.7%` | **Catastrophic Direct:** `0.49%`

### BIC-GMM Regime Discovery (K=9, BIC=863174.8 | Discrete Attractors: 27.69% vs Continuous Bulk: 72.31%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **High Alignment Assurance** (`G_4`) | **15.95%** | 3.99 | $1738.317B | 329.99 | 43.9% | 0.0% | 0.282 | 0.431 |
| 2 | `continuous_bulk` | **Broad Deployed AGI Transition + High Alignment Assurance + Open-Weight Commoditization** (`G_1`) | **15.83%** | 4.074 | $1879.768B | 340.954 | 41.0% | 0.0% | 0.284 | 0.448 |
| 3 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Bipolar US–China Parity + Open-Weight Commoditization** (`G_9`) | **14.23%** | 3.537 | $1537.186B | 329.41 | 43.8% | 0.0% | 0.274 | 0.355 |
| 4 | `continuous_bulk` | **Broad Deployed AGI Transition + Eroded Alignment Margin** (`G_3`) | **13.89%** | 4.9 | $1944.271B | 339.188 | 41.7% | 0.0% | 0.289 | 0.496 |
| 5 | `continuous_bulk` | **High-ROI Post-Normalization Expansion + Broad Deployed AGI Transition + Eroded Alignment Margin** (`G_8`) | **12.41%** | 5.331 | $2115.674B | 342.652 | 39.6% | 0.0% | 0.295 | 0.569 |
| 6 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Architectural Scaling Plateau (Normal Tech) + Broadly Absorbed Labor Transition** (`G_6`) | **11.34%** | 3.827 | $1555.95B | 312.801 | 45.7% | 6.2% | 0.262 | 0.428 |
| 7 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Broad Deployed AGI Transition + Closed-Weight Oligopoly Moat** (`G_7`) | **8.42%** | 5.362 | $1938.733B | 320.515 | 43.6% | 5.7% | 0.273 | 0.575 |
| 8 | `discrete_attractor` | **High-ROI Post-Normalization Expansion + Broad Deployed AGI Transition + US Frontier Lead** (`G_5`) | **6.18%** | 6.534 | $2491.414B | 349.917 | 37.6% | 0.0% | 0.306 | 0.669 |
| 9 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + AL5 RSI / Frontier Breakout** (`G_2`) | **1.74%** | 5.037 | $1484.385B | 294.312 | 52.9% | 5.8% | 0.274 | 0.495 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=57.92%): When No single narrow parameter box isolates this regime -> regime density 57.9% (1.00x lift, 100.0% coverage)
- **`taiwan_silicon_stagflation`** (base=20.16%): When taiwan_base_hazard >= 0.018 -> regime density 23.9% (1.18x lift, 71.8% coverage)
- **`al5_rsi_breakout`** (base=45.84%): When algo_efficiency_rate >= 1.889 AND rlvr_to_rd_generalization >= 0.442 AND paradigm_ceiling >= 4.867 -> regime density 87.7% (1.91x lift, 64.9% coverage)
- **`broad_agi_deployed`** (base=64.45%): When algo_efficiency_rate >= 1.896 AND paradigm_ceiling >= 4.626 -> regime density 87.4% (1.36x lift, 82.3% coverage)
- **`normal_tech_plateau`** (base=15.89%): When rlvr_to_rd_generalization <= 0.444 AND paradigm_ceiling <= 4.273 AND paradigm_jump_hazard <= 0.087 -> regime density 74.8% (4.71x lift, 33.2% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | -0.001 [-0.008, +0.006] | -0.07% | -0.61% | +0.004 (noise) | +0.02% (noise) | $+8.6B |
| **do(Allied Fab & Grid Subsidy)** | +0.001 [-0.000, +0.003] | -0.02% | -1.12% | -0.002 (noise) | +0.00% (noise) | $-1.6B |
| **do(Compute Licensing Cap)** | -0.057 [-0.061, -0.052] | -0.10% | -24.17% | +0.045 | -0.54% | $-246.3B |
| **do(Mandatory Safety Eval Gate)** | -0.047 [-0.058, -0.037] | +0.05% | +1.00% | +0.076 | -0.54% | $-1.2B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.36%, `scaling_maximalist`=21.29%, `normal_tech_skeptic`=11.82%, `fast_takeoff`=13.41%, `geopolitical_decoupling`=17.56%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_gw_energized`, `capex_drawdown_35_pct`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_ai_revenue_usd_b`, `mean_us_ai_rd`, `mean_us_china_gap`, `rsi_activated_pct`, `broad_agi_pct`, `taiwan_ruptured_pct`, `mean_alignment`

### Au & Beck Rare-Event Tails (Exact Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.533%** | [0.447, 0.635] | 4 |
| `unipolar_asi_escape` | **0.283%** | [0.236, 0.339] | 4 |
| `systemic_credit_collapse` | **1.032%** | [0.867, 1.228] | 3 |
| `taiwan_kinetic_rupture` | **21.050%** | [19.824, 22.352] | 1 |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=4.4885, std=0.8442, param_var_share=87.0%): `rlvr_to_rd_generalization` (S_T=0.5685 [0.496, 0.6524]), `paradigm_ceiling` (S_T=0.3189 [0.2624, 0.3867]), `algo_efficiency_rate` (S_T=0.1166 [0.0956, 0.1385])
- **ai_revenue_usd_b** (mean=1838.091, std=243.1418, param_var_share=64.5%): `paradigm_ceiling` (S_T=0.5168 [0.4259, 0.6217]), `algo_efficiency_rate` (S_T=0.2476 [0.2053, 0.2917]), `rlvr_to_rd_generalization` (S_T=0.177 [0.1434, 0.222])
- **us_china_gap** (mean=0.4755, std=0.0986, param_var_share=48.0%): `paradigm_ceiling` (S_T=0.4954 [0.4036, 0.6028]), `rlvr_to_rd_generalization` (S_T=0.3081 [0.248, 0.3742]), `enterprise_overhead_mult` (S_T=0.0977 [0.0803, 0.1168])
- **gw_energized** (mean=332.9972, std=25.896, param_var_share=31.8%): `grid_fab_lead_friction` (S_T=0.8079 [0.7294, 0.8838]), `enterprise_overhead_mult` (S_T=0.0239 [0.0202, 0.0282]), `algo_efficiency_rate` (S_T=0.0141 [0.0116, 0.017])
- **max_capex_drawdown** (mean=0.4234, std=0.0318, param_var_share=7.5%): `enterprise_overhead_mult` (S_T=0.108 [0.0881, 0.1292]), `algo_efficiency_rate` (S_T=0.0773 [0.0559, 0.1091]), `safety_defense_scaling` (S_T=0.053 [0.0157, 0.1192])
- **alignment_assurance** (mean=0.8521, std=0.0987, param_var_share=60.7%): `rlvr_to_rd_generalization` (S_T=0.4344 [0.3711, 0.5188]), `safety_defense_scaling` (S_T=0.2734 [0.2328, 0.3205]), `paradigm_ceiling` (S_T=0.2137 [0.1643, 0.268])
- **taiwan_rupture_prob** (mean=0.2089, std=0.1197, param_var_share=8.7%): `taiwan_base_hazard` (S_T=0.3528 [0.298, 0.4126]), `safety_defense_scaling` (S_T=0.0072 [0.0048, 0.0098]), `cyber_offense_asymmetry` (S_T=0.0053 [0.0033, 0.0077])
- **broad_agi_prob** (mean=0.6504, std=0.3649, param_var_share=58.5%): `paradigm_ceiling` (S_T=0.6155 [0.5341, 0.6977]), `algo_efficiency_rate` (S_T=0.295 [0.2408, 0.3538]), `rlvr_to_rd_generalization` (S_T=0.1191 [0.0891, 0.1492])
