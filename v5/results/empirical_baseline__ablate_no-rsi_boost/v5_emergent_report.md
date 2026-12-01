# AI Race `v5.7` GPU Sweep — Prior-Conditioned Scenario & Policy Report
**Preset:** `full` | **Worldview:** `empirical_baseline` | **Backend:** `gpu` | **Wall Time:** `414.26s`

> **Epistemic Scope Disclosure:** Six historical parameters are fitted via quarterly SMC against `v5/data/historical_2022_2026.csv`; the remaining eight long-horizon parameters (`paradigm_ceiling`, `rlvr_to_rd_generalization`, `taiwan_base_hazard`, etc.) are **unfitted external priors**. Accordingly, 10-year RSI, Broad AGI, and Catastrophe rates are **prior-conditioned scenario projections** (with `+/-15%` cutoff sensitivity bands reported below), Stage 1B is an **in-model parameter sensitivity check** (not untouched out-of-sample), Stage 2 checks **approximate IPPO best-response stability** (not guaranteed Nash equilibrium), and Stage 3B is a **2-Stage Paired-CRN Strategic Fork Tree** (not Monte Carlo Tree Search).

> **Ablation run:** disabled switches = `['rsi_boost']`, heuristic agents = `False`, policies = `full-model policies (fixed-policy ablation)`. Compare against the full-model run with `scripts/compare_ablations.py`.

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
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 0.02% (±15% cutoff band: `[0.0, 0.04, 1.81]%`) | **Cognitive AGI:** 0.0% | **Broad AGI Deployed:** 0.0% (±15% band: `[0.0, 0.0, 0.0]%`, Lag Gap: 0.0%) | **Taiwan Rupture:** 6.13%
- **Energized GW (P10/P50/P90):** `[166.3, 191.3, 217.7]` (Spread: `51.4 GW`) | **K-Gini (P10/P50/P90):** `[0.169, 0.178, 0.186]` | **Rollover Cliff Ever Active:** `78.77%` | **Catastrophic Direct:** `0.003%`

### BIC-GMM Regime Discovery (K=9, BIC=1032274.0 | Discrete Attractors: 6.13% vs Continuous Bulk: 93.87%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **US Frontier Lead** (`G_1`) | **17.97%** | 2.931 | $1035.482B | 194.509 | 16.4% | 5.1% | 0.179 | 0.791 |
| 2 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_4`) | **15.22%** | 2.762 | $987.809B | 193.135 | 11.7% | 0.7% | 0.178 | 0.687 |
| 3 | `continuous_bulk` | **Bipolar US–China Parity + Open-Weight Commoditization** (`G_6`) | **14.07%** | 2.605 | $948.882B | 190.439 | 11.3% | 0.6% | 0.177 | 0.617 |
| 4 | `continuous_bulk` | **Accelerated Frontier Scaling + US Frontier Lead + Closed-Weight Oligopoly Moat** (`G_9`) | **13.35%** | 3.128 | $1084.997B | 198.071 | 16.4% | 5.2% | 0.18 | 0.77 |
| 5 | `continuous_bulk` | **Multilateral Compute Governance + Populist Backlash & Regulatory Drag + Bipolar US–China Parity** (`G_8`) | **12.15%** | 2.838 | $1014.711B | 191.715 | 18.0% | 6.3% | 0.178 | 0.625 |
| 6 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_2`) | **9.83%** | 2.693 | $973.563B | 190.155 | 23.6% | 10.7% | 0.177 | 0.665 |
| 7 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Bipolar US–China Parity + Open-Weight Commoditization** (`G_3`) | **9.52%** | 2.44 | $875.31B | 186.51 | 20.5% | 5.8% | 0.174 | 0.566 |
| 8 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Transformer/Interconnect Grid Bottleneck** (`G_5`) | **6.13%** | 2.76 | $856.001B | 176.325 | 36.6% | 25.2% | 0.175 | 0.687 |
| 9 | `continuous_bulk` | **Accelerated Frontier Scaling + US Frontier Lead + Closed-Weight Oligopoly Moat** (`G_7`) | **1.75%** | 3.46 | $1156.271B | 203.366 | 17.6% | 6.9% | 0.182 | 0.951 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=45.08%): When No single narrow parameter box isolates this regime -> regime density 45.1% (1.00x lift, 100.0% coverage)
- **`taiwan_silicon_stagflation`** (base=5.92%): When taiwan_base_hazard >= 0.017 -> regime density 6.8% (1.15x lift, 75.6% coverage)
- **`al5_rsi_breakout`** (base=0.01%): When No single narrow parameter box isolates this regime -> regime density 0.0% (1.00x lift, 100.0% coverage)
- **`broad_agi_deployed`** (base=0.0%): Regime too rare or universal for non-trivial PRIM box
- **`normal_tech_plateau`** (base=47.12%): When rlvr_to_rd_generalization <= 0.497 -> regime density 63.6% (1.35x lift, 69.4% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.020 [+0.018, +0.023] | +0.20% | +0.00% | +0.001 (noise) | +0.00% (noise) | $-0.0B |
| **do(Allied Fab & Grid Subsidy)** | +0.005 [+0.003, +0.006] | +0.00% | +0.00% | -0.001 (noise) | +0.00% (noise) | $+36.9B |
| **do(Compute Licensing Cap)** | -0.154 [-0.156, -0.152] | +0.00% | +0.00% | +0.019 | +0.00% (noise) | $-24.1B |
| **do(Mandatory Safety Eval Gate)** | -0.071 [-0.073, -0.069] | -0.02% | +0.00% | +0.162 | +0.00% (noise) | $+8.7B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.18%, `scaling_maximalist`=20.55%, `normal_tech_skeptic`=12.25%, `fast_takeoff`=12.97%, `geopolitical_decoupling`=16.68%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_us_ai_rd`, `mean_us_china_gap`, `mean_gw_energized`, `broad_agi_pct`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `rsi_activated_pct`, `taiwan_ruptured_pct`, `capex_drawdown_35_pct`

### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.025%** | [0.020, 0.033] | 5 |
| `unipolar_asi_escape` | **0.000%** | [0.000, 0.000] | 5 |
| `systemic_credit_collapse` | **4.700%** | [4.181, 5.284] | 2 |
| `taiwan_kinetic_rupture` | **6.390%** | [5.699, 7.164] | 2 |

**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):

| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |
|---|---:|---:|---:|---|
| `catastrophic_alignment_or_bio` | 0.025 | 0.003 [0.000, 0.007] | 5.68 | DISAGREE |
| `taiwan_kinetic_rupture` | 6.390 | 6.130 [5.946, 6.314] | 0.67 | AGREE |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=2.7996, std=0.25, param_var_share=37.1%): `rlvr_to_rd_generalization` (S_T=0.6919 [0.623, 0.771]), `algo_efficiency_rate` (S_T=0.1176 [0.1012, 0.137]), `paradigm_ceiling` (S_T=0.0577 [0.0439, 0.072])
- **ai_revenue_usd_b** (mean=989.8072, std=94.2936, param_var_share=36.3%): `algo_efficiency_rate` (S_T=0.507 [0.4469, 0.5761]), `grid_fab_lead_friction` (S_T=0.1999 [0.1744, 0.2281]), `enterprise_overhead_mult` (S_T=0.0996 [0.0845, 0.1169])
- **us_china_gap** (mean=0.6901, std=0.0701, param_var_share=20.6%): `paradigm_ceiling` (S_T=0.2684 [0.2198, 0.3191]), `algo_efficiency_rate` (S_T=0.1648 [0.1394, 0.1966]), `enterprise_overhead_mult` (S_T=0.0963 [0.0809, 0.1133])
- **gw_energized** (mean=191.197, std=9.6787, param_var_share=23.3%): `grid_fab_lead_friction` (S_T=0.7538 [0.6705, 0.8401]), `credit_crunch_sensitivity` (S_T=0.0182 [0.0156, 0.0212]), `capex_saturation_level` (S_T=0.0052 [0.0044, 0.0063])
- **max_capex_drawdown** (mean=0.1849, std=0.0463, param_var_share=12.8%): `credit_crunch_sensitivity` (S_T=0.2955 [0.2525, 0.3421]), `capex_saturation_level` (S_T=0.238 [0.2052, 0.2761]), `ai_rev_level` (S_T=0.1191 [0.0957, 0.1446])
- **alignment_assurance** (mean=0.7744, std=0.051, param_var_share=59.1%): `safety_defense_scaling` (S_T=0.9439 [0.8584, 1.0]), `algo_efficiency_rate` (S_T=0.0157 [0.0135, 0.0181]), `paradigm_ceiling` (S_T=0.0079 [0.0062, 0.0099])
- **taiwan_rupture_prob** (mean=0.0638, std=0.064, param_var_share=6.9%): `taiwan_base_hazard` (S_T=0.2021 [0.157, 0.2525]), `espionage_leak_rate` (S_T=0.0009 [0.0, 0.0029]), `cyber_offense_asymmetry` (S_T=0.0009 [0.0, 0.003])
- **broad_agi_prob** (mean=0.0, std=0.0, param_var_share=0.0%): N/A (near-zero variance)

---

## 5-Year Horizon (Q4 2026 → Q4 2031)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 1.38% (±15% cutoff band: `[0.13, 1.87, 15.13]%`) | **Cognitive AGI:** 0.44% | **Broad AGI Deployed:** 0.0% (±15% band: `[0.0, 0.0, 0.99]%`, Lag Gap: 0.44%) | **Taiwan Rupture:** 10.24%
- **Energized GW (P10/P50/P90):** `[211.8, 250.4, 292.5]` (Spread: `80.8 GW`) | **K-Gini (P10/P50/P90):** `[0.191, 0.206, 0.221]` | **Rollover Cliff Ever Active:** `98.6%` | **Catastrophic Direct:** `0.014%`

### BIC-GMM Regime Discovery (K=9, BIC=1078780.2 | Discrete Attractors: 22.09% vs Continuous Bulk: 77.91%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **Unregulated Racing Regime** (`G_5`) | **18.82%** | 3.234 | $2242.711B | 255.011 | 20.3% | 11.1% | 0.207 | 0.562 |
| 2 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_1`) | **18.79%** | 3.396 | $2348.691B | 255.726 | 20.0% | 11.1% | 0.209 | 0.585 |
| 3 | `continuous_bulk` | **Low-Friction Enterprise Diffusion + Unregulated Racing Regime** (`G_8`) | **16.51%** | 3.047 | $2120.338B | 252.747 | 21.1% | 11.0% | 0.205 | 0.514 |
| 4 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Bipolar US–China Parity + Open-Weight Commoditization** (`G_4`) | **11.96%** | 2.82 | $1911.162B | 245.94 | 22.9% | 10.8% | 0.203 | 0.426 |
| 5 | `continuous_bulk` | **Accelerated Frontier Scaling + US Frontier Lead + Closed-Weight Oligopoly Moat** (`G_6`) | **11.83%** | 3.657 | $2567.417B | 263.348 | 19.2% | 10.6% | 0.21 | 0.644 |
| 6 | `discrete_attractor` | **Multilateral Compute Governance + Populist Backlash & Regulatory Drag + Bipolar US–China Parity** (`G_9`) | **10.59%** | 3.106 | $2106.79B | 242.706 | 20.6% | 11.8% | 0.205 | 0.463 |
| 7 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Closed-Weight Oligopoly Moat** (`G_3`) | **5.55%** | 3.382 | $2009.391B | 239.76 | 34.6% | 19.9% | 0.201 | 0.626 |
| 8 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Architectural Scaling Plateau (Normal Tech)** (`G_2`) | **4.57%** | 2.973 | $1737.817B | 231.377 | 37.0% | 22.1% | 0.197 | 0.511 |
| 9 | `discrete_attractor` | **AL5 RSI / Frontier Breakout + Eroded Alignment Margin + US Frontier Lead** (`G_7`) | **1.38%** | 4.729 | $2727.144B | 260.104 | 19.7% | 10.4% | 0.212 | 0.729 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=44.21%): When algo_efficiency_rate <= 2.564 AND capex_saturation_level >= 883.575 -> regime density 46.4% (1.05x lift, 89.0% coverage)
- **`taiwan_silicon_stagflation`** (base=10.27%): When taiwan_base_hazard >= 0.017 -> regime density 12.1% (1.17x lift, 77.4% coverage)
- **`al5_rsi_breakout`** (base=1.5%): When algo_efficiency_rate >= 2.160 AND rlvr_to_rd_generalization >= 0.655 AND paradigm_ceiling >= 4.592 -> regime density 13.1% (8.75x lift, 62.0% coverage)
- **`broad_agi_deployed`** (base=0.0%): Regime too rare or universal for non-trivial PRIM box
- **`normal_tech_plateau`** (base=46.09%): When algo_efficiency_rate <= 2.577 AND rlvr_to_rd_generalization <= 0.459 -> regime density 70.2% (1.52x lift, 61.0% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.014 [+0.011, +0.016] | +0.24% | -0.05% | +0.000 (noise) | +0.00% (noise) | $+0.1B |
| **do(Allied Fab & Grid Subsidy)** | +0.006 [+0.004, +0.008] | -0.02% | +0.05% | -0.001 (noise) | +0.00% (noise) | $+120.5B |
| **do(Compute Licensing Cap)** | -0.130 [-0.131, -0.128] | -0.07% | -1.20% | +0.024 | -0.02% | $-31.3B |
| **do(Mandatory Safety Eval Gate)** | -0.065 [-0.069, -0.062] | -0.10% | -0.76% | +0.084 | -0.02% | $+29.2B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.72%, `scaling_maximalist`=21.18%, `normal_tech_skeptic`=12.05%, `fast_takeoff`=13.39%, `geopolitical_decoupling`=17.14%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_gw_energized`, `broad_agi_pct`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_us_ai_rd`, `mean_us_china_gap`, `rsi_activated_pct`, `taiwan_ruptured_pct`, `capex_drawdown_35_pct`

### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.022%** | [0.017, 0.029] | 5 |
| `unipolar_asi_escape` | **0.000%** | [0.000, 0.000] | 5 |
| `systemic_credit_collapse` | **5.300%** | [4.739, 5.928] | 2 |
| `taiwan_kinetic_rupture` | **10.150%** | [9.277, 11.105] | 2 |

**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):

| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |
|---|---:|---:|---:|---|
| `catastrophic_alignment_or_bio` | 0.022 | 0.014 [0.005, 0.023] | 1.5 | AGREE |
| `taiwan_kinetic_rupture` | 10.150 | 10.240 [10.008, 10.472] | -0.19 | AGREE |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=3.2303, std=0.355, param_var_share=52.5%): `rlvr_to_rd_generalization` (S_T=0.7004 [0.6203, 0.7878]), `algo_efficiency_rate` (S_T=0.1396 [0.118, 0.1647]), `paradigm_ceiling` (S_T=0.1182 [0.0941, 0.1441])
- **ai_revenue_usd_b** (mean=2200.2209, std=302.9817, param_var_share=49.7%): `algo_efficiency_rate` (S_T=0.62 [0.5578, 0.6963]), `grid_fab_lead_friction` (S_T=0.1966 [0.1719, 0.2236]), `enterprise_overhead_mult` (S_T=0.0829 [0.0706, 0.0961])
- **us_china_gap** (mean=0.5439, std=0.074, param_var_share=27.9%): `paradigm_ceiling` (S_T=0.4203 [0.3526, 0.4928]), `enterprise_overhead_mult` (S_T=0.238 [0.2052, 0.2762]), `algo_efficiency_rate` (S_T=0.0828 [0.0678, 0.1006])
- **gw_energized** (mean=252.0994, std=16.0464, param_var_share=26.4%): `grid_fab_lead_friction` (S_T=0.874 [0.7862, 0.9608]), `credit_crunch_sensitivity` (S_T=0.0061 [0.0051, 0.0072]), `capex_saturation_level` (S_T=0.005 [0.0041, 0.006])
- **max_capex_drawdown** (mean=0.2284, std=0.0411, param_var_share=12.1%): `capex_saturation_level` (S_T=0.3267 [0.2799, 0.3819]), `credit_crunch_sensitivity` (S_T=0.1854 [0.1547, 0.2228]), `algo_efficiency_rate` (S_T=0.1686 [0.1408, 0.2057])
- **alignment_assurance** (mean=0.8726, std=0.0628, param_var_share=57.0%): `safety_defense_scaling` (S_T=0.9374 [0.8507, 1.0]), `algo_efficiency_rate` (S_T=0.0239 [0.0187, 0.0302]), `paradigm_ceiling` (S_T=0.0168 [0.013, 0.0208])
- **taiwan_rupture_prob** (mean=0.1061, std=0.0802, param_var_share=6.8%): `taiwan_base_hazard` (S_T=0.2424 [0.1912, 0.2997]), `cyber_offense_asymmetry` (S_T=0.0041 [0.0012, 0.0075]), `espionage_leak_rate` (S_T=0.0018 [0.0, 0.0039])
- **broad_agi_prob** (mean=0.0, std=0.0, param_var_share=0.0%): N/A (near-zero variance)

---

## 10-Year Horizon (Q4 2026 → Q4 2036)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 21.71% (±15% cutoff band: `[6.87, 23.01, 57.12]%`) | **Cognitive AGI:** 27.51% | **Broad AGI Deployed:** 15.46% (±15% band: `[1.19, 15.45, 70.47]%`, Lag Gap: 12.05%) | **Taiwan Rupture:** 19.17%
- **Energized GW (P10/P50/P90):** `[360.1, 446.0, 543.6]` (Spread: `183.5 GW`) | **K-Gini (P10/P50/P90):** `[0.232, 0.257, 0.285]` | **Rollover Cliff Ever Active:** `99.12%` | **Catastrophic Direct:** `0.206%`

### BIC-GMM Regime Discovery (K=9, BIC=902939.3 | Discrete Attractors: 24.62% vs Continuous Bulk: 75.38%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **Multilateral Compute Governance + Populist Backlash & Regulatory Drag** (`G_1`) | **17.52%** | 3.753 | $6775.531B | 447.429 | 20.5% | 1.2% | 0.258 | 0.277 |
| 2 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Transformer/Interconnect Grid Bottleneck + Open-Weight Commoditization** (`G_4`) | **14.63%** | 3.404 | $5882.803B | 400.064 | 24.2% | 2.2% | 0.248 | 0.246 |
| 3 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Low-Friction Enterprise Diffusion + Bipolar US–China Parity** (`G_2`) | **13.85%** | 3.484 | $6780.92B | 484.719 | 20.8% | 1.1% | 0.255 | 0.24 |
| 4 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Unregulated Racing Regime** (`G_6`) | **13.21%** | 3.647 | $6229.689B | 412.715 | 29.5% | 8.8% | 0.245 | 0.316 |
| 5 | `continuous_bulk` | **Low-Friction Enterprise Diffusion + BTM Gas/SMR Grid Unlock + Unregulated Racing Regime** (`G_9`) | **11.40%** | 3.907 | $6794.089B | 498.235 | 20.2% | 0.9% | 0.264 | 0.309 |
| 6 | `continuous_bulk` | **Broad Deployed AGI Transition + BTM Gas/SMR Grid Unlock + Low-Friction Enterprise Diffusion** (`G_7`) | **9.68%** | 4.367 | $6797.642B | 495.386 | 19.3% | 0.8% | 0.27 | 0.346 |
| 7 | `continuous_bulk` | **AL5 RSI / Frontier Breakout + Populist Backlash & Regulatory Drag + Multilateral Compute Governance** (`G_5`) | **8.32%** | 4.566 | $6691.807B | 421.053 | 20.8% | 1.3% | 0.264 | 0.343 |
| 8 | `discrete_attractor` | **Broad Deployed AGI Transition + Eroded Alignment Margin + Closed-Weight Oligopoly Moat** (`G_3`) | **6.07%** | 5.307 | $6799.071B | 476.283 | 22.3% | 1.0% | 0.276 | 0.436 |
| 9 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Broad Deployed AGI Transition + Eroded Alignment Margin** (`G_8`) | **5.34%** | 4.66 | $6547.681B | 418.502 | 27.5% | 9.2% | 0.258 | 0.398 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=6.9%): When enterprise_overhead_mult >= 2.144 AND credit_crunch_sensitivity >= 1.014 AND espionage_leak_rate <= 0.139 -> regime density 9.1% (1.32x lift, 57.5% coverage)
- **`taiwan_silicon_stagflation`** (base=18.57%): When taiwan_base_hazard >= 0.018 -> regime density 21.9% (1.18x lift, 71.7% coverage)
- **`al5_rsi_breakout`** (base=21.8%): When algo_efficiency_rate >= 2.020 AND rlvr_to_rd_generalization >= 0.597 AND paradigm_ceiling >= 4.651 -> regime density 72.8% (3.34x lift, 49.4% coverage)
- **`broad_agi_deployed`** (base=15.48%): When algo_efficiency_rate >= 2.293 AND rlvr_to_rd_generalization >= 0.399 AND paradigm_ceiling >= 5.257 -> regime density 44.4% (2.87x lift, 36.2% coverage)
- **`normal_tech_plateau`** (base=36.73%): When algo_efficiency_rate <= 2.415 AND rlvr_to_rd_generalization <= 0.387 -> regime density 75.3% (2.05x lift, 45.9% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.006 [+0.005, +0.008] | +0.24% | -0.07% | +0.001 | +0.02% | $-2.9B |
| **do(Allied Fab & Grid Subsidy)** | +0.011 [+0.009, +0.013] | +0.10% | +0.54% | -0.001 | +0.00% (noise) | $+135.3B |
| **do(Compute Licensing Cap)** | -0.092 [-0.094, -0.089] | -0.17% | -14.72% | +0.018 | -0.15% | $-9.2B |
| **do(Mandatory Safety Eval Gate)** | -0.041 [-0.042, -0.040] | +0.05% | -5.62% | +0.023 | -0.12% | $+35.9B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.36%, `scaling_maximalist`=21.29%, `normal_tech_skeptic`=11.82%, `fast_takeoff`=13.41%, `geopolitical_decoupling`=17.56%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_gw_energized`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_us_ai_rd`, `mean_us_china_gap`, `rsi_activated_pct`, `broad_agi_pct`, `taiwan_ruptured_pct`, `capex_drawdown_35_pct`

### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.229%** | [0.189, 0.277] | 4 |
| `unipolar_asi_escape` | **0.000%** | [0.000, 0.000] | 5 |
| `systemic_credit_collapse` | **5.135%** | [4.598, 5.734] | 2 |
| `taiwan_kinetic_rupture` | **19.240%** | [18.060, 20.497] | 2 |

**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):

| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |
|---|---:|---:|---:|---|
| `catastrophic_alignment_or_bio` | 0.229 | 0.206 [0.171, 0.241] | 0.79 | AGREE |
| `taiwan_kinetic_rupture` | 19.240 | 19.170 [18.869, 19.471] | 0.11 | AGREE |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=3.9394, std=0.5801, param_var_share=70.3%): `rlvr_to_rd_generalization` (S_T=0.6525 [0.574, 0.7385]), `paradigm_ceiling` (S_T=0.2635 [0.2106, 0.3215]), `algo_efficiency_rate` (S_T=0.1276 [0.1065, 0.1493])
- **ai_revenue_usd_b** (mean=6558.1112, std=362.5081, param_var_share=41.5%): `algo_efficiency_rate` (S_T=0.464 [0.3722, 0.5743]), `grid_fab_lead_friction` (S_T=0.3214 [0.2517, 0.406]), `paradigm_ceiling` (S_T=0.2201 [0.1673, 0.281])
- **us_china_gap** (mean=0.3022, std=0.0669, param_var_share=32.7%): `paradigm_ceiling` (S_T=0.367 [0.3073, 0.4386]), `enterprise_overhead_mult` (S_T=0.3572 [0.3099, 0.4103]), `rlvr_to_rd_generalization` (S_T=0.0819 [0.0663, 0.1015])
- **gw_energized** (mean=450.8783, std=44.9384, param_var_share=39.9%): `grid_fab_lead_friction` (S_T=0.8454 [0.7635, 0.9327]), `algo_efficiency_rate` (S_T=0.0289 [0.0245, 0.0335]), `labor_displacement_elasticity` (S_T=0.0147 [0.0124, 0.0171])
- **max_capex_drawdown** (mean=0.2315, std=0.0432, param_var_share=14.0%): `capex_saturation_level` (S_T=0.2815 [0.234, 0.3314]), `algo_efficiency_rate` (S_T=0.1898 [0.1627, 0.2218]), `credit_crunch_sensitivity` (S_T=0.1626 [0.1369, 0.192])
- **alignment_assurance** (mean=0.9326, std=0.0442, param_var_share=33.3%): `rlvr_to_rd_generalization` (S_T=0.6022 [0.4122, 0.8739]), `paradigm_ceiling` (S_T=0.3217 [0.1677, 0.5881]), `safety_defense_scaling` (S_T=0.2659 [0.1916, 0.3585])
- **taiwan_rupture_prob** (mean=0.1915, std=0.1146, param_var_share=8.5%): `taiwan_base_hazard` (S_T=0.4035 [0.3378, 0.4666]), `cyber_offense_asymmetry` (S_T=0.0099 [0.0064, 0.0144]), `safety_defense_scaling` (S_T=0.0081 [0.0054, 0.0111])
- **broad_agi_prob** (mean=0.1586, std=0.19, param_var_share=27.0%): `algo_efficiency_rate` (S_T=0.4755 [0.3906, 0.5678]), `paradigm_ceiling` (S_T=0.3778 [0.3038, 0.4676]), `rlvr_to_rd_generalization` (S_T=0.249 [0.204, 0.2986])
