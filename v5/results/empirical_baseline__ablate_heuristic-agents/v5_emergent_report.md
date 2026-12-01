# AI Race `v5.7` GPU Sweep — Prior-Conditioned Scenario & Policy Report
**Preset:** `full` | **Worldview:** `empirical_baseline` | **Backend:** `gpu` | **Wall Time:** `409.14s`

> **Epistemic Scope Disclosure:** Six historical parameters are fitted via quarterly SMC against `v5/data/historical_2022_2026.csv`; the remaining eight long-horizon parameters (`paradigm_ceiling`, `rlvr_to_rd_generalization`, `taiwan_base_hazard`, etc.) are **unfitted external priors**. Accordingly, 10-year RSI, Broad AGI, and Catastrophe rates are **prior-conditioned scenario projections** (with `+/-15%` cutoff sensitivity bands reported below), Stage 1B is an **in-model parameter sensitivity check** (not untouched out-of-sample), Stage 2 checks **approximate IPPO best-response stability** (not guaranteed Nash equilibrium), and Stage 3B is a **2-Stage Paired-CRN Strategic Fork Tree** (not Monte Carlo Tree Search).

> **Ablation run:** disabled switches = `[]`, heuristic agents = `True`, policies = `full-model policies (fixed-policy ablation)`. Compare against the full-model run with `scripts/compare_ablations.py`.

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
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 0.01% (±15% cutoff band: `[0.0, 0.03, 1.37]%`) | **Cognitive AGI:** 0.0% | **Broad AGI Deployed:** 0.0% (±15% band: `[0.0, 0.0, 0.0]%`, Lag Gap: 0.0%) | **Taiwan Rupture:** 6.13%
- **Energized GW (P10/P50/P90):** `[164.7, 189.7, 215.8]` (Spread: `51.0 GW`) | **K-Gini (P10/P50/P90):** `[0.169, 0.178, 0.186]` | **Rollover Cliff Ever Active:** `88.36%` | **Catastrophic Direct:** `0.003%`

### BIC-GMM Regime Discovery (K=9, BIC=1025023.9 | Discrete Attractors: 6.13% vs Continuous Bulk: 93.87%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion** (`G_5`) | **15.99%** | 2.719 | $979.838B | 189.87 | 16.6% | 8.6% | 0.178 | 0.713 |
| 2 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + US Frontier Lead + Closed-Weight Oligopoly Moat** (`G_4`) | **15.66%** | 2.911 | $1037.333B | 193.137 | 17.0% | 9.2% | 0.179 | 0.79 |
| 3 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Bipolar US–China Parity + Low-Friction Enterprise Diffusion** (`G_3`) | **13.47%** | 2.576 | $952.821B | 189.495 | 14.4% | 6.7% | 0.177 | 0.613 |
| 4 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Multilateral Compute Governance + Populist Backlash & Regulatory Drag** (`G_9`) | **12.71%** | 2.893 | $1041.641B | 192.495 | 18.8% | 11.5% | 0.178 | 0.656 |
| 5 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Accelerated Frontier Scaling + US Frontier Lead** (`G_1`) | **9.93%** | 3.173 | $1100.988B | 198.529 | 16.9% | 9.0% | 0.18 | 0.821 |
| 6 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Multilateral Compute Governance + Populist Backlash & Regulatory Drag** (`G_8`) | **8.93%** | 2.571 | $930.095B | 184.944 | 16.6% | 8.0% | 0.177 | 0.581 |
| 7 | `continuous_bulk` | **Unregulated Racing Regime + Low-Friction Enterprise Diffusion** (`G_7`) | **8.76%** | 2.779 | $1032.524B | 193.704 | 10.1% | 1.1% | 0.178 | 0.646 |
| 8 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Bipolar US–China Parity + Low-Friction Enterprise Diffusion** (`G_2`) | **8.42%** | 2.408 | $878.998B | 185.278 | 18.3% | 6.8% | 0.174 | 0.567 |
| 9 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Transformer/Interconnect Grid Bottleneck** (`G_6`) | **6.13%** | 2.721 | $849.156B | 173.652 | 41.7% | 26.8% | 0.175 | 0.675 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=54.88%): When No single narrow parameter box isolates this regime -> regime density 54.9% (1.00x lift, 100.0% coverage)
- **`taiwan_silicon_stagflation`** (base=5.92%): When taiwan_base_hazard >= 0.017 -> regime density 6.8% (1.15x lift, 75.6% coverage)
- **`al5_rsi_breakout`** (base=0.0%): Regime too rare or universal for non-trivial PRIM box
- **`broad_agi_deployed`** (base=0.0%): Regime too rare or universal for non-trivial PRIM box
- **`normal_tech_plateau`** (base=50.83%): When rlvr_to_rd_generalization <= 0.497 -> regime density 67.1% (1.32x lift, 67.9% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.020 [+0.018, +0.022] | +0.20% | +0.00% | +0.001 (noise) | +0.00% (noise) | $+0.1B |
| **do(Allied Fab & Grid Subsidy)** | +0.004 [+0.003, +0.006] | +0.00% | +0.00% | -0.001 (noise) | +0.00% (noise) | $+37.1B |
| **do(Compute Licensing Cap)** | -0.154 [-0.157, -0.152] | +0.00% | +0.00% | +0.020 | +0.00% (noise) | $-23.9B |
| **do(Mandatory Safety Eval Gate)** | -0.071 [-0.073, -0.069] | -0.02% | +0.00% | +0.162 | +0.00% (noise) | $+8.8B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.18%, `scaling_maximalist`=20.55%, `normal_tech_skeptic`=12.25%, `fast_takeoff`=12.97%, `geopolitical_decoupling`=16.68%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_us_ai_rd`, `mean_us_china_gap`, `mean_gw_energized`, `broad_agi_pct`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `rsi_activated_pct`, `taiwan_ruptured_pct`, `capex_drawdown_35_pct`

### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.026%** | [0.020, 0.033] | 5 |
| `unipolar_asi_escape` | **0.000%** | [0.000, 0.000] | 5 |
| `systemic_credit_collapse` | **4.700%** | [4.181, 5.284] | 2 |
| `taiwan_kinetic_rupture` | **6.390%** | [5.699, 7.164] | 2 |

**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):

| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |
|---|---:|---:|---:|---|
| `catastrophic_alignment_or_bio` | 0.026 | 0.003 [0.000, 0.007] | 5.75 | DISAGREE |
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
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 1.09% (±15% cutoff band: `[0.15, 1.45, 12.92]%`) | **Cognitive AGI:** 0.35% | **Broad AGI Deployed:** 0.0% (±15% band: `[0.0, 0.0, 0.68]%`, Lag Gap: 0.35%) | **Taiwan Rupture:** 10.24%
- **Energized GW (P10/P50/P90):** `[210.0, 248.5, 290.4]` (Spread: `80.4 GW`) | **K-Gini (P10/P50/P90):** `[0.19, 0.205, 0.22]` | **Rollover Cliff Ever Active:** `99.31%` | **Catastrophic Direct:** `0.012%`

### BIC-GMM Regime Discovery (K=9, BIC=1072864.4 | Discrete Attractors: 11.24% vs Continuous Bulk: 88.76%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Accelerated Frontier Scaling + US Frontier Lead** (`G_1`) | **14.96%** | 3.585 | $2508.964B | 261.727 | 19.3% | 12.8% | 0.209 | 0.653 |
| 2 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Unregulated Racing Regime + Low-Friction Enterprise Diffusion** (`G_7`) | **14.83%** | 3.008 | $2062.734B | 248.401 | 19.3% | 15.3% | 0.204 | 0.523 |
| 3 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + US Frontier Lead + Unregulated Racing Regime** (`G_3`) | **14.06%** | 3.274 | $2189.882B | 248.91 | 19.1% | 15.0% | 0.208 | 0.647 |
| 4 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Populist Backlash & Regulatory Drag + Multilateral Compute Governance** (`G_5`) | **12.10%** | 3.269 | $2207.913B | 247.097 | 19.4% | 15.3% | 0.207 | 0.521 |
| 5 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Architectural Scaling Plateau (Normal Tech) + Bipolar US–China Parity** (`G_4`) | **11.84%** | 2.78 | $1880.69B | 242.531 | 22.0% | 14.0% | 0.201 | 0.431 |
| 6 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Multilateral Compute Governance + Populist Backlash & Regulatory Drag** (`G_9`) | **11.54%** | 3.044 | $2037.765B | 239.443 | 20.3% | 14.9% | 0.205 | 0.484 |
| 7 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Unregulated Racing Regime** (`G_2`) | **10.15%** | 3.153 | $1856.743B | 233.429 | 40.4% | 21.8% | 0.198 | 0.577 |
| 8 | `continuous_bulk` | **BTM Gas/SMR Grid Unlock + Low-Friction Enterprise Diffusion** (`G_8`) | **9.43%** | 3.178 | $2511.011B | 274.33 | 23.8% | 6.7% | 0.203 | 0.523 |
| 9 | `discrete_attractor` | **Debt-Rollover Cliff & Credit Contagion + AL5 RSI / Frontier Breakout + US Frontier Lead** (`G_6`) | **1.09%** | 4.762 | $2720.856B | 259.474 | 20.2% | 12.1% | 0.211 | 0.79 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=42.54%): When algo_efficiency_rate <= 2.564 AND capex_saturation_level >= 883.575 -> regime density 44.5% (1.05x lift, 88.6% coverage)
- **`taiwan_silicon_stagflation`** (base=10.24%): When taiwan_base_hazard >= 0.017 -> regime density 12.0% (1.17x lift, 77.5% coverage)
- **`al5_rsi_breakout`** (base=1.19%): When algo_efficiency_rate >= 2.115 AND rlvr_to_rd_generalization >= 0.661 AND paradigm_ceiling >= 4.821 -> regime density 10.4% (8.70x lift, 61.5% coverage)
- **`broad_agi_deployed`** (base=0.0%): Regime too rare or universal for non-trivial PRIM box
- **`normal_tech_plateau`** (base=49.9%): When algo_efficiency_rate <= 2.577 AND rlvr_to_rd_generalization <= 0.478 -> regime density 72.2% (1.45x lift, 62.9% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.014 [+0.011, +0.016] | +0.24% | -0.05% | +0.000 (noise) | +0.00% (noise) | $+0.1B |
| **do(Allied Fab & Grid Subsidy)** | +0.006 [+0.004, +0.008] | -0.02% | +0.05% | -0.001 (noise) | +0.00% (noise) | $+120.2B |
| **do(Compute Licensing Cap)** | -0.130 [-0.132, -0.128] | -0.07% | -1.20% | +0.024 | -0.02% | $-31.1B |
| **do(Mandatory Safety Eval Gate)** | -0.066 [-0.069, -0.063] | -0.10% | -0.76% | +0.084 | -0.02% | $+29.3B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.72%, `scaling_maximalist`=21.18%, `normal_tech_skeptic`=12.05%, `fast_takeoff`=13.39%, `geopolitical_decoupling`=17.14%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_gw_energized`, `broad_agi_pct`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_us_ai_rd`, `mean_us_china_gap`, `rsi_activated_pct`, `taiwan_ruptured_pct`, `capex_drawdown_35_pct`

### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.029%** | [0.023, 0.037] | 5 |
| `unipolar_asi_escape` | **0.000%** | [0.000, 0.000] | 5 |
| `systemic_credit_collapse` | **5.300%** | [4.739, 5.928] | 2 |
| `taiwan_kinetic_rupture` | **10.150%** | [9.277, 11.105] | 2 |

**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):

| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |
|---|---:|---:|---:|---|
| `catastrophic_alignment_or_bio` | 0.029 | 0.012 [0.004, 0.020] | 3.12 | DISAGREE |
| `taiwan_kinetic_rupture` | 10.150 | 10.240 [10.008, 10.472] | -0.19 | AGREE |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=3.2309, std=0.3565, param_var_share=52.5%): `rlvr_to_rd_generalization` (S_T=0.7023 [0.621, 0.7903]), `algo_efficiency_rate` (S_T=0.1403 [0.1182, 0.1656]), `paradigm_ceiling` (S_T=0.118 [0.0939, 0.1441])
- **ai_revenue_usd_b** (mean=2200.2313, std=302.9941, param_var_share=49.7%): `algo_efficiency_rate` (S_T=0.62 [0.5578, 0.6963]), `grid_fab_lead_friction` (S_T=0.1966 [0.1719, 0.2236]), `enterprise_overhead_mult` (S_T=0.0829 [0.0706, 0.0961])
- **us_china_gap** (mean=0.5443, std=0.0748, param_var_share=28.1%): `paradigm_ceiling` (S_T=0.4167 [0.3494, 0.4897]), `enterprise_overhead_mult` (S_T=0.2355 [0.2039, 0.2741]), `algo_efficiency_rate` (S_T=0.0862 [0.0703, 0.1052])
- **gw_energized** (mean=252.0994, std=16.0464, param_var_share=26.4%): `grid_fab_lead_friction` (S_T=0.8741 [0.7862, 0.9611]), `credit_crunch_sensitivity` (S_T=0.0061 [0.0051, 0.0072]), `capex_saturation_level` (S_T=0.005 [0.0041, 0.006])
- **max_capex_drawdown** (mean=0.2284, std=0.0411, param_var_share=12.1%): `capex_saturation_level` (S_T=0.3267 [0.2799, 0.3819]), `credit_crunch_sensitivity` (S_T=0.1855 [0.1547, 0.2229]), `algo_efficiency_rate` (S_T=0.1686 [0.1408, 0.2057])
- **alignment_assurance** (mean=0.8725, std=0.0628, param_var_share=57.0%): `safety_defense_scaling` (S_T=0.9364 [0.8499, 1.0]), `algo_efficiency_rate` (S_T=0.0242 [0.0188, 0.0307]), `paradigm_ceiling` (S_T=0.0169 [0.0131, 0.0209])
- **taiwan_rupture_prob** (mean=0.1061, std=0.0802, param_var_share=6.8%): `taiwan_base_hazard` (S_T=0.2424 [0.1912, 0.2997]), `cyber_offense_asymmetry` (S_T=0.0041 [0.0012, 0.0075]), `espionage_leak_rate` (S_T=0.0018 [0.0, 0.0039])
- **broad_agi_prob** (mean=0.0, std=0.0, param_var_share=0.0%): N/A (near-zero variance)

---

## 10-Year Horizon (Q4 2026 → Q4 2036)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 18.73% (±15% cutoff band: `[7.02, 20.01, 53.66]%`) | **Cognitive AGI:** 23.08% | **Broad AGI Deployed:** 12.73% (±15% band: `[1.36, 12.73, 65.65]%`, Lag Gap: 10.35%) | **Taiwan Rupture:** 19.0%
- **Energized GW (P10/P50/P90):** `[354.0, 440.1, 536.9]` (Spread: `183.0 GW`) | **K-Gini (P10/P50/P90):** `[0.231, 0.255, 0.283]` | **Rollover Cliff Ever Active:** `99.54%` | **Catastrophic Direct:** `0.256%`

### BIC-GMM Regime Discovery (K=9, BIC=873739.2 | Discrete Attractors: 65.69% vs Continuous Bulk: 34.31%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **Low-Friction Enterprise Diffusion + BTM Gas/SMR Grid Unlock** (`G_2`) | **18.55%** | 3.727 | $6794.023B | 489.706 | 19.6% | 1.0% | 0.261 | 0.301 |
| 2 | `discrete_attractor` | **Multilateral Compute Governance + Populist Backlash & Regulatory Drag** (`G_1`) | **17.07%** | 4.023 | $6767.043B | 435.154 | 20.1% | 1.3% | 0.26 | 0.323 |
| 3 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Open-Weight Commoditization + Bipolar US–China Parity** (`G_9`) | **15.76%** | 3.378 | $6642.637B | 462.783 | 20.9% | 1.4% | 0.251 | 0.246 |
| 4 | `discrete_attractor` | **Architectural Scaling Plateau (Normal Tech) + Populist Backlash & Regulatory Drag + Transformer/Interconnect Grid Bottleneck** (`G_4`) | **14.16%** | 3.473 | $5767.718B | 383.703 | 23.2% | 2.4% | 0.248 | 0.279 |
| 5 | `discrete_attractor` | **Broad Deployed AGI Transition + BTM Gas/SMR Grid Unlock + Low-Friction Enterprise Diffusion** (`G_7`) | **9.82%** | 4.477 | $6797.199B | 492.337 | 18.9% | 0.9% | 0.27 | 0.384 |
| 6 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Unregulated Racing Regime + Broadly Absorbed Labor Transition** (`G_8`) | **8.58%** | 3.655 | $6242.425B | 396.71 | 38.5% | 3.9% | 0.24 | 0.35 |
| 7 | `discrete_attractor` | **Broad Deployed AGI Transition + Eroded Alignment Margin + US Frontier Lead** (`G_3`) | **6.17%** | 5.536 | $6792.466B | 450.389 | 24.4% | 1.3% | 0.274 | 0.589 |
| 8 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Unregulated Racing Regime** (`G_6`) | **5.61%** | 3.591 | $6074.164B | 415.826 | 22.7% | 16.4% | 0.252 | 0.315 |
| 9 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + AL5 RSI / Frontier Breakout + Eroded Alignment Margin** (`G_5`) | **4.29%** | 4.783 | $6422.572B | 409.654 | 27.5% | 9.3% | 0.26 | 0.467 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=7.28%): When algo_efficiency_rate <= 2.271 AND price_erosion_elasticity >= 0.210 AND capex_saturation_level >= 1132.684 -> regime density 9.6% (1.32x lift, 57.6% coverage)
- **`taiwan_silicon_stagflation`** (base=18.37%): When taiwan_base_hazard >= 0.018 -> regime density 21.7% (1.18x lift, 71.6% coverage)
- **`al5_rsi_breakout`** (base=18.56%): When algo_efficiency_rate >= 2.021 AND rlvr_to_rd_generalization >= 0.657 AND paradigm_ceiling >= 4.653 -> regime density 74.1% (3.99x lift, 39.1% coverage)
- **`broad_agi_deployed`** (base=12.67%): When algo_efficiency_rate >= 2.292 AND enterprise_overhead_mult >= 2.146 AND paradigm_ceiling >= 5.119 -> regime density 34.1% (2.69x lift, 47.4% coverage)
- **`normal_tech_plateau`** (base=39.97%): When algo_efficiency_rate <= 2.416 AND rlvr_to_rd_generalization <= 0.387 -> regime density 78.7% (1.97x lift, 44.1% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.006 [+0.004, +0.007] | +0.22% | +0.02% | +0.000 | +0.02% | $-2.3B |
| **do(Allied Fab & Grid Subsidy)** | +0.011 [+0.009, +0.013] | +0.07% | +0.61% | -0.001 | +0.00% (noise) | $+135.6B |
| **do(Compute Licensing Cap)** | -0.105 [-0.107, -0.102] | -0.22% | -14.77% | +0.020 | -0.17% | $-8.2B |
| **do(Mandatory Safety Eval Gate)** | -0.047 [-0.049, -0.046] | -0.02% | -5.54% | +0.025 | -0.15% | $+37.2B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.36%, `scaling_maximalist`=21.29%, `normal_tech_skeptic`=11.82%, `fast_takeoff`=13.41%, `geopolitical_decoupling`=17.56%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_gw_energized`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_us_ai_rd`, `mean_us_china_gap`, `rsi_activated_pct`, `broad_agi_pct`, `taiwan_ruptured_pct`, `capex_drawdown_35_pct`

### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.273%** | [0.227, 0.329] | 4 |
| `unipolar_asi_escape` | **0.019%** | [0.015, 0.024] | 5 |
| `systemic_credit_collapse` | **5.000%** | [4.472, 5.591] | 2 |
| `taiwan_kinetic_rupture` | **19.280%** | [18.099, 20.538] | 2 |

**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):

| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |
|---|---:|---:|---:|---|
| `catastrophic_alignment_or_bio` | 0.273 | 0.256 [0.217, 0.295] | 0.52 | AGREE |
| `taiwan_kinetic_rupture` | 19.280 | 19.000 [18.700, 19.300] | 0.44 | AGREE |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=3.9657, std=0.6329, param_var_share=69.7%): `rlvr_to_rd_generalization` (S_T=0.6656 [0.5806, 0.7589]), `paradigm_ceiling` (S_T=0.2762 [0.2131, 0.3465]), `algo_efficiency_rate` (S_T=0.1429 [0.1142, 0.1755])
- **ai_revenue_usd_b** (mean=6558.0923, std=362.4628, param_var_share=41.4%): `algo_efficiency_rate` (S_T=0.4638 [0.3721, 0.5743]), `grid_fab_lead_friction` (S_T=0.3212 [0.2515, 0.4058]), `paradigm_ceiling` (S_T=0.2203 [0.1674, 0.2812])
- **us_china_gap** (mean=0.3173, std=0.0873, param_var_share=39.7%): `paradigm_ceiling` (S_T=0.4266 [0.3343, 0.5418]), `rlvr_to_rd_generalization` (S_T=0.3011 [0.2368, 0.3712]), `enterprise_overhead_mult` (S_T=0.2861 [0.2414, 0.3395])
- **gw_energized** (mean=450.8209, std=44.939, param_var_share=39.9%): `grid_fab_lead_friction` (S_T=0.8443 [0.7631, 0.9332]), `algo_efficiency_rate` (S_T=0.0287 [0.0243, 0.0333]), `labor_displacement_elasticity` (S_T=0.0146 [0.0123, 0.0169])
- **max_capex_drawdown** (mean=0.2316, std=0.0432, param_var_share=14.0%): `capex_saturation_level` (S_T=0.2802 [0.2324, 0.3311]), `algo_efficiency_rate` (S_T=0.1891 [0.1619, 0.2213]), `credit_crunch_sensitivity` (S_T=0.1626 [0.1368, 0.1922])
- **alignment_assurance** (mean=0.9311, std=0.0478, param_var_share=34.3%): `rlvr_to_rd_generalization` (S_T=0.6215 [0.4292, 0.9058]), `paradigm_ceiling` (S_T=0.3318 [0.177, 0.5943]), `safety_defense_scaling` (S_T=0.2294 [0.1652, 0.3113])
- **taiwan_rupture_prob** (mean=0.1915, std=0.1146, param_var_share=8.5%): `taiwan_base_hazard` (S_T=0.4035 [0.3378, 0.4666]), `cyber_offense_asymmetry` (S_T=0.0099 [0.0064, 0.0144]), `safety_defense_scaling` (S_T=0.0084 [0.0055, 0.0114])
- **broad_agi_prob** (mean=0.1647, std=0.198, param_var_share=28.5%): `algo_efficiency_rate` (S_T=0.4674 [0.3828, 0.5642]), `paradigm_ceiling` (S_T=0.3948 [0.3137, 0.4948]), `rlvr_to_rd_generalization` (S_T=0.2747 [0.2252, 0.3294])
