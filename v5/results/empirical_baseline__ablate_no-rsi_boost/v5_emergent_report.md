# AI Race `v5.6` GPU Sweep — Prior-Conditioned Scenario & Policy Report
**Preset:** `full` | **Worldview:** `empirical_baseline` | **Backend:** `gpu` | **Wall Time:** `413.35s`

> **Epistemic Scope Disclosure:** Six historical parameters are fitted via quarterly SMC against `v5/data/historical_2022_2026.csv`; the remaining eight long-horizon parameters (`paradigm_ceiling`, `rlvr_to_rd_generalization`, `taiwan_base_hazard`, etc.) are **unfitted external priors**. Accordingly, 10-year RSI, Broad AGI, and Catastrophe rates are **prior-conditioned scenario projections** (with `+/-15%` cutoff sensitivity bands reported below), Stage 1B is an **in-model parameter sensitivity check** (not untouched out-of-sample), Stage 2 checks **approximate IPPO best-response stability** (not guaranteed Nash equilibrium), and Stage 3B is a **2-Stage Paired-CRN Strategic Fork Tree** (not Monte Carlo Tree Search).

> **Ablation run:** disabled switches = `['rsi_boost']`, heuristic agents = `False`, policies = `full-model policies (fixed-policy ablation)`. Compare against the full-model run with `scripts/compare_ablations.py`.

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
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 0.02% (±15% cutoff band: `[0.0, 0.06, 1.95]%`) | **Cognitive AGI:** 0.0% | **Broad AGI Deployed:** 0.0% (±15% band: `[0.0, 0.0, 0.0]%`, Lag Gap: 0.0%) | **Taiwan Rupture:** 6.13%
- **Energized GW (P10/P50/P90):** `[167.5, 193.8, 220.2]` (Spread: `52.7 GW`) | **K-Gini (P10/P50/P90):** `[0.167, 0.175, 0.183]` | **Rollover Cliff Ever Active:** `37.08%` | **Catastrophic Direct:** `0.002%`

### BIC-GMM Regime Discovery (K=9, BIC=928656.7 | Discrete Attractors: 6.13% vs Continuous Bulk: 93.87%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_7`) | **16.51%** | 2.907 | $680.28B | 198.136 | 13.7% | 2.4% | 0.176 | 0.735 |
| 2 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_5`) | **15.89%** | 2.751 | $651.994B | 197.12 | 12.7% | 2.2% | 0.176 | 0.674 |
| 3 | `continuous_bulk` | **Bipolar US–China Parity + Open-Weight Commoditization** (`G_8`) | **15.35%** | 2.562 | $607.972B | 193.953 | 12.8% | 2.5% | 0.175 | 0.593 |
| 4 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Architectural Scaling Plateau (Normal Tech) + Broadly Absorbed Labor Transition** (`G_3`) | **14.37%** | 2.544 | $526.505B | 188.633 | 35.2% | 12.1% | 0.171 | 0.657 |
| 5 | `continuous_bulk` | **Multilateral Compute Governance + Populist Backlash & Regulatory Drag** (`G_4`) | **14.32%** | 2.808 | $642.61B | 192.969 | 22.8% | 6.8% | 0.175 | 0.675 |
| 6 | `continuous_bulk` | **High-ROI Post-Normalization Expansion + Accelerated Frontier Scaling + US Frontier Lead** (`G_9`) | **14.32%** | 3.079 | $734.395B | 199.75 | 11.0% | 1.2% | 0.178 | 0.783 |
| 7 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Transformer/Interconnect Grid Bottleneck** (`G_2`) | **3.69%** | 2.789 | $539.914B | 179.687 | 38.8% | 31.2% | 0.174 | 0.673 |
| 8 | `continuous_bulk` | **High-ROI Post-Normalization Expansion + Accelerated Frontier Scaling + US Frontier Lead** (`G_1`) | **3.12%** | 3.398 | $808.889B | 202.607 | 10.6% | 1.0% | 0.179 | 0.883 |
| 9 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Transformer/Interconnect Grid Bottleneck** (`G_6`) | **2.44%** | 2.664 | $406.048B | 157.577 | 79.3% | 78.0% | 0.168 | 0.687 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=16.19%): When credit_crunch_sensitivity >= 0.912 -> regime density 18.1% (1.12x lift, 80.1% coverage)
- **`taiwan_silicon_stagflation`** (base=5.93%): When taiwan_base_hazard >= 0.017 -> regime density 6.8% (1.14x lift, 75.5% coverage)
- **`al5_rsi_breakout`** (base=0.01%): When No single narrow parameter box isolates this regime -> regime density 0.0% (1.00x lift, 100.0% coverage)
- **`broad_agi_deployed`** (base=0.0%): Regime too rare or universal for non-trivial PRIM box
- **`normal_tech_plateau`** (base=48.45%): When rlvr_to_rd_generalization <= 0.497 -> regime density 64.5% (1.33x lift, 68.4% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.019 [+0.016, +0.023] | +0.17% | +0.00% | +0.001 (noise) | +0.00% (noise) | $-0.2B |
| **do(Allied Fab & Grid Subsidy)** | +0.008 [+0.005, +0.011] | +0.00% | +0.00% | -0.001 (noise) | +0.00% (noise) | $+7.0B |
| **do(Compute Licensing Cap)** | -0.161 [-0.165, -0.157] | +0.00% | -0.02% | +0.021 | +0.00% (noise) | $-46.9B |
| **do(Mandatory Safety Eval Gate)** | -0.073 [-0.076, -0.070] | +0.02% | +0.00% | +0.166 | +0.00% (noise) | $-7.8B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.18%, `scaling_maximalist`=20.55%, `normal_tech_skeptic`=12.25%, `fast_takeoff`=12.97%, `geopolitical_decoupling`=16.68%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_us_ai_rd`, `mean_us_china_gap`, `mean_gw_energized`, `broad_agi_pct`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `rsi_activated_pct`, `taiwan_ruptured_pct`, `capex_drawdown_35_pct`

### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.000%** | [0.000, 0.000] | 5 |
| `unipolar_asi_escape` | **0.000%** | [0.000, 0.000] | 5 |
| `systemic_credit_collapse` | **7.860%** | [7.153, 8.637] | 2 |
| `taiwan_kinetic_rupture` | **6.415%** | [5.723, 7.191] | 2 |

**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):

| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |
|---|---:|---:|---:|---|
| `catastrophic_alignment_or_bio` | 0.000 | 0.002 [0.000, 0.005] | -1.14 | AGREE |
| `taiwan_kinetic_rupture` | 6.415 | 6.130 [5.946, 6.314] | 0.74 | AGREE |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=2.7918, std=0.2543, param_var_share=36.4%): `rlvr_to_rd_generalization` (S_T=0.6913 [0.6191, 0.7745]), `algo_efficiency_rate` (S_T=0.1579 [0.1363, 0.1833]), `paradigm_ceiling` (S_T=0.0779 [0.0589, 0.0988])
- **ai_revenue_usd_b** (mean=640.2122, std=56.4288, param_var_share=30.2%): `enterprise_overhead_mult` (S_T=0.4913 [0.439, 0.5563]), `algo_efficiency_rate` (S_T=0.3019 [0.2618, 0.3467]), `price_erosion_elasticity` (S_T=0.0637 [0.0545, 0.0739])
- **us_china_gap** (mean=0.6932, std=0.0718, param_var_share=21.1%): `paradigm_ceiling` (S_T=0.3625 [0.2886, 0.4381]), `algo_efficiency_rate` (S_T=0.2467 [0.2138, 0.2857]), `enterprise_overhead_mult` (S_T=0.1003 [0.086, 0.1169])
- **gw_energized** (mean=194.5033, std=9.9637, param_var_share=24.4%): `grid_fab_lead_friction` (S_T=0.7195 [0.6386, 0.809]), `credit_crunch_sensitivity` (S_T=0.0084 [0.0071, 0.0097]), `taiwan_base_hazard` (S_T=0.0031 [0.0023, 0.0042])
- **max_capex_drawdown** (mean=0.1852, std=0.047, param_var_share=9.5%): `credit_crunch_sensitivity` (S_T=0.2377 [0.2032, 0.2739]), `capex_saturation_level` (S_T=0.1211 [0.103, 0.1432]), `enterprise_overhead_mult` (S_T=0.0742 [0.061, 0.0896])
- **alignment_assurance** (mean=0.7759, std=0.0502, param_var_share=58.8%): `safety_defense_scaling` (S_T=0.9251 [0.8414, 1.0]), `algo_efficiency_rate` (S_T=0.0247 [0.0213, 0.0292]), `paradigm_ceiling` (S_T=0.0104 [0.0079, 0.013])
- **taiwan_rupture_prob** (mean=0.0633, std=0.0626, param_var_share=6.6%): `taiwan_base_hazard` (S_T=0.2047 [0.1602, 0.2549]), `safety_defense_scaling` (S_T=0.0019 [0.0, 0.0051]), `labor_displacement_elasticity` (S_T=0.001 [0.0, 0.0031])
- **broad_agi_prob** (mean=0.0, std=0.0, param_var_share=0.0%): N/A (near-zero variance)

---

## 5-Year Horizon (Q4 2026 → Q4 2031)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 1.55% (±15% cutoff band: `[0.19, 2.04, 15.48]%`) | **Cognitive AGI:** 0.66% | **Broad AGI Deployed:** 0.02% (±15% band: `[0.0, 0.02, 2.71]%`, Lag Gap: 0.64%) | **Taiwan Rupture:** 10.25%
- **Energized GW (P10/P50/P90):** `[214.7, 254.9, 295.6]` (Spread: `80.9 GW`) | **K-Gini (P10/P50/P90):** `[0.185, 0.2, 0.215]` | **Rollover Cliff Ever Active:** `74.91%` | **Catastrophic Direct:** `0.017%`

### BIC-GMM Regime Discovery (K=8, BIC=999155.4 | Discrete Attractors: 14.13% vs Continuous Bulk: 85.87%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **High-ROI Post-Normalization Expansion + Accelerated Frontier Scaling + US Frontier Lead** (`G_5`) | **19.74%** | 3.527 | $1143.633B | 263.753 | 18.8% | 2.4% | 0.205 | 0.629 |
| 2 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_7`) | **19.09%** | 3.252 | $1048.224B | 261.766 | 20.5% | 2.4% | 0.202 | 0.575 |
| 3 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_8`) | **16.67%** | 3.058 | $973.529B | 259.065 | 23.9% | 2.8% | 0.198 | 0.531 |
| 4 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Bipolar US–China Parity + Open-Weight Commoditization** (`G_6`) | **16.32%** | 2.823 | $879.201B | 252.769 | 26.7% | 6.0% | 0.196 | 0.445 |
| 5 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Populist Backlash & Regulatory Drag + Multilateral Compute Governance** (`G_3`) | **14.04%** | 3.235 | $1011.18B | 250.422 | 30.7% | 15.0% | 0.203 | 0.52 |
| 6 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Unregulated Racing Regime** (`G_4`) | **5.88%** | 3.232 | $843.562B | 237.837 | 49.1% | 30.2% | 0.198 | 0.558 |
| 7 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Transformer/Interconnect Grid Bottleneck** (`G_1`) | **4.37%** | 3.105 | $588.738B | 207.537 | 84.5% | 62.1% | 0.182 | 0.541 |
| 8 | `discrete_attractor` | **Accelerated Frontier Scaling + US Frontier Lead + Closed-Weight Oligopoly Moat** (`G_2`) | **3.88%** | 4.189 | $1257.541B | 265.323 | 20.1% | 6.1% | 0.209 | 0.723 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=44.21%): When No single narrow parameter box isolates this regime -> regime density 44.2% (1.00x lift, 100.0% coverage)
- **`taiwan_silicon_stagflation`** (base=10.3%): When taiwan_base_hazard >= 0.017 -> regime density 12.1% (1.17x lift, 77.4% coverage)
- **`al5_rsi_breakout`** (base=1.51%): When algo_efficiency_rate >= 2.170 AND rlvr_to_rd_generalization >= 0.641 AND paradigm_ceiling >= 4.764 -> regime density 12.6% (8.33x lift, 58.7% coverage)
- **`broad_agi_deployed`** (base=0.03%): When No single narrow parameter box isolates this regime -> regime density 0.0% (1.00x lift, 100.0% coverage)
- **`normal_tech_plateau`** (base=47.13%): When algo_efficiency_rate <= 2.593 AND rlvr_to_rd_generalization <= 0.460 -> regime density 70.7% (1.50x lift, 60.3% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.015 [+0.013, +0.016] | +0.22% | +0.00% | +0.000 (noise) | +0.00% (noise) | $-0.8B |
| **do(Allied Fab & Grid Subsidy)** | +0.006 [+0.003, +0.009] | -0.02% | +0.17% | +0.000 (noise) | +0.00% (noise) | $+12.0B |
| **do(Compute Licensing Cap)** | -0.127 [-0.129, -0.124] | -0.17% | -1.49% | +0.025 | +0.00% (noise) | $-108.2B |
| **do(Mandatory Safety Eval Gate)** | -0.068 [-0.071, -0.066] | -0.20% | -0.83% | +0.091 | +0.00% (noise) | $-19.5B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.72%, `scaling_maximalist`=21.18%, `normal_tech_skeptic`=12.05%, `fast_takeoff`=13.39%, `geopolitical_decoupling`=17.14%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_gw_energized`, `broad_agi_pct`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_us_ai_rd`, `mean_us_china_gap`, `rsi_activated_pct`, `taiwan_ruptured_pct`, `capex_drawdown_35_pct`

### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.059%** | [0.047, 0.073] | 5 |
| `unipolar_asi_escape` | **0.000%** | [0.000, 0.000] | 5 |
| `systemic_credit_collapse` | **11.890%** | [10.999, 12.853] | 2 |
| `taiwan_kinetic_rupture` | **10.150%** | [9.275, 11.107] | 2 |

**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):

| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |
|---|---:|---:|---:|---|
| `catastrophic_alignment_or_bio` | 0.059 | 0.017 [0.007, 0.027] | 5.0 | DISAGREE |
| `taiwan_kinetic_rupture` | 10.150 | 10.250 [10.018, 10.482] | -0.21 | AGREE |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=3.2286, std=0.3789, param_var_share=54.2%): `rlvr_to_rd_generalization` (S_T=0.6068 [0.5397, 0.684]), `algo_efficiency_rate` (S_T=0.168 [0.1425, 0.1939]), `paradigm_ceiling` (S_T=0.097 [0.0765, 0.1212])
- **ai_revenue_usd_b** (mean=1007.4355, std=106.3474, param_var_share=41.6%): `algo_efficiency_rate` (S_T=0.3103 [0.2701, 0.3525]), `enterprise_overhead_mult` (S_T=0.2821 [0.2505, 0.3213]), `paradigm_ceiling` (S_T=0.1297 [0.1038, 0.1598])
- **us_china_gap** (mean=0.5544, std=0.0803, param_var_share=30.4%): `paradigm_ceiling` (S_T=0.3401 [0.2797, 0.4035]), `enterprise_overhead_mult` (S_T=0.2403 [0.2073, 0.2775]), `algo_efficiency_rate` (S_T=0.1225 [0.1005, 0.1456])
- **gw_energized** (mean=256.2241, std=16.394, param_var_share=28.6%): `grid_fab_lead_friction` (S_T=0.7902 [0.7075, 0.8762]), `credit_crunch_sensitivity` (S_T=0.0173 [0.0149, 0.02]), `taiwan_base_hazard` (S_T=0.0039 [0.0031, 0.0049])
- **max_capex_drawdown** (mean=0.2589, std=0.0521, param_var_share=9.7%): `capex_saturation_level` (S_T=0.2664 [0.2279, 0.3113]), `credit_crunch_sensitivity` (S_T=0.1887 [0.1603, 0.2219]), `taiwan_base_hazard` (S_T=0.0711 [0.056, 0.0881])
- **alignment_assurance** (mean=0.871, std=0.0631, param_var_share=55.9%): `safety_defense_scaling` (S_T=0.9515 [0.8657, 1.0]), `algo_efficiency_rate` (S_T=0.0363 [0.0295, 0.0436]), `paradigm_ceiling` (S_T=0.0159 [0.0122, 0.0203])
- **taiwan_rupture_prob** (mean=0.1067, std=0.0807, param_var_share=6.8%): `taiwan_base_hazard` (S_T=0.2969 [0.2427, 0.3581]), `espionage_leak_rate` (S_T=0.0012 [0.0, 0.0031]), `algo_efficiency_rate` (S_T=0.0006 [0.0, 0.0018])
- **broad_agi_prob** (mean=0.0004, std=0.0048, param_var_share=6.2%): N/A (near-zero variance)

---

## 10-Year Horizon (Q4 2026 → Q4 2036)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 20.69% (±15% cutoff band: `[6.64, 21.93, 54.69]%`) | **Cognitive AGI:** 26.09% | **Broad AGI Deployed:** 19.81% (±15% band: `[2.05, 19.8, 74.69]%`, Lag Gap: 6.28%) | **Taiwan Rupture:** 19.23%
- **Energized GW (P10/P50/P90):** `[320.8, 406.1, 483.2]` (Spread: `162.4 GW`) | **K-Gini (P10/P50/P90):** `[0.219, 0.247, 0.275]` | **Rollover Cliff Ever Active:** `99.95%` | **Catastrophic Direct:** `0.226%`

### BIC-GMM Regime Discovery (K=9, BIC=994012.4 | Discrete Attractors: 19.25% vs Continuous Bulk: 80.75%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Architectural Scaling Plateau (Normal Tech) + Open-Weight Commoditization** (`G_5`) | **17.45%** | 3.494 | $1499.596B | 411.784 | 40.0% | 14.5% | 0.245 | 0.244 |
| 2 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Unregulated Racing Regime** (`G_6`) | **12.81%** | 3.591 | $1298.055B | 347.097 | 68.8% | 17.9% | 0.229 | 0.322 |
| 3 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Broad Deployed AGI Transition + K-Shaped Labor Polarization** (`G_3`) | **12.03%** | 4.458 | $1805.548B | 428.399 | 36.7% | 13.3% | 0.257 | 0.329 |
| 4 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Multilateral Compute Governance + Populist Backlash & Regulatory Drag** (`G_1`) | **11.57%** | 4.011 | $1513.948B | 385.051 | 40.4% | 15.3% | 0.252 | 0.284 |
| 5 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion** (`G_2`) | **11.12%** | 3.724 | $1632.482B | 425.086 | 38.2% | 18.5% | 0.251 | 0.285 |
| 6 | `continuous_bulk` | **BTM Gas/SMR Grid Unlock + Low-Friction Enterprise Diffusion** (`G_9`) | **10.47%** | 3.749 | $1752.677B | 433.723 | 37.6% | 8.0% | 0.251 | 0.276 |
| 7 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Architectural Scaling Plateau (Normal Tech) + Open-Weight Commoditization** (`G_4`) | **10.31%** | 3.199 | $1344.599B | 405.792 | 41.6% | 13.9% | 0.238 | 0.207 |
| 8 | `continuous_bulk` | **Broad Deployed AGI Transition + Eroded Alignment Margin + Closed-Weight Oligopoly Moat** (`G_7`) | **7.80%** | 5.055 | $2021.025B | 434.532 | 34.9% | 11.8% | 0.268 | 0.403 |
| 9 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Broad Deployed AGI Transition** (`G_8`) | **6.45%** | 4.696 | $1614.332B | 345.819 | 66.5% | 15.6% | 0.239 | 0.447 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=62.59%): When capex_saturation_level >= 973.543 -> regime density 66.3% (1.06x lift, 89.8% coverage)
- **`taiwan_silicon_stagflation`** (base=18.59%): When taiwan_base_hazard >= 0.018 -> regime density 22.0% (1.18x lift, 71.8% coverage)
- **`al5_rsi_breakout`** (base=20.81%): When algo_efficiency_rate >= 2.141 AND rlvr_to_rd_generalization >= 0.628 AND paradigm_ceiling >= 4.693 -> regime density 80.6% (3.87x lift, 32.2% coverage)
- **`broad_agi_deployed`** (base=19.86%): When algo_efficiency_rate >= 2.368 AND rlvr_to_rd_generalization >= 0.378 AND paradigm_ceiling >= 5.161 -> regime density 60.6% (3.05x lift, 29.9% coverage)
- **`normal_tech_plateau`** (base=38.89%): When algo_efficiency_rate <= 2.474 AND rlvr_to_rd_generalization <= 0.414 -> regime density 72.5% (1.86x lift, 53.8% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.006 [+0.005, +0.008] | +0.17% | -0.02% | -0.000 (noise) | +0.00% (noise) | $-1.1B |
| **do(Allied Fab & Grid Subsidy)** | +0.009 [+0.007, +0.011] | +0.02% | +0.02% | -0.001 (noise) | +0.02% | $+13.7B |
| **do(Compute Licensing Cap)** | -0.090 [-0.092, -0.087] | -0.10% | -14.14% | +0.022 | -0.17% | $-190.7B |
| **do(Mandatory Safety Eval Gate)** | -0.044 [-0.046, -0.042] | +0.05% | -5.47% | +0.029 | -0.17% | $-37.4B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.36%, `scaling_maximalist`=21.29%, `normal_tech_skeptic`=11.82%, `fast_takeoff`=13.41%, `geopolitical_decoupling`=17.56%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_gw_energized`, `capex_drawdown_35_pct`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_us_ai_rd`, `mean_us_china_gap`, `rsi_activated_pct`, `broad_agi_pct`, `taiwan_ruptured_pct`

### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.157%** | [0.128, 0.192] | 5 |
| `unipolar_asi_escape` | **0.000%** | [0.000, 0.000] | 5 |
| `systemic_credit_collapse` | **35.725%** | [34.271, 37.241] | 1 |
| `taiwan_kinetic_rupture` | **19.495%** | [18.307, 20.760] | 2 |

**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):

| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |
|---|---:|---:|---:|---|
| `catastrophic_alignment_or_bio` | 0.157 | 0.226 [0.190, 0.262] | -2.8 | DISAGREE |
| `taiwan_kinetic_rupture` | 19.495 | 19.230 [18.928, 19.532] | 0.41 | AGREE |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=3.9098, std=0.5974, param_var_share=69.9%): `rlvr_to_rd_generalization` (S_T=0.6135 [0.5361, 0.7046]), `paradigm_ceiling` (S_T=0.1961 [0.1584, 0.2394]), `algo_efficiency_rate` (S_T=0.1445 [0.1213, 0.1725])
- **ai_revenue_usd_b** (mean=1603.2221, std=165.6429, param_var_share=42.0%): `paradigm_ceiling` (S_T=0.4052 [0.3382, 0.4859]), `algo_efficiency_rate` (S_T=0.2845 [0.2452, 0.3325]), `price_erosion_elasticity` (S_T=0.1436 [0.1238, 0.1676])
- **us_china_gap** (mean=0.2912, std=0.0655, param_var_share=29.5%): `enterprise_overhead_mult` (S_T=0.4416 [0.3755, 0.5149]), `paradigm_ceiling` (S_T=0.309 [0.2531, 0.3741]), `rlvr_to_rd_generalization` (S_T=0.0774 [0.0592, 0.1009])
- **gw_energized** (mean=407.2628, std=35.6329, param_var_share=36.0%): `grid_fab_lead_friction` (S_T=0.818 [0.7398, 0.8925]), `credit_crunch_sensitivity` (S_T=0.0296 [0.0248, 0.0347]), `labor_displacement_elasticity` (S_T=0.012 [0.0101, 0.0142])
- **max_capex_drawdown** (mean=0.4203, std=0.0528, param_var_share=10.8%): `capex_saturation_level` (S_T=0.4192 [0.3627, 0.483]), `taiwan_base_hazard` (S_T=0.1256 [0.1009, 0.153]), `credit_crunch_sensitivity` (S_T=0.0851 [0.0704, 0.1008])
- **alignment_assurance** (mean=0.9264, std=0.0496, param_var_share=31.6%): `rlvr_to_rd_generalization` (S_T=0.6695 [0.4824, 0.9273]), `algo_efficiency_rate` (S_T=0.3338 [0.2282, 0.4646]), `safety_defense_scaling` (S_T=0.3241 [0.2281, 0.4426])
- **taiwan_rupture_prob** (mean=0.1972, std=0.1124, param_var_share=8.0%): `taiwan_base_hazard` (S_T=0.4222 [0.3557, 0.5016]), `cyber_offense_asymmetry` (S_T=0.0078 [0.004, 0.0127]), `safety_defense_scaling` (S_T=0.0057 [0.0034, 0.0084])
- **broad_agi_prob** (mean=0.206, std=0.2361, param_var_share=34.1%): `algo_efficiency_rate` (S_T=0.4873 [0.4086, 0.575]), `paradigm_ceiling` (S_T=0.3802 [0.3045, 0.4604]), `rlvr_to_rd_generalization` (S_T=0.2699 [0.2128, 0.3278])
