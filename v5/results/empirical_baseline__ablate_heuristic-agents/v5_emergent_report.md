# AI Race `v5.6` GPU Sweep — Prior-Conditioned Scenario & Policy Report
**Preset:** `full` | **Worldview:** `empirical_baseline` | **Backend:** `gpu` | **Wall Time:** `407.25s`

> **Epistemic Scope Disclosure:** Six historical parameters are fitted via quarterly SMC against `v5/data/historical_2022_2026.csv`; the remaining eight long-horizon parameters (`paradigm_ceiling`, `rlvr_to_rd_generalization`, `taiwan_base_hazard`, etc.) are **unfitted external priors**. Accordingly, 10-year RSI, Broad AGI, and Catastrophe rates are **prior-conditioned scenario projections** (with `+/-15%` cutoff sensitivity bands reported below), Stage 1B is an **in-model parameter sensitivity check** (not untouched out-of-sample), Stage 2 checks **approximate IPPO best-response stability** (not guaranteed Nash equilibrium), and Stage 3B is a **2-Stage Paired-CRN Strategic Fork Tree** (not Monte Carlo Tree Search).

> **Ablation run:** disabled switches = `[]`, heuristic agents = `True`, policies = `full-model policies (fixed-policy ablation)`. Compare against the full-model run with `scripts/compare_ablations.py`.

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
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 0.02% (±15% cutoff band: `[0.0, 0.03, 1.2]%`) | **Cognitive AGI:** 0.0% | **Broad AGI Deployed:** 0.0% (±15% band: `[0.0, 0.0, 0.0]%`, Lag Gap: 0.0%) | **Taiwan Rupture:** 6.12%
- **Energized GW (P10/P50/P90):** `[167.1, 193.4, 219.9]` (Spread: `52.8 GW`) | **K-Gini (P10/P50/P90):** `[0.167, 0.175, 0.183]` | **Rollover Cliff Ever Active:** `43.38%` | **Catastrophic Direct:** `0.003%`

### BIC-GMM Regime Discovery (K=9, BIC=944185.9 | Discrete Attractors: 9.06% vs Continuous Bulk: 90.94%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_5`) | **18.65%** | 2.768 | $660.155B | 196.583 | 13.2% | 4.1% | 0.176 | 0.673 |
| 2 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Broadly Absorbed Labor Transition + Low-Friction Enterprise Diffusion** (`G_3`) | **17.40%** | 2.47 | $545.641B | 189.792 | 25.0% | 10.6% | 0.172 | 0.61 |
| 3 | `continuous_bulk` | **High-ROI Post-Normalization Expansion + Accelerated Frontier Scaling + US Frontier Lead** (`G_1`) | **16.11%** | 2.95 | $733.478B | 199.99 | 8.1% | 1.1% | 0.177 | 0.733 |
| 4 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_7`) | **14.55%** | 2.637 | $654.964B | 196.72 | 9.6% | 2.2% | 0.176 | 0.622 |
| 5 | `continuous_bulk` | **Accelerated Frontier Scaling + US Frontier Lead + Populist Backlash & Regulatory Drag** (`G_9`) | **12.16%** | 2.958 | $693.595B | 196.261 | 18.1% | 6.7% | 0.176 | 0.738 |
| 6 | `continuous_bulk` | **Multilateral Compute Governance + Bipolar US–China Parity + Populist Backlash & Regulatory Drag** (`G_8`) | **12.08%** | 2.52 | $589.16B | 189.325 | 18.4% | 8.0% | 0.174 | 0.577 |
| 7 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Transformer/Interconnect Grid Bottleneck** (`G_2`) | **3.46%** | 2.735 | $543.068B | 179.887 | 36.2% | 32.5% | 0.174 | 0.645 |
| 8 | `discrete_attractor` | **High-ROI Post-Normalization Expansion + Accelerated Frontier Scaling + US Frontier Lead** (`G_4`) | **2.94%** | 3.282 | $813.35B | 201.652 | 8.1% | 1.1% | 0.179 | 0.888 |
| 9 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Transformer/Interconnect Grid Bottleneck** (`G_6`) | **2.66%** | 2.619 | $411.874B | 157.138 | 78.7% | 80.3% | 0.168 | 0.668 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=17.98%): When credit_crunch_sensitivity >= 0.799 -> regime density 19.0% (1.05x lift, 89.2% coverage)
- **`taiwan_silicon_stagflation`** (base=5.92%): When taiwan_base_hazard >= 0.017 -> regime density 6.8% (1.14x lift, 75.5% coverage)
- **`al5_rsi_breakout`** (base=0.01%): When No single narrow parameter box isolates this regime -> regime density 0.0% (1.00x lift, 100.0% coverage)
- **`broad_agi_deployed`** (base=0.0%): Regime too rare or universal for non-trivial PRIM box
- **`normal_tech_plateau`** (base=54.36%): When rlvr_to_rd_generalization <= 0.546 -> regime density 66.7% (1.23x lift, 74.5% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.019 [+0.017, +0.023] | +0.17% | +0.00% | +0.001 (noise) | +0.00% (noise) | $-0.2B |
| **do(Allied Fab & Grid Subsidy)** | +0.008 [+0.004, +0.011] | +0.00% | +0.00% | -0.001 (noise) | +0.00% (noise) | $+7.0B |
| **do(Compute Licensing Cap)** | -0.161 [-0.165, -0.158] | +0.00% | -0.02% | +0.021 | +0.00% (noise) | $-46.9B |
| **do(Mandatory Safety Eval Gate)** | -0.073 [-0.076, -0.070] | +0.02% | +0.00% | +0.166 | +0.00% (noise) | $-7.7B |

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
| `catastrophic_alignment_or_bio` | 0.000 | 0.003 [0.000, 0.007] | -1.4 | AGREE |
| `taiwan_kinetic_rupture` | 6.415 | 6.120 [5.936, 6.303] | 0.76 | AGREE |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=2.7918, std=0.2543, param_var_share=36.4%): `rlvr_to_rd_generalization` (S_T=0.6913 [0.6192, 0.7744]), `algo_efficiency_rate` (S_T=0.1579 [0.1364, 0.1833]), `paradigm_ceiling` (S_T=0.0779 [0.0589, 0.0988])
- **ai_revenue_usd_b** (mean=640.2129, std=56.429, param_var_share=30.2%): `enterprise_overhead_mult` (S_T=0.4913 [0.439, 0.5563]), `algo_efficiency_rate` (S_T=0.3019 [0.2618, 0.3467]), `price_erosion_elasticity` (S_T=0.0637 [0.0545, 0.0739])
- **us_china_gap** (mean=0.6932, std=0.0718, param_var_share=21.1%): `paradigm_ceiling` (S_T=0.3623 [0.2883, 0.438]), `algo_efficiency_rate` (S_T=0.2467 [0.2138, 0.2857]), `enterprise_overhead_mult` (S_T=0.1002 [0.0859, 0.1168])
- **gw_energized** (mean=194.5033, std=9.9637, param_var_share=24.4%): `grid_fab_lead_friction` (S_T=0.7195 [0.6386, 0.809]), `credit_crunch_sensitivity` (S_T=0.0084 [0.0071, 0.0097]), `taiwan_base_hazard` (S_T=0.0031 [0.0023, 0.0042])
- **max_capex_drawdown** (mean=0.1852, std=0.047, param_var_share=9.5%): `credit_crunch_sensitivity` (S_T=0.2377 [0.2032, 0.2739]), `capex_saturation_level` (S_T=0.1211 [0.103, 0.1432]), `enterprise_overhead_mult` (S_T=0.0742 [0.061, 0.0896])
- **alignment_assurance** (mean=0.7759, std=0.0502, param_var_share=58.8%): `safety_defense_scaling` (S_T=0.9251 [0.8414, 1.0]), `algo_efficiency_rate` (S_T=0.0247 [0.0213, 0.0292]), `paradigm_ceiling` (S_T=0.0104 [0.0079, 0.013])
- **taiwan_rupture_prob** (mean=0.0633, std=0.0626, param_var_share=6.6%): `taiwan_base_hazard` (S_T=0.2047 [0.1602, 0.2549]), `safety_defense_scaling` (S_T=0.0019 [0.0, 0.0051]), `labor_displacement_elasticity` (S_T=0.001 [0.0, 0.0031])
- **broad_agi_prob** (mean=0.0, std=0.0, param_var_share=0.0%): N/A (near-zero variance)

---

## 5-Year Horizon (Q4 2026 → Q4 2031)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 0.81% (±15% cutoff band: `[0.12, 1.1, 10.96]%`) | **Cognitive AGI:** 0.29% | **Broad AGI Deployed:** 0.01% (±15% band: `[0.0, 0.01, 1.35]%`, Lag Gap: 0.28%) | **Taiwan Rupture:** 10.23%
- **Energized GW (P10/P50/P90):** `[213.4, 253.4, 294.3]` (Spread: `80.9 GW`) | **K-Gini (P10/P50/P90):** `[0.184, 0.199, 0.215]` | **Rollover Cliff Ever Active:** `85.5%` | **Catastrophic Direct:** `0.014%`

### BIC-GMM Regime Discovery (K=9, BIC=993189.6 | Discrete Attractors: 10.98% vs Continuous Bulk: 89.02%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **Bipolar US–China Parity** (`G_8`) | **21.76%** | 2.999 | $966.654B | 255.189 | 22.9% | 8.8% | 0.199 | 0.479 |
| 2 | `continuous_bulk` | **Continuous Baseline Manifold (Grinding Oligopoly)** (`G_9`) | **20.92%** | 3.256 | $1058.569B | 258.063 | 21.1% | 8.5% | 0.202 | 0.545 |
| 3 | `continuous_bulk` | **Architectural Scaling Plateau (Normal Tech) + Bipolar US–China Parity + Open-Weight Commoditization** (`G_1`) | **16.90%** | 2.764 | $870.612B | 251.517 | 25.4% | 8.9% | 0.195 | 0.443 |
| 4 | `continuous_bulk` | **Accelerated Frontier Scaling + US Frontier Lead + K-Shaped Labor Polarization** (`G_5`) | **16.03%** | 3.534 | $1161.307B | 262.665 | 19.4% | 7.8% | 0.206 | 0.628 |
| 5 | `continuous_bulk` | **US Frontier Lead** (`G_3`) | **13.40%** | 3.122 | $1012.191B | 258.929 | 22.3% | 8.2% | 0.2 | 0.585 |
| 6 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Transformer/Interconnect Grid Bottleneck** (`G_2`) | **3.48%** | 3.166 | $744.812B | 222.633 | 71.3% | 54.5% | 0.192 | 0.565 |
| 7 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Unregulated Racing Regime** (`G_4`) | **3.36%** | 3.133 | $862.532B | 243.067 | 37.8% | 25.8% | 0.199 | 0.526 |
| 8 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Broadly Absorbed Labor Transition** (`G_6`) | **3.33%** | 2.954 | $543.945B | 202.835 | 88.9% | 64.9% | 0.179 | 0.508 |
| 9 | `discrete_attractor` | **AL5 RSI / Frontier Breakout + US Frontier Lead + Closed-Weight Oligopoly Moat** (`G_7`) | **0.81%** | 4.776 | $1237.551B | 259.32 | 22.1% | 10.8% | 0.209 | 0.785 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=46.53%): When No single narrow parameter box isolates this regime -> regime density 46.5% (1.00x lift, 100.0% coverage)
- **`taiwan_silicon_stagflation`** (base=10.23%): When taiwan_base_hazard >= 0.017 -> regime density 12.0% (1.18x lift, 77.6% coverage)
- **`al5_rsi_breakout`** (base=0.76%): When algo_efficiency_rate >= 2.113 AND rlvr_to_rd_generalization >= 0.653 AND paradigm_ceiling >= 4.891 -> regime density 6.6% (8.60x lift, 60.0% coverage)
- **`broad_agi_deployed`** (base=0.02%): When No single narrow parameter box isolates this regime -> regime density 0.0% (1.00x lift, 100.0% coverage)
- **`normal_tech_plateau`** (base=54.61%): When algo_efficiency_rate <= 2.593 AND rlvr_to_rd_generalization <= 0.519 -> regime density 72.8% (1.33x lift, 68.8% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.015 [+0.013, +0.016] | +0.22% | -0.02% | -0.000 (noise) | +0.00% (noise) | $-1.0B |
| **do(Allied Fab & Grid Subsidy)** | +0.006 [+0.003, +0.008] | -0.02% | +0.15% | +0.000 (noise) | +0.00% (noise) | $+11.6B |
| **do(Compute Licensing Cap)** | -0.128 [-0.130, -0.126] | -0.17% | -1.51% | +0.025 | +0.00% (noise) | $-108.7B |
| **do(Mandatory Safety Eval Gate)** | -0.069 [-0.072, -0.067] | -0.20% | -0.85% | +0.091 | +0.00% (noise) | $-20.0B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.72%, `scaling_maximalist`=21.18%, `normal_tech_skeptic`=12.05%, `fast_takeoff`=13.39%, `geopolitical_decoupling`=17.14%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_gw_energized`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_us_ai_rd`, `mean_us_china_gap`, `rsi_activated_pct`, `broad_agi_pct`, `taiwan_ruptured_pct`, `capex_drawdown_35_pct`

### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.066%** | [0.053, 0.082] | 5 |
| `unipolar_asi_escape` | **0.000%** | [0.000, 0.000] | 5 |
| `systemic_credit_collapse` | **11.885%** | [10.994, 12.848] | 2 |
| `taiwan_kinetic_rupture` | **10.150%** | [9.275, 11.107] | 2 |

**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):

| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |
|---|---:|---:|---:|---|
| `catastrophic_alignment_or_bio` | 0.066 | 0.014 [0.005, 0.023] | 5.98 | DISAGREE |
| `taiwan_kinetic_rupture` | 10.150 | 10.230 [9.998, 10.462] | -0.17 | AGREE |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=3.2295, std=0.3812, param_var_share=54.1%): `rlvr_to_rd_generalization` (S_T=0.6088 [0.5412, 0.6853]), `algo_efficiency_rate` (S_T=0.1701 [0.1441, 0.1964]), `paradigm_ceiling` (S_T=0.0969 [0.0761, 0.1218])
- **ai_revenue_usd_b** (mean=1007.5721, std=106.4798, param_var_share=41.6%): `algo_efficiency_rate` (S_T=0.3122 [0.2713, 0.355]), `enterprise_overhead_mult` (S_T=0.2807 [0.249, 0.32]), `paradigm_ceiling` (S_T=0.13 [0.1041, 0.1601])
- **us_china_gap** (mean=0.5551, std=0.0815, param_var_share=30.8%): `paradigm_ceiling` (S_T=0.3358 [0.2751, 0.4008]), `enterprise_overhead_mult` (S_T=0.2392 [0.2048, 0.2777]), `algo_efficiency_rate` (S_T=0.1305 [0.1061, 0.156])
- **gw_energized** (mean=256.2246, std=16.394, param_var_share=28.6%): `grid_fab_lead_friction` (S_T=0.7902 [0.7075, 0.8762]), `credit_crunch_sensitivity` (S_T=0.0173 [0.0149, 0.02]), `taiwan_base_hazard` (S_T=0.0039 [0.0031, 0.0049])
- **max_capex_drawdown** (mean=0.2589, std=0.0521, param_var_share=9.7%): `capex_saturation_level` (S_T=0.2666 [0.2278, 0.3119]), `credit_crunch_sensitivity` (S_T=0.1887 [0.1603, 0.2219]), `taiwan_base_hazard` (S_T=0.0711 [0.056, 0.0881])
- **alignment_assurance** (mean=0.8709, std=0.0631, param_var_share=55.7%): `safety_defense_scaling` (S_T=0.9498 [0.8642, 1.0]), `algo_efficiency_rate` (S_T=0.037 [0.03, 0.0446]), `paradigm_ceiling` (S_T=0.016 [0.0123, 0.0206])
- **taiwan_rupture_prob** (mean=0.1067, std=0.0807, param_var_share=6.8%): `taiwan_base_hazard` (S_T=0.2969 [0.2427, 0.3581]), `espionage_leak_rate` (S_T=0.0012 [0.0, 0.0031]), `algo_efficiency_rate` (S_T=0.0006 [0.0, 0.0018])
- **broad_agi_prob** (mean=0.0004, std=0.0048, param_var_share=6.2%): N/A (near-zero variance)

---

## 10-Year Horizon (Q4 2026 → Q4 2036)
- **Rollouts (20k Micro-Coupled):** 65,536 | **RSI:** 14.96% (±15% cutoff band: `[5.12, 15.95, 47.31]%`) | **Cognitive AGI:** 17.22% | **Broad AGI Deployed:** 11.86% (±15% band: `[1.31, 11.85, 65.58]%`, Lag Gap: 5.37%) | **Taiwan Rupture:** 19.11%
- **Energized GW (P10/P50/P90):** `[318.6, 402.3, 478.2]` (Spread: `159.6 GW`) | **K-Gini (P10/P50/P90):** `[0.216, 0.244, 0.271]` | **Rollover Cliff Ever Active:** `99.98%` | **Catastrophic Direct:** `0.186%`

### BIC-GMM Regime Discovery (K=9, BIC=961933.9 | Discrete Attractors: 32.32% vs Continuous Bulk: 67.68%)
| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Multilateral Compute Governance + Populist Backlash & Regulatory Drag** (`G_4`) | **18.01%** | 3.506 | $1447.971B | 398.856 | 34.0% | 16.5% | 0.242 | 0.238 |
| 2 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Low-Friction Enterprise Diffusion + Unregulated Racing Regime** (`G_5`) | **13.76%** | 3.549 | $1598.68B | 427.97 | 32.9% | 16.7% | 0.247 | 0.298 |
| 3 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + Unregulated Racing Regime** (`G_6`) | **13.04%** | 3.522 | $1247.293B | 344.431 | 69.2% | 20.0% | 0.227 | 0.316 |
| 4 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Architectural Scaling Plateau (Normal Tech) + Open-Weight Commoditization** (`G_8`) | **12.57%** | 3.175 | $1331.464B | 403.141 | 35.2% | 16.2% | 0.235 | 0.216 |
| 5 | `continuous_bulk` | **Debt-Rollover Cliff & Credit Contagion + Multilateral Compute Governance + Populist Backlash & Regulatory Drag** (`G_1`) | **12.27%** | 3.981 | $1544.316B | 394.864 | 33.5% | 17.6% | 0.25 | 0.295 |
| 6 | `continuous_bulk` | **BTM Gas/SMR Grid Unlock + Low-Friction Enterprise Diffusion** (`G_9`) | **11.07%** | 3.767 | $1759.242B | 431.031 | 31.3% | 11.6% | 0.25 | 0.285 |
| 7 | `discrete_attractor` | **Debt-Rollover Cliff & Credit Contagion + Broad Deployed AGI Transition + Closed-Weight Oligopoly Moat** (`G_3`) | **10.81%** | 4.543 | $1846.104B | 429.955 | 30.9% | 14.6% | 0.257 | 0.38 |
| 8 | `discrete_attractor` | **Taiwan Dual-Channel Silicon Rupture & Stagflation + Debt-Rollover Cliff & Credit Contagion + AL5 RSI / Frontier Breakout** (`G_2`) | **5.11%** | 4.336 | $1535.546B | 332.819 | 70.4% | 15.0% | 0.231 | 0.452 |
| 9 | `discrete_attractor` | **Debt-Rollover Cliff & Credit Contagion + Broad Deployed AGI Transition + Eroded Alignment Margin** (`G_7`) | **3.36%** | 5.825 | $2033.525B | 396.859 | 40.7% | 14.4% | 0.264 | 0.628 |

### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)
- **`capex_bust_or_credit_cliff`** (base=54.93%): When capex_saturation_level >= 1106.683 -> regime density 61.0% (1.11x lift, 79.6% coverage)
- **`taiwan_silicon_stagflation`** (base=18.41%): When taiwan_base_hazard >= 0.018 -> regime density 21.7% (1.18x lift, 71.4% coverage)
- **`al5_rsi_breakout`** (base=15.05%): When algo_efficiency_rate >= 2.136 AND rlvr_to_rd_generalization >= 0.628 AND paradigm_ceiling >= 4.391 -> regime density 67.6% (4.49x lift, 40.6% coverage)
- **`broad_agi_deployed`** (base=11.85%): When algo_efficiency_rate >= 2.280 AND rlvr_to_rd_generalization >= 0.544 AND paradigm_ceiling >= 5.152 -> regime density 48.0% (4.05x lift, 33.6% coverage)
- **`normal_tech_plateau`** (base=46.1%): When algo_efficiency_rate <= 2.593 AND rlvr_to_rd_generalization <= 0.444 -> regime density 75.3% (1.63x lift, 60.5% coverage)

### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)
| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |
|---|---:|---:|---:|---:|---:|---:|
| **do(Strict Export Controls)** | +0.006 [+0.005, +0.008] | +0.17% | +0.12% | -0.000 (noise) | -0.02% (noise) | $-0.8B |
| **do(Allied Fab & Grid Subsidy)** | +0.009 [+0.007, +0.011] | +0.05% | +0.10% | -0.001 (noise) | +0.00% (noise) | $+14.5B |
| **do(Compute Licensing Cap)** | -0.102 [-0.105, -0.099] | -0.15% | -14.28% | +0.024 | -0.27% | $-197.8B |
| **do(Mandatory Safety Eval Gate)** | -0.050 [-0.052, -0.048] | +0.02% | -5.52% | +0.031 | -0.27% | $-40.6B |

### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)
- **ESS Ratio by Worldview:** `empirical_baseline`=71.36%, `scaling_maximalist`=21.29%, `normal_tech_skeptic`=11.82%, `fast_takeoff`=13.41%, `geopolitical_decoupling`=17.56%
- **Worldview-Invariant (rel spread <= 0.25):** `mean_ai_revenue_usd_b`, `mean_gw_energized`, `capex_drawdown_35_pct`, `mean_alignment`, `mean_k_gini`
- **Prior-Sensitive (rel spread > 0.25):** `mean_us_ai_rd`, `mean_us_china_gap`, `rsi_activated_pct`, `broad_agi_pct`, `taiwan_ruptured_pct`

### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)
| Tail Event | Prob (%) | 95% CI (%) | Levels |
|---|---:|---:|---:|
| `catastrophic_alignment_or_bio` | **0.264%** | [0.219, 0.317] | 4 |
| `unipolar_asi_escape` | **0.024%** | [0.019, 0.030] | 5 |
| `systemic_credit_collapse` | **35.675%** | [34.221, 37.191] | 1 |
| `taiwan_kinetic_rupture` | **19.510%** | [18.322, 20.775] | 2 |

**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):

| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |
|---|---:|---:|---:|---|
| `catastrophic_alignment_or_bio` | 0.264 | 0.186 [0.153, 0.219] | 2.57 | DISAGREE |
| `taiwan_kinetic_rupture` | 19.510 | 19.110 [18.809, 19.411] | 0.62 | AGREE |

### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)
- **us_ai_rd** (mean=3.9362, std=0.646, param_var_share=68.9%): `rlvr_to_rd_generalization` (S_T=0.6502 [0.562, 0.756]), `paradigm_ceiling` (S_T=0.202 [0.1585, 0.252]), `algo_efficiency_rate` (S_T=0.1558 [0.1274, 0.1901])
- **ai_revenue_usd_b** (mean=1612.0173, std=176.7602, param_var_share=42.5%): `paradigm_ceiling` (S_T=0.4129 [0.3367, 0.5014]), `algo_efficiency_rate` (S_T=0.3048 [0.2558, 0.3635]), `rlvr_to_rd_generalization` (S_T=0.147 [0.1145, 0.1842])
- **us_china_gap** (mean=0.3061, std=0.085, param_var_share=36.0%): `enterprise_overhead_mult` (S_T=0.3568 [0.2918, 0.4362]), `paradigm_ceiling` (S_T=0.3448 [0.2617, 0.4329]), `rlvr_to_rd_generalization` (S_T=0.2906 [0.2178, 0.3705])
- **gw_energized** (mean=407.2733, std=35.6373, param_var_share=36.0%): `grid_fab_lead_friction` (S_T=0.816 [0.7386, 0.8895]), `credit_crunch_sensitivity` (S_T=0.0296 [0.0247, 0.0347]), `labor_displacement_elasticity` (S_T=0.0119 [0.0101, 0.014])
- **max_capex_drawdown** (mean=0.4199, std=0.0529, param_var_share=10.8%): `capex_saturation_level` (S_T=0.4157 [0.3604, 0.4798]), `taiwan_base_hazard` (S_T=0.1254 [0.1008, 0.1524]), `credit_crunch_sensitivity` (S_T=0.0851 [0.0709, 0.1008])
- **alignment_assurance** (mean=0.9247, std=0.053, param_var_share=32.1%): `rlvr_to_rd_generalization` (S_T=0.7078 [0.5144, 0.9795]), `algo_efficiency_rate` (S_T=0.3399 [0.232, 0.4708]), `safety_defense_scaling` (S_T=0.2832 [0.2008, 0.3858])
- **taiwan_rupture_prob** (mean=0.1972, std=0.1124, param_var_share=8.0%): `taiwan_base_hazard` (S_T=0.4222 [0.3557, 0.5016]), `cyber_offense_asymmetry` (S_T=0.0075 [0.0037, 0.0121]), `safety_defense_scaling` (S_T=0.0057 [0.0034, 0.0084])
- **broad_agi_prob** (mean=0.2104, std=0.2397, param_var_share=34.6%): `algo_efficiency_rate` (S_T=0.4771 [0.4019, 0.5624]), `paradigm_ceiling` (S_T=0.373 [0.2973, 0.4508]), `rlvr_to_rd_generalization` (S_T=0.2958 [0.236, 0.3533])
