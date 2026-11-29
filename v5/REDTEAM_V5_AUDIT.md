# `v5` Adversarial Red-Team Audit & Resolution Log (`REDTEAM_V5_AUDIT.md`)

An independent two-track adversarial review (JAX/ML & Statistical Audit + Macroeconomics/Physics Realism Audit + Numerical Forward-Trajectory Probe) audited the Phase 1 `v5` codebase and uncovered **29 verified bugs and realism flaws** (6 `CRITICAL`, 12 `HIGH`, 9 `MEDIUM`, 2 `LOW`). All 29 have been resolved in Phase 3.

---

## Summary of Audited Issues & Phase 3 Resolutions

### CRITICAL (6)
1. **`_fit_diag_gmm_em` Guaranteed JAX `ConcretizationTypeError` (`clustering_and_sobol.py`)**
   - *Bug:* Decorated with `static_argnums=(2, 3)` but invoked with keyword `max_iter=45`, causing JAX to trace `max_iter` inside `jax.lax.scan`.
   - *Fix:* Switched to `static_argnames=("k", "max_iter")`.
2. **Unscrambled 28-D Halton Sequence Perfect `r = +1.0` Collinearity (`clustering_and_sobol.py`)**
   - *Bug:* High primes (`89..107`) never wrapped in `smoke` (`n_base=64`), making `B[:, 9..13]` perfectly collinear and violating Saltelli independence.
   - *Fix:* Replaced with Owen/Cranley-Patterson scrambled stratified Latin Hypercube QMC with independent per-column permutations.
3. **Untrained Random Intervention Weights Corrupt "Naive" Counterfactual & Aliased Policy Obs (`sfc_physics.py`, `marl_selfplay.py`, `counterfactuals.py`)**
   - *Bug:* `PolicyIntervention` summed 4 fields into 2 channels (`obs[24:26]`) that were `0.0` throughout Stage 2 training, leaving `w1[24:26, :]` at random orthogonal init and scrambling baseline policies during naive counterfactual evaluation.
   - *Fix:* Un-aliased all 4 channels (`OBS_DIM = 32`), zero-initialized `w1[24:28, :]`, and separated `obs_intervention = no_intervention()` from `env_intervention = interv` for naive counterfactuals.
4. **2022–2026 Calibration Misses & Post-2026 Runaway Regimes (`sfc_physics.py`, `config.py`)**
   - *Bug:* Numerical probe revealed Q16 `ai_revenue=$333B` vs `$245B`, `displacement=6.2%` vs `3.5%` (slamming into `45%` cap by 2033), `hbm_adequacy=0.94` vs `0.76` (pinned at `0.28` floor 2028–2036), `q16_shortfall=0 GW` vs `13 GW` (`gw_demand` exploding to `880 GW`), and `capex` hitting `$3,200B` cap.
   - *Fix:* Added scarcity-responsive HBM supply, equilibrium-tracking `gw_demand`, velocity-coupled `displacement_rate` with `0.072` reabsorption, re-calibrated 2-stage capex S-curve and revenue/adoption equations, and aligned `initial_state_2022_q4()` `gw_pipeline` & `core_fcf_annual`. Numerically verified via forward probe!
5. **Inverted Debt-Rollover Cliff & Micro Heterogeneity Collapse (`sfc_physics.py`, `contagion_network.py`)**
   - *Bug:* Fired falsely in Q1 2023 (`ai_debt=$40B`) because `solvency_deficit` lacked leverage gating; remained dead (`0.00`) post-2026 even after Taiwan rupture; and `contagion_network.py` applied unweighted `0.48 * macro.refinancing_cliff_stress`, tripping 100% of safe lenders in lockstep.
   - *Fix:* Gated `raw_refi_index` by `lev_gate = sigmoid((leverage - 0.62) * 6.5)`, strengthened nominal rate sensitivity, re-centered at `0.26`, and weighted `node_rollover_pressure` by node leverage and `credit_is_neocloud`.
6. **Dual-Channel Taiwan Order-of-Operations Bug, Double-Counting Violation & China Follower Lock (`sfc_physics.py`)**
   - *Bug:* `wafer_tsmc *= 0.16` executed before `us_compute_avail`, halving the Channel A hit; `grid_policy_push -= 0.20 * taiwan_trade_shock` leaked Taiwan shock into `gdp_energy_drag_pct`; and `cap_china_sovereign` lacked autonomous domestic compute scaling and China→open-weight spillover.
   - *Fix:* Computed pre-rupture TSMC dependency share before reducing `wafer_tsmc`, removed `taiwan_trade_shock` from `grid_policy_push` (strict orthogonality), added autonomous Chinese compute-driven capability progress, and wired `a_cn[1]` / `cap_china` into `cap_open_global`.

### HIGH (12)
7. **Confounded `do()` ATE (Horizon & Optimizer Drift) (`counterfactuals.py`):** Added matched `control_adapted_pop` fine-tuned under `no_intervention()` at the same horizon/schedule and logged `placebo_drift`.
8. **Blind Backtest 2x Precision Bug, Naive OLS SE Bug & Framing (`calibration.py`):** Fixed constant `step_weight = 0.25`, `ddof=2` + true OLS prediction SE + noise floor, sampled external priors during blind rollout, and framed Stage 1B accurately as an in-model parameter-only temporal holdout.
9. **`jnp.clip` Dirac Boundary Spikes (`calibration.py`, `clustering_and_sobol.py`):** Replaced all clipped normals with exact `jax.random.truncated_normal` and added strict-inequality boundary peeling in `_prim_box_search`.
10. **Au & Beck Subset Simulation Bias, Wald CI & Terminal-Only `g2` (`mcts_and_tails.py`, `config.py`):** Enforced exact `n_per_level = n_keep * chain_len`, empirical `p_lvl`, data-estimated chain correlation `1 + gamma_k`, true log-normal 95% CIs (including `corr_mult` in zero-hit upper bound), and added `max_credit_spread_bps` / `max_refinancing_cliff` to `MacroState`.
11. **Explorer Dropped 5/9 Worldview Overrides & Ignored Target `std` (`ledger_and_explorer.py`, `explorer/index.html`):** Exported all 9 overridden parameters with full `(target_mean, target_std)` and mixture proposal metadata; updated browser IS to use exact Gaussian log-ratios for both mean and std and resync untouched sliders on horizon change.
12. **Sobol Uniform `[P02, P98]` Distortion, Shared `yA`/`yB` CRN & Legacy Key Shape (`clustering_and_sobol.py`):** Mapped QMC uniforms through empirical marginal quantiles, used independent `crn_keys_B` for `yB`, and replaced `.reshape(..., 2)` with `jax.random.split(base_key, (n_base, replicates))`.
13. **NashConv Discounting/Entropy/Warm-Start Bias (`marl_selfplay.py`):** Evaluated `j_base` and `j_br` with exact `gamma`-discounted returns, annealed BR entropy toward `0.002`, and compared both warm-started and fresh-init best-responders.
14. **Stock-Flow Leak in `hyperscaler_net_fcf` (`sfc_physics.py`):** Subtracted `debt_service` from `hyperscaler_net_fcf`.
15. **Worldview IS `0.07%` ESS Collapse (`calibration.py`, `clustering_and_sobol.py`, `run_v5.py`):** Added defensive mixture proposal sampling (60% active worldview + 10% each of the other 4 worldviews) during Stage 3A with exact mixture log-density importance weights and explicit `<5%` ESS guard!
16. **Non-Binding `Broad AGI` Gate, Paradigm Jump Triple-Counting & `post_2026_branch` Leakage (`sfc_physics.py`):** Removed free `0.18` readiness intercept (raising threshold to `0.50`), removed flat `+0.22*pjump_event`, and changed `post_2026_branch` to `(next_year > 2026.80).astype(jnp.float32)`.
17. **Train–Eval Shift (`micro_feedback=None`) & Action Temperature Mismatch (`sfc_physics.py`, `config.py`, `run_v5.py`, `mcts_and_tails.py`):** Added lightweight analytical micro-default & K-Gini surrogate inside `step_quarter` when `micro_feedback is None`, and standardized `EVAL_ACTION_TEMP = 1.0` across all stages.
18. **Asymmetric `btm_fast_gw` Upward Bias (`sfc_physics.py`):** Symmetrized behind-the-meter unlock vs. moratorium/transformer cancellation around `grid_regime_state = 0`.

### MEDIUM & LOW (11)
19. **SMC Final Step Over-Tempering (`calibration.py`):** Computed `actual_db = beta_next - beta` before weighting `log_w`.
20. **Calibration Diagnostics / `--stage eval` Reload Mismatch (`calibration.py`, `run_v5.py`):** Namespaced results under `v5/results/<worldview>/`, loaded saved `posterior_particles_14d.npy`, and reported both calibrated SMC and worldview-effective summaries.
21. **GMM Centered Variance & Genuine Entropy Separation (`clustering_and_sobol.py`):** Replaced `z2 - 2*z*mu + mu2` with centered `(Z - mu)^2` computation and computed true normalized posterior responsibility entropy for discrete-vs-bulk separation.
22. **MCTS `vals_hist[4]` & Paired CRN (`mcts_and_tails.py`):** Evaluated post-Year-1 continuation critic value and paired CRN keys across all forks.
23. **`score_ledger.py` CRPS `+2.04%` Inflation & Empty-Actuals Zero-Brier (`scripts/score_ledger.py`):** Integrated pinball loss cleanly over `[0, 1]` without `/ 0.98` inflation and returned `None` when `event_scores` is empty.
24. **Dead/Dominated MARL Actions (`sfc_physics.py`):** Wired `a_open[1]`, `a_mid[2]`, `a_gov[1]`, `a_mid[3]`, and `a_cn[1]` cleanly into physics and rewards.
25. **Micro-Contagion Q0→Q1 Discontinuity & Missing Layer-2 Churn (`contagion_network.py`, `config.py`):** Aligned initial `micro_gini_labor_stress = 0.16`, multiplied `disp_pressure` by `micro.labor_employed`, and added macro recession/pilot churn to Layer 2 `ent_adopted`.
26. **`total_rollouts` Denominator Mismatch (`run_v5.py`):** Computed all milestone statistics directly from `[:total_rollouts]` truncated arrays.


## Round 2: Post-Deployment Forensic Realism Audit (9 Artificial-Bias Bugs Fixed in `v5.2`)
Triggered by auditing live `--preset full` GPU outputs for structural distortions (strictly separating artificial bias bugs from genuine emergent dynamics):
27. **T=0 Balance-Sheet Discontinuity & Zero-Capacity Anti-Capex Trap (`config.py`, `sfc_physics.py`):** Eliminated the 16x Stage-1-to-Stage-2 `circular_financing_stock` jump (`$900B` -> `$260B`, capex-linked build), aligned Q4 2026 `nominal_rf` to `4.70%` near Taylor equilibrium, billed only AI-attributable DC power (`max(10, gw - 40) GW`) to AI ROI, raised `physical_ceil` so `$800B-$980B` capex ships marginal GPUs, added a smooth CES serving-capacity constraint (`serving_cap_rev`) on `ai_revenue_annual`, and fixed the inverted `w_fomo` penalty sign on `power_shortfall` in `r_fin`.
28. **Unilateral Treaty Ratchet & `r_gov` Asymmetry (`sfc_physics.py`):** Required US government leadership and Chinese reciprocity (`cn_reciprocity`), added realistic treaty decay (`0.960`) plus war/espionage abrogation, fixed `r_gov` GDP double-scaling, scaled catastrophe/Taiwan penalties by `w_safe`, and added `us_political_stance` alignment costs (10yr treaty rate dropped from artificial `79.4%` to `7.4%`; `hubristic_fomo_race` regulators now pick `deregulate_accelerate` #1).
29. **China `3.8x` Wafer Multiplier, Additive Double-Dipping & `a_cn[0]` Collapse (`sfc_physics.py`):** Removed the artificial `3.8x` domestic wafer multiplier, replaced additive double-dipping with clean autonomous domestic compute+algo scaling + open-weight diffusion + espionage, added export-control friction to `new_china_fab`, added fiscal diversion cost (`+0.18`) to `a_cn[0]`, removed the arbitrary `wafer_china_domestic` stock bribe in `r_cn`, and gave `a_cn[1]`/`a_cn[3]` realistic strategic mechanics (all 4 `china_state_stack` actions now active).
30. **Hardcoded `a_open[1]` Reward Bribe (`sfc_physics.py`):** Removed the direct `+0.22 * governance_bindingness` action bribe in `r_open` and wired `a_open[2]` (edge power/HBM efficiency) and `a_open[3]` (vertical agent adoption/churn reduction) directly into physical/economic dynamics (zero dead-action collapse across all 5 MARL seeds).
31. **Construction Queue Immunity to War & Credit Freezes (`sfc_physics.py`):** Added `exec_completion_mult` project-cancellation/mothballing drag on `gw_pipeline[0]` during financial jumps, rollover cliffs, and Taiwan trade shocks (Taiwan rupture now lowers energized GW by 8–32 GW instead of raising it).
32. **Self-Vanishing `do(Mandatory Safety Eval Gate)` Throttle (`sfc_physics.py`):** Added fixed red-teaming/audit compliance lag (`0.45 + 0.55*(1 - alignment)`) alongside conditional alignment holds, moderated free `safety_focus`/`align_gain` buffs, and removed free `treaty_prob` bonus (10yr `do(Safety Gate)` now shows genuine safety-vs-speed tradeoff: `RSI -3.88%`, `Revenue -$112.5B`, `Alignment +0.404`).
33. **Inverted Zipf Credit Hub Indexing & Missing Layer 2 Recession Churn (`contagion_network.py`):** Flipped Zipf hub ranks so systemic lenders (not fragile neoclouds) are high-degree hubs, replaced with-replacement categorical sampling with Gumbel top-k without replacement, and added `macro_output_gap` + `credit_spread_bps` recession churn to Layer 2.
34. **Cyber-to-Taiwan Cross-Excitation & 2x `hawkes_geopol` Init (`config.py`, `sfc_physics.py`):** Set initial `hawkes_geopol = 0.005` (matching `2.0%/yr` prior), centered `geopol_tension` multiplier at `1.0` for Q4 2026 baseline, and reduced `cyb_jump -> hawkes_geo` spillover 10x (`0.015` -> `0.0015`) so Taiwan rupture (`6.3% / 10.5% / 20.7%`) is cleanly driven by `taiwan_base_hazard`.
35. **Subset Simulation `g1` Proxy Misalignment, Zero-Hit CI & MCTS Fork Labels (`mcts_and_tails.py`):** Replaced additive `g1` proxy with a conjunctive `min(us_m/7.0, lead/0.85)` bottleneck score (`unipolar_asi_escape` cleanly resolved at `1.257%`), anchored zero-hit Rule-of-Three upper bounds to actual achieved prefix probability `prob_prefix`, and aligned MCTS fork labels to exact agent-action overrides.
