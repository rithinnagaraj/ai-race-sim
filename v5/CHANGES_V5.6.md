# v5.5 – v5.7 Change Log

Branch `v5.4-hardening`, building on v5.4 ([CHANGES_V5.4.md](CHANGES_V5.4.md)). Unlike v5.4, every change here was **run on the GPU VM** (NVIDIA L4): pytest (14 tests) and `scripts/test_v5_physics.py` (11 tests) pass, and the full preset was re-run.

## Why

The v5.4 full run showed:

1. Trained agents still failed the history-consistency gate (Q4-2026 capex $399B against a target of $800B).
2. The catastrophe estimates from subset simulation and from direct Monte Carlo disagreed (|z| between 2.6 and 3.7).
3. The capex calibration series was hand-typed.

Sourcing it from company filings showed that real Big-5 capex **accelerated** to a ~$949B run-rate by 2026-Q3, while the model's hard-coded S-curve could only decelerate.

## v5.5

| Change | Why | Where |
|---|---|---|
| Fork tree, subset simulation and Sobol now start from the **same sampled Q4-2026 initial-state pool** as the main sweep. For the tails and forks, state = `pool[p_idx % n_init]`, so the subset-simulation MCMC refreshes the state together with the particle. | They previously started from the fixed anchor state, so the rare-event cross-check compared different setups. | `mcts_and_tails.py` (`_run_batch_with_fork`, `run_all_gpu_subset_simulations`), `clustering_and_sobol.py` (`run_gpu_sobol_sensitivity`), `run_v5.py` call sites |
| New `validation/tune_behavior_prior.py`: trains the full population for each (KL start, KL end, historical frequency) setting and reports the continuity gate. | Chooses the behaviour-prior strength by a documented, reproducible search instead of by hand. | `v5/validation/tune_behavior_prior.py` |

## v5.6

| Change | Why | Where |
|---|---|---|
| **Sourced capex data.** `data/big5_capex_quarterly_sourced.csv` holds 75 company-quarters (MSFT, GOOGL, AMZN, META, ORCL; 2023-Q1 to 2026-Q3), each with a source URL and a quality tag (`primary` / `secondary` / `derived` / `derived_split`). `data/build_capex_series.py` rebuilds the calibration column as 4 × the Big-5 quarterly total, with a `capex_status` flag. 2026-Q4 is not reported yet and carries 2026-Q3 forward. | The hand-typed series was too high in 2023–24 (e.g. $200B vs $149B in 2023-Q2) and too low in 2026 ($755B vs $949B in 2026-Q3). | `v5/data/` |
| **`capex_saturation_level` is now the 7th fitted parameter** (prior $700–3,500B, mean $1,400B). It replaces the hard-coded 920 in the capex S-curve. | With 920 fixed, capex growth had to decline above ~$1T/yr, which biased every forecast toward a capex fall. | `config.py` (`SMC_PARAM_NAMES`, `PARAM_PRIOR_SPEC`, `Params`), `sfc_physics.py` capex block |
| Q4-2026 anchor capex 800 → 950 (latest observed run-rate). The calibration check targets for capex (Q8 = $334B, Q16 = $949B) and the continuity targets are now read from the data file. | Consistency with sourced data | `config.py`, `calibration.py` |
| Behaviour prior set to **KL 0.50 (constant), historical episodes every update**, chosen by the sweep below. | Closest to history among the settings tested | `config.py` |
| Tests and verifier updated to 15 parameters (7 fitted + 8 external). | Schema change | `v5/tests`, `scripts/` |

### Behaviour-prior sweep (full preset, sourced data)

| KL | Historical episodes | Gate | Targets in band | log(capex/target) | Capex P50 (target $949B) |
|---:|---|---|---:|---:|---:|
| 0.30 | every 2 updates | CONSISTENT | 6/7 | −0.31 | $699B |
| 0.40 | every update | CONSISTENT | 7/7 | −0.20 | $774B |
| **0.50** | **every update** | **CONSISTENT** | **7/7** | **−0.15** | **$814B** |

On the earlier hand-typed data, 0.30 → 0.05 (the v5.4 default) failed at −0.70, and 0.30 → 0.15 failed at −0.43.

### Parameter recovery (20 synthetic truths)

| Parameter | 90% coverage | Posterior/prior SD | Status |
|---|---:|---:|---|
| algo_efficiency_rate | 1.00 | 0.66 | identified |
| enterprise_overhead_mult | 0.90 | 0.87 | identified (weakly) |
| grid_fab_lead_friction | 0.95 | 0.44 | identified |
| price_erosion_elasticity | 1.00 | 0.88 | identified (weakly) |
| china_indigenization_rate | 1.00 | 0.92 | **not identified** |
| labor_displacement_elasticity | 0.95 | 0.76 | identified |
| capex_saturation_level | 0.80 | 0.82 | identified (weakly; RMSE 1.1 prior SD) |

### Calibration on sourced data

- **Checks:** 9 of 10 targets fall inside the 90% predictive band. The exception is 2024-Q4 capex: the model gives $465B against a real $334B. The real path was flat in 2023 and then accelerated; the S-curve grows fastest early. This is a known structural limitation.
- **Fitted saturation:** $1.36T (90% interval $0.81–2.05T).
- **Backtest (fit on 2023–24, scored on 2025–26):**
  - Capex alone beats every baseline (CRPS skill +0.52 vs linear trend, +0.41 vs random walk with drift, +0.66 vs no-change).
  - Averaged over all 8 series, the model is slightly **worse** than simple baselines (−0.07 vs linear trend, −0.04 vs random walk with drift). The other 7 series are still unsourced estimates.

## Full-run results (v5.6, L4 GPU)

Details: [`results/empirical_baseline/v5_emergent_report.md`](results/empirical_baseline/v5_emergent_report.md).

| Item | v5.3 | v5.4 | **v5.6** |
|---|---:|---:|---:|
| Agents' Q4-2026 capex on history replay | $92B (target 800) | $399B (target 800) | **$814B (target 949)** |
| Continuity gate | n/a | INCONSISTENT | **CONSISTENT (7/7)** |
| 12m capex P50 [P10, P90] | $566B | $679B [529, 902] | **$1,015B [804, 1,153]** |
| 24m capex P50 | $469B | $670B | **$1,095B** |
| 10y Broad AGI | 64.1% | 50.8% | **20.4%** |
| 10y RSI | 45.4% | 37.6% | **20.7%** |
| 10y catastrophe | 0.49% | 1.29% | **0.33%** |
| 10y systemic credit collapse | 1.0% | n/a | **35.7%** (see LIMITATIONS §13) |
| Exploitability (best-response gain) | 0.04–0.06 SD, "PASS" | 0.34–0.42 SD | **0.87–1.16 SD** (agents are behaviour-anchored, not an equilibrium) |
| Catastrophe cross-check (subset sim vs direct) | n/a | disagree at 3/5/10y | **agree 3y & 10y; disagree 5y** |

How to read this:
- The **near-term capex ledger now matches external expectations** (IMF/LSEG about $1T for 2027) instead of forecasting a decline. That decline was an artefact of the agents' capex cuts and the hard-coded S-curve.
- **10-year AGI and RSI fell sharply** because the agents now behave close to the calibrated heuristic. The ablations show the learned strategic layer adds about 6–8 points on top of heuristic behaviour (heuristic agents: AGI 11.9%, RSI 15.0%).
- **Credit-stress outcomes rose sharply** because sourced capex is far above the model's revenue. This is a conditional result; see [LIMITATIONS.md](LIMITATIONS.md) §13.

---

## v5.7: disclosed AI revenue, exponential revenue equation, forward-looking ROI

| Change | Why | Where |
|---|---|---|
| `ai_revenue_annual` redefined as the **disclosed OpenAI + Anthropic revenue run-rate** ($1.7B in 2023-Q4 to ~$130B in 2026-Q3). It is log-interpolated between disclosures, unobserved quarters (2023-Q1–Q3) are masked, and it is fitted in log space (log SD 0.35). | The v5.6 series ($50B in 2023-Q4, $225B in 2026-Q3) was 2–30× above anything companies disclose. | `data/historical_2022_2026.csv` (`revenue_status`), `data/ai_revenue_disclosures_sourced.csv`, `config.py` (`LOG_SCALE_SERIES`), `calibration.py` likelihood |
| Revenue target = `ai_rev_level × exp(ai_rev_cap_elasticity × (capability − 2.15)) × adoption factor`, capped by GPU serving capacity. **Two new fitted parameters** (9 fitted in total). | Disclosed revenue grew about 75× while capability rose about 1.6 index points. The old polynomial form could not grow that fast. | `sfc_physics.py` revenue block, `config.py` |
| **Forward-looking ROI:** `roi_coverage` = revenue × exp(clip(4 × smoothed quarterly growth, −1, 1.5)) / required revenue, with new state `ai_revenue_growth`. | Current revenue covers only ~0.33 of the capex burden while credit is calm: markets price expected growth. Stress now arises from a growth slowdown instead of fixed current-revenue thresholds. | `sfc_physics.py` `compute_diagnostics`, `config.py` (`FORWARD_ROI_*`) |
| The backtest handles masked quarters and scores log-scale series in log space for the model **and** the baselines. The recovery harness mirrors the mask and uses multiplicative noise. | Fair comparison with exponential trends | `calibration.py`, `validation/param_recovery.py` |
| Fix: ablation runs always copy the current base run's calibration and policies. | Copying "only if missing" reused committed v5.6 files (15 parameters) in v5.7 ablations (17 parameters). | `run_v5.py` |

### v5.7 full-run results vs v5.6

| Item | v5.6 | **v5.7** |
|---|---:|---:|
| Continuity gate (capex / revenue log-ratio) | CONSISTENT (−0.15 / −0.13 vs a 2–30× inflated revenue target) | **CONSISTENT (−0.09 / +0.07 vs disclosed revenue)** |
| Parameters identified (recovery) | 6/7 | 7/9 (`enterprise_overhead_mult` and `china_indigenization_rate` not) |
| 12m capex P50 | $1,015B | $1,190B |
| 12m AI revenue P50 | $305B (old concept) | $323B (disclosed concept, from ~$130B today) |
| 10y systemic credit collapse | 35.7% | **~5%** |
| 10y Broad AGI / RSI | 20.4% / 20.7% | 16.2% / 21.7% |
| Agents' contribution to 10y AGI (full vs heuristic) | +8.5 pp | +3.5 pp |
| Exploitability (best-response gain) | 0.87–1.16 SD | 0.60–0.87 SD |
| Backtest vs random walk with drift (mean, all series) | −0.04 | −0.07 (log-linear trend beats the model on revenue) |
| Catastrophe cross-check | agree 3y & 10y | agree 10y; disagree 3y/5y (both < 0.03%) |

How to read this:
- Tying revenue to disclosures **removed the inflated revenue assumption** and, through forward-looking ROI, **cut systemic credit collapse from ~36% to ~5%**. That figure is now governed by the judgement constants of the forward-ROI block (LIMITATIONS §13).
- The learned agents now change the long-run outcomes only modestly relative to heuristic behaviour.
- The backtest did not improve: a log-linear trend still forecasts revenue better.
