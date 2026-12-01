# Limitations (v5.6)

This engine is a **scenario and policy-exploration model**, not a calibrated forecaster of long-run AI outcomes. The items below are what a reviewer should know. Each one says what was measured and where to find it.

## A. Data

1. **Only one of the eight calibration series is sourced.**
   - `capex_annual` comes from company filings ([`data/big5_capex_quarterly_sourced.csv`](data/big5_capex_quarterly_sourced.csv)). Even so, 21 of its 75 company-quarters are `secondary` or `derived_split` and should be re-checked against primary filings.
   - The other seven series (`gw_energized`, `ai_revenue_annual`, `log_token_price`, `us_code_math`, `hbm_adequacy`, `us_open_gap`, `displacement_rate`) are still author estimates without per-value citations.
   - Three of them are model-scale indices with no external unit.
2. **2026-Q4 is a nowcast.** It carries the 2026-Q3 capex run-rate forward, because Q4 was not reported when the data were compiled (2026-12-01).
3. **The AI revenue series is far above disclosed direct AI revenue.** Disclosures compiled in [`data/ai_revenue_disclosures_sourced.csv`](data/ai_revenue_disclosures_sourced.csv) give a non-double-counted run-rate for labs plus hyperscalers. The central case treats 50% of hyperscaler AI revenue as non-overlapping with lab revenue, which is an assumption.

   | Quarter | Model series | Disclosed (floor / central / high) |
   |---|---:|---|
   | 2023-Q4 | $50B | $1.6 / 1.6 / 2.0B |
   | 2024-Q4 | $95B | $6.5 / 13 / 19.5B |
   | 2025-Q4 | $168B | $29 / 29 / 30B |
   | 2026-Q3 | $225B | $105 / 128 / 150B |

   Disclosed revenue grew about 60× in three years; the model series grew about 5×. The model's `ai_revenue_annual` is a broader, loosely defined "AI-attributable" concept, and its equations cannot reproduce 60× growth with any single scale factor. Sourcing this series properly requires a **redesigned revenue equation** (e.g. driven by compute or capability), which is left for future work. Implication: revenue-dependent results (ROI coverage, credit stress, ledger revenue) should be read as conditional on the model's revenue concept. If direct disclosed revenue is the right concept, the real gap between capex and revenue is wider than modelled, so the credit-stress results would be *more* severe.
4. **`gw_energized` is a total-data-centre concept** (~105 GW at end-2026). It is not comparable to AI-only estimates such as Epoch AI's (~30 GW at end-2025). Until the definition is fixed and sourced, power forecasts should not be compared directly with AI-only external figures.

## B. Calibration and validation

5. **Seven parameters are fitted from 16 quarters**, and the data only weakly inform some of them. Parameter recovery ([`results/validation/param_recovery.md`](results/validation/param_recovery.md)) shows:
   - `china_indigenization_rate` is **not identified** (posterior/prior SD 0.92).
   - `enterprise_overhead_mult`, `price_erosion_elasticity` and `capex_saturation_level` are only weakly identified (SD ratios 0.82–0.88).
6. **The capex path has the wrong shape in 2023–24.** Real capex was flat in 2023 and then accelerated; the S-curve grows fastest at low capex. The model overshoots 2024-Q4 ($465B vs $334B) while matching 2026 ($931B vs $949B). Fixing this needs a redesigned investment equation (e.g. demand- or expectation-driven), which is left for future work.
7. **The model does not beat simple baselines overall.** In the 2023–24 → 2025–26 backtest it beats every baseline on capex but is slightly worse than a linear trend (−0.07 CRPS skill) and a random walk with drift (−0.04) averaged over all 8 series. The structural equations were also written with knowledge of the 2022–2026 period, so this is an in-model check, not an out-of-sample test.
8. **Eight long-horizon parameters are not fitted at all.** They are external priors with worldview presets. Sensitivity analysis shows they dominate the 10-year RSI and AGI outcomes.

## C. Strategic layer

9. **Agents are behaviour-anchored, not equilibrium players.**
   - A KL prior (0.50) toward the calibrated heuristic makes the agents reproduce 2022–2026 (continuity gate CONSISTENT).
   - The cost is that a learned best response gains about **0.9–1.2 SD** of episode return for each agent. The agents are far from best responses to their modelled rewards.
   - Under weak priors (v5.4) they were near-best-responses but cut capex to about half of reality.

   The modelled rewards therefore do not describe how the real actors behaved. The rewards are judgement-based and should be read as stylised.
10. **Behaviour-type weights are fixed** at 20% each, not treated as uncertain.
11. **The ablations hold policies fixed.** The "heuristic agents" and switch-off runs reuse policies trained on the full model, so they measure mechanism effects under fixed behaviour, not re-equilibrated behaviour.

## D. Mechanisms and thresholds

12. **Capability is a unitless 0–10 index.** RSI (AI R&D ≥ 4.4) and Broad AGI (cognitive ≥ 4.65 and readiness ≥ 0.48) are thresholds on that index. They are not mapped to external benchmarks (METR, SWE-bench, ECI). Within ±15% of the thresholds, 10-year Broad AGI ranges from **3% to 75%**.
13. **Credit-stress outcomes are fragile.** With sourced capex (~$950B) well above the model's AI revenue ($245–450B), debt accumulates: the refinancing cliff is ever active in about 100% of 10-year runs, and systemic credit collapse reaches 36%. The direction matches IMF/BIS reports of negative hyperscaler FCF and rising debt issuance. The size depends on:
    - the **revenue series**, which is far above disclosed direct AI revenue (§A.3);
    - **hand-set credit thresholds** (cliff centre 0.19, leverage gate 0.50, from v5.3);
    - the external `credit_crunch_sensitivity` prior.
14. **Catastrophe has no empirical anchor.** Probability, severity (0.24 / 0.14 per triggering event), shock decay (0.88 per quarter) and consequences are judgement values. Catastrophe rates are below 0.4% at every horizon, and subset simulation and direct Monte Carlo disagree at 5 years (both below 0.07%).
15. **Hand-set coefficients remain throughout the physics** (serving-capacity 3.9, revenue and adoption equations, credit thresholds, etc.). Only seven are fitted.
16. **The micro-economy is lightly coupled.** The 20,000-node micro network feeds back only two numbers (default rate, Gini stress) to the macro model, and one fixed network is used for every rollout.

## E. What can and cannot be validated

17. The **12/24-month ledger** (capex, revenue, GW, credit spreads) can be scored against reality from Q4 2027 with `scripts/score_ledger.py`. Score it against no-change and trend baselines.
18. The **10-year RSI, AGI and catastrophe numbers cannot be validated** on any useful timescale. Present them as conditional scenarios ("if parameters X and Y are in range Z, outcome W in N% of runs"; see the PRIM/CART rules in the report), not as probabilities.
