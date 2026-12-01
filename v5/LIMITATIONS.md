# Limitations (v5.7)

This engine is a **scenario and policy-exploration model**, not a calibrated forecaster of long-run AI outcomes. The items below are what a reviewer should know. Each one says what was measured and where to find it.

## A. Data

1. **Two of the eight calibration series are sourced.**
   - `capex_annual` comes from company filings ([`data/big5_capex_quarterly_sourced.csv`](data/big5_capex_quarterly_sourced.csv)). 21 of its 75 company-quarters are `secondary` or `derived_split` and should be re-checked against primary filings.
   - `ai_revenue_annual` comes from disclosed frontier-lab run-rates (2.).
   - The other six series (`gw_energized`, `log_token_price`, `us_code_math`, `hbm_adequacy`, `us_open_gap`, `displacement_rate`) are still author estimates without per-value citations. Three of them are model-scale indices with no external unit.
2. **The AI revenue series is a narrow, partly interpolated concept.**
   - It is the disclosed **OpenAI + Anthropic run-rate** ([`data/ai_revenue_disclosures_sourced.csv`](data/ai_revenue_disclosures_sourced.csv)): $1.7B in 2023-Q4 to about $130B in 2026-Q3.
   - It excludes hyperscalers' first-party AI revenue, which can't be separated from lab pass-through without double counting.
   - Several anchor points rest on unnamed-source reporting, and the 2026-Q3 value is the midpoint of a disputed $105–150B range (gross vs net accounting).
   - Quarters between disclosures are log-interpolated; 2023-Q1–Q3 are unobserved and masked.
3. **2026-Q4 is a nowcast** for capex and revenue (2026-Q3 carried forward; compiled 2026-12-01).
4. **`gw_energized` is a total-data-centre concept** (~105 GW at end-2026). It is not comparable to AI-only estimates such as Epoch AI's (~30 GW at end-2025).

## B. Calibration and validation

5. **Nine parameters are fitted from 16 quarters.** Parameter recovery ([`results/validation/param_recovery.md`](results/validation/param_recovery.md)) gives:
   - **Not identified:** `enterprise_overhead_mult` (SD ratio 0.91, no longer informed now that revenue doesn't depend on it directly) and `china_indigenization_rate` (0.90).
   - **Weakly identified:** `price_erosion_elasticity`, `capex_saturation_level`, `ai_rev_level` (0.79–0.87).
   - **Well identified:** `ai_rev_cap_elasticity` (0.41), `grid_fab_lead_friction`, `algo_efficiency_rate`.
6. **The capex path has the wrong shape in 2023–24.** Real capex was flat in 2023 and then accelerated; the S-curve grows fastest at low capex. The model overshoots 2024-Q4 ($468B vs $334B) while matching 2026.
7. **The model does not beat simple baselines overall.** In the 2023–24 → 2025–26 backtest:
   - It beats every baseline on capex.
   - On AI revenue, a **log-linear trend beats it** (CRPS skill −0.58).
   - Averaged over all 8 series it is worse than a linear trend (−0.11) and a random walk with drift (−0.07), beating the latter on only 3/8 series.

   The structural equations were written with knowledge of 2022–2026, so this is an in-model check, not an out-of-sample test.
8. **Eight long-horizon parameters are not fitted at all.** They are external priors with worldview presets, and they dominate the 10-year RSI and AGI outcomes.

## C. Strategic layer

9. **Agents are behaviour-anchored, not equilibrium players.** A KL prior (0.50) toward the calibrated heuristic makes them reproduce 2022–2026. A learned best response then gains **0.6–0.9 SD** of episode return per agent, so the modelled rewards do not describe how real actors behaved. The rewards are stylised.
10. **Behaviour-type weights are fixed** at 20% each, not treated as uncertain.
11. **The ablations hold policies fixed.** The "heuristic agents" and switch-off runs reuse full-model policies, so they measure mechanism effects under fixed behaviour.

## D. Mechanisms and thresholds

12. **Capability is a unitless 0–10 index.**
    - RSI (AI R&D ≥ 4.4) and Broad AGI (cognitive ≥ 4.65 and readiness ≥ 0.48) are thresholds on that index, not mapped to external benchmarks. Within ±15% of them, 10-year Broad AGI ranges from **2% to 71%**.
    - The revenue equation is exponential in the same index, so **long-run revenue is bounded only by GPU serving capacity**. Ten-year revenue is therefore compute-supply-limited by construction, which is also why supply-side policies (fab and grid subsidies) raise revenue in the counterfactuals.
13. **Credit stress depends on judgement constants.**
    - It is driven by forward-looking ROI: current revenue × exp(4 × smoothed quarterly growth), with the log uplift capped at 1.5. The horizon (4 quarters) and the cap are judgement values.
    - The refinancing-cliff thresholds (centre 0.19, leverage gate 0.50) date from v5.3.
    - Systemic credit collapse is about 5% at every horizon. "Refinancing cliff ever active" (any quarter above 0.5) is near-universal and should not be used as a headline.
14. **Catastrophe has no empirical anchor.** Probability, severity, shock decay (0.88/quarter) and consequences are judgement values. Catastrophe rates are below 0.3% at every horizon, and subset simulation and direct Monte Carlo disagree at 3 and 5 years, where both are below 0.03%.
15. **Hand-set coefficients remain throughout the physics** (serving capacity, adoption, credit, GDP blocks). Nine are fitted.
16. **The micro-economy is lightly coupled.** The 20,000-node micro network feeds back only two numbers (default rate, Gini stress), and one fixed network is used for every rollout.

## E. What can and cannot be validated

17. The **12/24-month ledger** (capex, frontier-lab revenue, GW, credit spreads) can be scored against reality from Q4 2027 with `scripts/score_ledger.py`. Score it against no-change and trend baselines; given item 7, beating a log-linear revenue trend is the key test.
18. The **10-year RSI, AGI and catastrophe numbers cannot be validated** on any useful timescale. Present them as conditional scenarios (PRIM/CART rules in the report), not as probabilities.
