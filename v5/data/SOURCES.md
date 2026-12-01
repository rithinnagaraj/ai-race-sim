# Historical Calibration Series — Sources & Measurement Provenance

`v5/data/historical_2022_2026.csv` contains 16 quarterly anchor observations (`2023-Q1` through `2026-Q4`) used in Stage 1A SMC calibration and Stage 1B in-model parameter-sensitivity checks.

> [!WARNING]
> **Citation status (v5.7):**
> - **`capex_annual` is sourced.** It equals 4 x the Big-5 quarterly total from [`big5_capex_quarterly_sourced.csv`](big5_capex_quarterly_sourced.csv), which lists every company-quarter with its source URL and a quality tag (`primary`, `secondary`, `derived`, `derived_split`). Rebuild it with `python build_capex_series.py --write`. The `capex_status` column marks quarters that contain any secondary or split value (`sourced_mixed`). 2026-Q4 is not yet reported and carries 2026-Q3 forward (`nowcast_carry_forward`). Secondary and derived rows (mostly Microsoft 2023-Q2 / 2024-Q1 / 2025, Meta 2025, Amazon 2026-H1, three Oracle quarters) should be re-verified against primary filings before publication.
> - **`ai_revenue_annual` is sourced (v5.7)** as the disclosed OpenAI + Anthropic revenue run-rate (see [`ai_revenue_disclosures_sourced.csv`](ai_revenue_disclosures_sourced.csv)). Quarters between disclosures are log-interpolated, 2023-Q1–Q3 are blank (not observed, masked in calibration), and 2026-Q4 carries 2026-Q3 forward; see the `revenue_status` column. Hyperscaler first-party AI revenue is excluded to avoid double counting.
> - **All other columns are still the author's estimates without per-value citations** (identical to the series previously hard-coded in `config.py`). The table below describes the intended measurement basis, not the provenance of each number. `gw_energized` in particular is a total-data-centre concept; Epoch AI's AI-only figure is ~30 GW at end-2025, so the definition must be pinned down before it can be sourced.

> [!IMPORTANT]
> **Epistemic Disclosure:** Several 2025–2026 quarterly values are quarterly interpolations from semi-annual / annual public disclosures, and three columns (`us_code_math`, `hbm_adequacy`, `us_open_gap`) are **model-scale proxy indices** rather than raw market filings. In addition, structural equations in `sfc_physics.py` were developed with knowledge of 2022–2026 empirical trends; therefore Stage 1B is framed strictly as an **in-model parameter-only temporal holdout**, not an untouched out-of-sample forecast backtest.

| Column | Type | Unit | Measurement Basis / Reference | SMC `sigma` |
|---|---|---|---|---:|
| `capex_annual` | Market Observable (**sourced**) | `$B/yr` | 4 x calendar-quarter Big-5 capex (MSFT capex incl. finance leases; GOOGL & AMZN gross purchases of P&E; META capex incl. finance-lease principal; ORCL capex), per-row sources in `big5_capex_quarterly_sourced.csv` | `75.0` |
| `gw_energized` | Market Observable | `GW` | Global commercial + hyperscale energized data-center IT load (IEA Electricity Reports, Synergy Research, SemiAnalysis DC power trackers; includes ~40 GW pre-2023 legacy base) | `10.5` |
| `ai_revenue_annual` | Market Observable (**sourced**, partly interpolated) | `$B/yr` | Disclosed frontier-lab revenue run-rate (OpenAI + Anthropic); fitted in log space | `0.35` (log SD) |
| `log_token_price` | Market Observable (indexed) | `log index` | Natural log of quality-adjusted frontier API $/MTok price normalized to `0.00` (`index = 1.0`) at `2026-Q4` (Epoch AI / Artificial Analysis inference cost trackers) | `0.40` |
| `us_code_math` | Model Proxy Index | `0–10 index` | Monotone composite index mapping SWE-bench Verified, AIME/FrontierMath, and METR autonomous coding task-horizon doublings onto the model's `0–10` scale (`0.25` at GPT-3.5 Q4 2022 → `2.35` at late-2026 frontier) | `0.28` |
| `hbm_adequacy` | Model Proxy Index | `ratio` | Ratio of available HBM3e/HBM4 packaging & stack supply to frontier accelerator demand (`1.0` = balanced, `<0.80` = allocation-constrained; SK Hynix/Micron/TSMC CoWoS utilization trackers) | `0.085` |
| `us_open_gap` | Model Proxy Index | `index diff` | Capability gap on model scale between leading US closed frontier models and leading open-weight models (Llama/DeepSeek/Qwen/Mistral Elo & coding-benchmark lag) | `0.14` |
| `displacement_rate` | Macro Estimate | `share` | Estimated cumulative net share of exposed white-collar/junior technical roles displaced without immediate reabsorption (BLS/entry-level SWE hiring & task-exposure studies) | `0.012` |
