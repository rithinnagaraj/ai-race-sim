# AI Race `v5.7` Falsifiable 12- & 24-Month Prediction Ledger

- **Model:** `v5.7` | **Worldview:** `empirical_baseline` | **Git SHA:** `98f26d0` | **Ensemble N:** `65,536` | **Created (UTC):** `2026-12-01T19:31:31Z`
- **Scoring:** `python scripts/score_ledger.py --ledger <path>/prediction_ledger.json --actuals actuals.json`
- **Observability Note:** Four series (`capex_annual`, `ai_revenue_annual`, `gw_energized`, `credit_spread_bps`) are directly market-observable; two (`us_open_gap`, `hbm_adequacy`) are internal model proxy indices and should be scored separately.

## 12-Month Horizon (Q4 2027)

### Continuous Forecasts
| Observable | Type | Unit | P10 | Median (P50) | P90 | Mean |
|---|---|---|---:|---:|---:|---:|
| **Big-5 AI Capex** (`capex_annual`) | `market_observable` | $B/yr | 924.235 | **1189.69** | 1363.991 | 1161.996 |
| **Frontier-Lab AI Revenue Run-Rate (OpenAI+Anthropic concept)** (`ai_revenue_annual`) | `market_observable` | $B/yr | 190.151 | **322.234** | 400.575 | 307.803 |
| **Global Energized DC Power** (`gw_energized`) | `market_observable` | GW | 119.749 | **131.205** | 142.308 | 131.124 |
| **AI / Neocloud Credit Spread** (`credit_spread_bps`) | `market_observable` | bps | 118.152 | **128.218** | 210.424 | 151.833 |
| **US-Closed vs Open-Weight Gap** (`us_open_gap`) | `model_proxy_index` | index | 0.346 | **0.449** | 0.573 | 0.455 |
| **HBM Memory Adequacy** (`hbm_adequacy`) | `model_proxy_index` | index | 0.695 | **0.734** | 0.776 | 0.731 |

### Binary Threshold Events (Brier-Scorable)
| Event ID | Type | Statement | Predicted Prob |
|---|---|---|---:|
| `12m_capex_annual` | `market_observable` | Big-5 AI Capex >= 1000.0 $B/yr by 2027-Q4 | **83.7%** |
| `12m_ai_revenue_annual` | `market_observable` | Frontier-Lab AI Revenue Run-Rate (OpenAI+Anthropic concept) >= 450.0 $B/yr by 2027-Q4 | **1.2%** |
| `12m_gw_energized` | `market_observable` | Global Energized DC Power >= 160.0 GW by 2027-Q4 | **0.1%** |
| `12m_credit_spread_bps` | `market_observable` | AI / Neocloud Credit Spread >= 260.0 bps by 2027-Q4 | **6.2%** |
| `12m_us_open_gap` | `model_proxy_index` | US-Closed vs Open-Weight Gap <= 0.35 index by 2027-Q4 | **11.0%** |
| `12m_hbm_adequacy` | `model_proxy_index` | HBM Memory Adequacy >= 0.85 index by 2027-Q4 | **0.0%** |

## 24-Month Horizon (Q4 2028)

### Continuous Forecasts
| Observable | Type | Unit | P10 | Median (P50) | P90 | Mean |
|---|---|---|---:|---:|---:|---:|
| **Big-5 AI Capex** (`capex_annual`) | `market_observable` | $B/yr | 1026.964 | **1338.577** | 1518.909 | 1298.869 |
| **Frontier-Lab AI Revenue Run-Rate (OpenAI+Anthropic concept)** (`ai_revenue_annual`) | `market_observable` | $B/yr | 473.948 | **588.429** | 693.369 | 584.807 |
| **Global Energized DC Power** (`gw_energized`) | `market_observable` | GW | 143.119 | **161.213** | 179.582 | 161.296 |
| **AI / Neocloud Credit Spread** (`credit_spread_bps`) | `market_observable` | bps | 123.387 | **175.932** | 306.007 | 199.406 |
| **US-Closed vs Open-Weight Gap** (`us_open_gap`) | `model_proxy_index` | index | 0.341 | **0.45** | 0.577 | 0.455 |
| **HBM Memory Adequacy** (`hbm_adequacy`) | `model_proxy_index` | index | 0.677 | **0.717** | 0.754 | 0.711 |

### Binary Threshold Events (Brier-Scorable)
| Event ID | Type | Statement | Predicted Prob |
|---|---|---|---:|
| `24m_capex_annual` | `market_observable` | Big-5 AI Capex >= 1000.0 $B/yr by 2028-Q4 | **91.2%** |
| `24m_ai_revenue_annual` | `market_observable` | Frontier-Lab AI Revenue Run-Rate (OpenAI+Anthropic concept) >= 450.0 $B/yr by 2028-Q4 | **93.4%** |
| `24m_gw_energized` | `market_observable` | Global Energized DC Power >= 160.0 GW by 2028-Q4 | **53.3%** |
| `24m_credit_spread_bps` | `market_observable` | AI / Neocloud Credit Spread >= 260.0 bps by 2028-Q4 | **19.4%** |
| `24m_us_open_gap` | `model_proxy_index` | US-Closed vs Open-Weight Gap <= 0.35 index by 2028-Q4 | **12.2%** |
| `24m_hbm_adequacy` | `model_proxy_index` | HBM Memory Adequacy >= 0.85 index by 2028-Q4 | **0.0%** |

