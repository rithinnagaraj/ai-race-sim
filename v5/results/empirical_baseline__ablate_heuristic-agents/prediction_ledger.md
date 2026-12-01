# AI Race `v5.7` Falsifiable 12- & 24-Month Prediction Ledger

- **Model:** `v5.7` | **Worldview:** `empirical_baseline` | **Git SHA:** `98f26d0` | **Ensemble N:** `65,536` | **Created (UTC):** `2026-12-01T19:45:20Z`
- **Scoring:** `python scripts/score_ledger.py --ledger <path>/prediction_ledger.json --actuals actuals.json`
- **Observability Note:** Four series (`capex_annual`, `ai_revenue_annual`, `gw_energized`, `credit_spread_bps`) are directly market-observable; two (`us_open_gap`, `hbm_adequacy`) are internal model proxy indices and should be scored separately.

## 12-Month Horizon (Q4 2027)

### Continuous Forecasts
| Observable | Type | Unit | P10 | Median (P50) | P90 | Mean |
|---|---|---|---:|---:|---:|---:|
| **Big-5 AI Capex** (`capex_annual`) | `market_observable` | $B/yr | 984.076 | **1221.625** | 1388.458 | 1197.827 |
| **Frontier-Lab AI Revenue Run-Rate (OpenAI+Anthropic concept)** (`ai_revenue_annual`) | `market_observable` | $B/yr | 189.089 | **324.723** | 404.586 | 309.852 |
| **Global Energized DC Power** (`gw_energized`) | `market_observable` | GW | 119.819 | **131.256** | 142.363 | 131.187 |
| **AI / Neocloud Credit Spread** (`credit_spread_bps`) | `market_observable` | bps | 118.177 | **128.589** | 210.766 | 151.804 |
| **US-Closed vs Open-Weight Gap** (`us_open_gap`) | `model_proxy_index` | index | 0.35 | **0.457** | 0.581 | 0.462 |
| **HBM Memory Adequacy** (`hbm_adequacy`) | `model_proxy_index` | index | 0.692 | **0.732** | 0.773 | 0.728 |

### Binary Threshold Events (Brier-Scorable)
| Event ID | Type | Statement | Predicted Prob |
|---|---|---|---:|
| `12m_capex_annual` | `market_observable` | Big-5 AI Capex >= 1000.0 $B/yr by 2027-Q4 | **88.8%** |
| `12m_ai_revenue_annual` | `market_observable` | Frontier-Lab AI Revenue Run-Rate (OpenAI+Anthropic concept) >= 450.0 $B/yr by 2027-Q4 | **1.4%** |
| `12m_gw_energized` | `market_observable` | Global Energized DC Power >= 160.0 GW by 2027-Q4 | **0.1%** |
| `12m_credit_spread_bps` | `market_observable` | AI / Neocloud Credit Spread >= 260.0 bps by 2027-Q4 | **5.9%** |
| `12m_us_open_gap` | `model_proxy_index` | US-Closed vs Open-Weight Gap <= 0.35 index by 2027-Q4 | **10.1%** |
| `12m_hbm_adequacy` | `model_proxy_index` | HBM Memory Adequacy >= 0.85 index by 2027-Q4 | **0.0%** |

## 24-Month Horizon (Q4 2028)

### Continuous Forecasts
| Observable | Type | Unit | P10 | Median (P50) | P90 | Mean |
|---|---|---|---:|---:|---:|---:|
| **Big-5 AI Capex** (`capex_annual`) | `market_observable` | $B/yr | 1070.12 | **1355.493** | 1538.756 | 1320.218 |
| **Frontier-Lab AI Revenue Run-Rate (OpenAI+Anthropic concept)** (`ai_revenue_annual`) | `market_observable` | $B/yr | 477.261 | **595.768** | 705.372 | 592.062 |
| **Global Energized DC Power** (`gw_energized`) | `market_observable` | GW | 142.683 | **160.72** | 178.907 | 160.781 |
| **AI / Neocloud Credit Spread** (`credit_spread_bps`) | `market_observable` | bps | 128.676 | **200.746** | 331.798 | 218.987 |
| **US-Closed vs Open-Weight Gap** (`us_open_gap`) | `model_proxy_index` | index | 0.353 | **0.464** | 0.592 | 0.469 |
| **HBM Memory Adequacy** (`hbm_adequacy`) | `model_proxy_index` | index | 0.677 | **0.717** | 0.754 | 0.711 |

### Binary Threshold Events (Brier-Scorable)
| Event ID | Type | Statement | Predicted Prob |
|---|---|---|---:|
| `24m_capex_annual` | `market_observable` | Big-5 AI Capex >= 1000.0 $B/yr by 2028-Q4 | **93.1%** |
| `24m_ai_revenue_annual` | `market_observable` | Frontier-Lab AI Revenue Run-Rate (OpenAI+Anthropic concept) >= 450.0 $B/yr by 2028-Q4 | **93.5%** |
| `24m_gw_energized` | `market_observable` | Global Energized DC Power >= 160.0 GW by 2028-Q4 | **52.0%** |
| `24m_credit_spread_bps` | `market_observable` | AI / Neocloud Credit Spread >= 260.0 bps by 2028-Q4 | **28.0%** |
| `24m_us_open_gap` | `model_proxy_index` | US-Closed vs Open-Weight Gap <= 0.35 index by 2028-Q4 | **9.4%** |
| `24m_hbm_adequacy` | `model_proxy_index` | HBM Memory Adequacy >= 0.85 index by 2028-Q4 | **0.0%** |

