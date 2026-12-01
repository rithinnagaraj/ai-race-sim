# AI Race `v5.6` Falsifiable 12- & 24-Month Prediction Ledger

- **Model:** `v5.6` | **Worldview:** `empirical_baseline` | **Git SHA:** `3c69c09` | **Ensemble N:** `65,536` | **Created (UTC):** `2026-12-01T18:21:11Z`
- **Scoring:** `python scripts/score_ledger.py --ledger <path>/prediction_ledger.json --actuals actuals.json`
- **Observability Note:** Four series (`capex_annual`, `ai_revenue_annual`, `gw_energized`, `credit_spread_bps`) are directly market-observable; two (`us_open_gap`, `hbm_adequacy`) are internal model proxy indices and should be scored separately.

## 12-Month Horizon (Q4 2027)

### Continuous Forecasts
| Observable | Type | Unit | P10 | Median (P50) | P90 | Mean |
|---|---|---|---:|---:|---:|---:|
| **Big-5 AI Capex** (`capex_annual`) | `market_observable` | $B/yr | 804.331 | **1014.872** | 1153.202 | 994.117 |
| **Direct AI Cloud/API Revenue** (`ai_revenue_annual`) | `market_observable` | $B/yr | 245.703 | **305.073** | 355.224 | 302.19 |
| **Global Energized DC Power** (`gw_energized`) | `market_observable` | GW | 119.205 | **130.127** | 141.717 | 130.311 |
| **AI / Neocloud Credit Spread** (`credit_spread_bps`) | `market_observable` | bps | 132.81 | **168.652** | 320.309 | 199.089 |
| **US-Closed vs Open-Weight Gap** (`us_open_gap`) | `model_proxy_index` | index | 0.341 | **0.446** | 0.574 | 0.452 |
| **HBM Memory Adequacy** (`hbm_adequacy`) | `model_proxy_index` | index | 0.716 | **0.753** | 0.788 | 0.748 |

### Binary Threshold Events (Brier-Scorable)
| Event ID | Type | Statement | Predicted Prob |
|---|---|---|---:|
| `12m_capex_annual` | `market_observable` | Big-5 AI Capex >= 1000.0 $B/yr by 2027-Q4 | **54.8%** |
| `12m_ai_revenue_annual` | `market_observable` | Direct AI Cloud/API Revenue >= 450.0 $B/yr by 2027-Q4 | **0.0%** |
| `12m_gw_energized` | `market_observable` | Global Energized DC Power >= 160.0 GW by 2027-Q4 | **0.1%** |
| `12m_credit_spread_bps` | `market_observable` | AI / Neocloud Credit Spread >= 260.0 bps by 2027-Q4 | **17.1%** |
| `12m_us_open_gap` | `model_proxy_index` | US-Closed vs Open-Weight Gap <= 0.35 index by 2027-Q4 | **12.4%** |
| `12m_hbm_adequacy` | `model_proxy_index` | HBM Memory Adequacy >= 0.85 index by 2027-Q4 | **0.1%** |

## 24-Month Horizon (Q4 2028)

### Continuous Forecasts
| Observable | Type | Unit | P10 | Median (P50) | P90 | Mean |
|---|---|---|---:|---:|---:|---:|
| **Big-5 AI Capex** (`capex_annual`) | `market_observable` | $B/yr | 734.429 | **1095.359** | 1264.647 | 1044.414 |
| **Direct AI Cloud/API Revenue** (`ai_revenue_annual`) | `market_observable` | $B/yr | 359.122 | **451.847** | 534.101 | 448.94 |
| **Global Energized DC Power** (`gw_energized`) | `market_observable` | GW | 142.343 | **160.558** | 179.134 | 160.669 |
| **AI / Neocloud Credit Spread** (`credit_spread_bps`) | `market_observable` | bps | 123.007 | **164.058** | 310.089 | 196.338 |
| **US-Closed vs Open-Weight Gap** (`us_open_gap`) | `model_proxy_index` | index | 0.341 | **0.452** | 0.583 | 0.458 |
| **HBM Memory Adequacy** (`hbm_adequacy`) | `model_proxy_index` | index | 0.703 | **0.743** | 0.781 | 0.737 |

### Binary Threshold Events (Brier-Scorable)
| Event ID | Type | Statement | Predicted Prob |
|---|---|---|---:|
| `24m_capex_annual` | `market_observable` | Big-5 AI Capex >= 1000.0 $B/yr by 2028-Q4 | **69.4%** |
| `24m_ai_revenue_annual` | `market_observable` | Direct AI Cloud/API Revenue >= 450.0 $B/yr by 2028-Q4 | **51.1%** |
| `24m_gw_energized` | `market_observable` | Global Energized DC Power >= 160.0 GW by 2028-Q4 | **51.6%** |
| `24m_credit_spread_bps` | `market_observable` | AI / Neocloud Credit Spread >= 260.0 bps by 2028-Q4 | **16.7%** |
| `24m_us_open_gap` | `model_proxy_index` | US-Closed vs Open-Weight Gap <= 0.35 index by 2028-Q4 | **12.2%** |
| `24m_hbm_adequacy` | `model_proxy_index` | HBM Memory Adequacy >= 0.85 index by 2028-Q4 | **0.1%** |

