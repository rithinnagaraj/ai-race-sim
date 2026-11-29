# AI Race `v5.3` Falsifiable 12- & 24-Month Prediction Ledger

- **Model:** `v5.3` | **Worldview:** `empirical_baseline` | **Git SHA:** `unknown` | **Ensemble N:** `65,536` | **Created (UTC):** `2026-11-29T14:51:13Z`
- **Scoring:** `python scripts/score_ledger.py --ledger <path>/prediction_ledger.json --actuals actuals.json`
- **Observability Note:** Four series (`capex_annual`, `ai_revenue_annual`, `gw_energized`, `credit_spread_bps`) are directly market-observable; two (`us_open_gap`, `hbm_adequacy`) are internal model proxy indices and should be scored separately.

## 12-Month Horizon (Q4 2027)

### Continuous Forecasts
| Observable | Type | Unit | P10 | Median (P50) | P90 | Mean |
|---|---|---|---:|---:|---:|---:|
| **Big-5 AI Capex** (`capex_annual`) | `market_observable` | $B/yr | 496.166 | **565.721** | 706.851 | 583.875 |
| **Direct AI Cloud/API Revenue** (`ai_revenue_annual`) | `market_observable` | $B/yr | 243.626 | **279.45** | 312.809 | 278.605 |
| **Global Energized DC Power** (`gw_energized`) | `market_observable` | GW | 118.551 | **126.767** | 135.554 | 126.941 |
| **AI / Neocloud Credit Spread** (`credit_spread_bps`) | `market_observable` | bps | 136.248 | **200.842** | 243.755 | 197.734 |
| **US-Closed vs Open-Weight Gap** (`us_open_gap`) | `model_proxy_index` | index | 0.345 | **0.414** | 0.484 | 0.415 |
| **HBM Memory Adequacy** (`hbm_adequacy`) | `model_proxy_index` | index | 0.752 | **0.774** | 0.798 | 0.769 |

### Binary Threshold Events (Brier-Scorable)
| Event ID | Type | Statement | Predicted Prob |
|---|---|---|---:|
| `12m_capex_annual` | `market_observable` | Big-5 AI Capex >= 1000.0 $B/yr by 2027-Q4 | **0.0%** |
| `12m_ai_revenue_annual` | `market_observable` | Direct AI Cloud/API Revenue >= 450.0 $B/yr by 2027-Q4 | **0.0%** |
| `12m_gw_energized` | `market_observable` | Global Energized DC Power >= 160.0 GW by 2027-Q4 | **0.0%** |
| `12m_credit_spread_bps` | `market_observable` | AI / Neocloud Credit Spread >= 260.0 bps by 2027-Q4 | **5.4%** |
| `12m_us_open_gap` | `model_proxy_index` | US-Closed vs Open-Weight Gap <= 0.35 index by 2027-Q4 | **11.4%** |
| `12m_hbm_adequacy` | `model_proxy_index` | HBM Memory Adequacy >= 0.85 index by 2027-Q4 | **0.0%** |

## 24-Month Horizon (Q4 2028)

### Continuous Forecasts
| Observable | Type | Unit | P10 | Median (P50) | P90 | Mean |
|---|---|---|---:|---:|---:|---:|
| **Big-5 AI Capex** (`capex_annual`) | `market_observable` | $B/yr | 379.384 | **468.814** | 657.741 | 494.183 |
| **Direct AI Cloud/API Revenue** (`ai_revenue_annual`) | `market_observable` | $B/yr | 347.143 | **405.952** | 464.199 | 405.782 |
| **Global Energized DC Power** (`gw_energized`) | `market_observable` | GW | 140.121 | **154.699** | 170.561 | 155.071 |
| **AI / Neocloud Credit Spread** (`credit_spread_bps`) | `market_observable` | bps | 123.704 | **162.273** | 219.367 | 168.919 |
| **US-Closed vs Open-Weight Gap** (`us_open_gap`) | `model_proxy_index` | index | 0.348 | **0.415** | 0.483 | 0.415 |
| **HBM Memory Adequacy** (`hbm_adequacy`) | `model_proxy_index` | index | 0.759 | **0.792** | 0.818 | 0.782 |

### Binary Threshold Events (Brier-Scorable)
| Event ID | Type | Statement | Predicted Prob |
|---|---|---|---:|
| `24m_capex_annual` | `market_observable` | Big-5 AI Capex >= 1000.0 $B/yr by 2028-Q4 | **0.0%** |
| `24m_ai_revenue_annual` | `market_observable` | Direct AI Cloud/API Revenue >= 450.0 $B/yr by 2028-Q4 | **16.5%** |
| `24m_gw_energized` | `market_observable` | Global Energized DC Power >= 160.0 GW by 2028-Q4 | **33.1%** |
| `24m_credit_spread_bps` | `market_observable` | AI / Neocloud Credit Spread >= 260.0 bps by 2028-Q4 | **3.0%** |
| `24m_us_open_gap` | `model_proxy_index` | US-Closed vs Open-Weight Gap <= 0.35 index by 2028-Q4 | **10.6%** |
| `24m_hbm_adequacy` | `model_proxy_index` | HBM Memory Adequacy >= 0.85 index by 2028-Q4 | **0.3%** |

