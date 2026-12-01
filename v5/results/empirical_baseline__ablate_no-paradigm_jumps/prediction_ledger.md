# AI Race `v5.6` Falsifiable 12- & 24-Month Prediction Ledger

- **Model:** `v5.6` | **Worldview:** `empirical_baseline` | **Git SHA:** `3c69c09` | **Ensemble N:** `65,536` | **Created (UTC):** `2026-12-01T18:14:17Z`
- **Scoring:** `python scripts/score_ledger.py --ledger <path>/prediction_ledger.json --actuals actuals.json`
- **Observability Note:** Four series (`capex_annual`, `ai_revenue_annual`, `gw_energized`, `credit_spread_bps`) are directly market-observable; two (`us_open_gap`, `hbm_adequacy`) are internal model proxy indices and should be scored separately.

## 12-Month Horizon (Q4 2027)

### Continuous Forecasts
| Observable | Type | Unit | P10 | Median (P50) | P90 | Mean |
|---|---|---|---:|---:|---:|---:|
| **Big-5 AI Capex** (`capex_annual`) | `market_observable` | $B/yr | 804.198 | **1014.644** | 1152.975 | 993.914 |
| **Direct AI Cloud/API Revenue** (`ai_revenue_annual`) | `market_observable` | $B/yr | 245.326 | **304.629** | 354.535 | 301.676 |
| **Global Energized DC Power** (`gw_energized`) | `market_observable` | GW | 119.197 | **130.127** | 141.717 | 130.31 |
| **AI / Neocloud Credit Spread** (`credit_spread_bps`) | `market_observable` | bps | 132.84 | **168.746** | 320.576 | 199.225 |
| **US-Closed vs Open-Weight Gap** (`us_open_gap`) | `model_proxy_index` | index | 0.339 | **0.443** | 0.569 | 0.449 |
| **HBM Memory Adequacy** (`hbm_adequacy`) | `model_proxy_index` | index | 0.716 | **0.753** | 0.788 | 0.748 |

### Binary Threshold Events (Brier-Scorable)
| Event ID | Type | Statement | Predicted Prob |
|---|---|---|---:|
| `12m_capex_annual` | `market_observable` | Big-5 AI Capex >= 1000.0 $B/yr by 2027-Q4 | **54.8%** |
| `12m_ai_revenue_annual` | `market_observable` | Direct AI Cloud/API Revenue >= 450.0 $B/yr by 2027-Q4 | **0.0%** |
| `12m_gw_energized` | `market_observable` | Global Energized DC Power >= 160.0 GW by 2027-Q4 | **0.1%** |
| `12m_credit_spread_bps` | `market_observable` | AI / Neocloud Credit Spread >= 260.0 bps by 2027-Q4 | **17.1%** |
| `12m_us_open_gap` | `model_proxy_index` | US-Closed vs Open-Weight Gap <= 0.35 index by 2027-Q4 | **12.7%** |
| `12m_hbm_adequacy` | `model_proxy_index` | HBM Memory Adequacy >= 0.85 index by 2027-Q4 | **0.1%** |

## 24-Month Horizon (Q4 2028)

### Continuous Forecasts
| Observable | Type | Unit | P10 | Median (P50) | P90 | Mean |
|---|---|---|---:|---:|---:|---:|
| **Big-5 AI Capex** (`capex_annual`) | `market_observable` | $B/yr | 730.982 | **1093.597** | 1263.112 | 1042.668 |
| **Direct AI Cloud/API Revenue** (`ai_revenue_annual`) | `market_observable` | $B/yr | 357.626 | **449.6** | 530.491 | 446.505 |
| **Global Energized DC Power** (`gw_energized`) | `market_observable` | GW | 142.321 | **160.538** | 179.111 | 160.65 |
| **AI / Neocloud Credit Spread** (`credit_spread_bps`) | `market_observable` | bps | 123.175 | **164.649** | 311.588 | 197.062 |
| **US-Closed vs Open-Weight Gap** (`us_open_gap`) | `model_proxy_index` | index | 0.339 | **0.448** | 0.576 | 0.453 |
| **HBM Memory Adequacy** (`hbm_adequacy`) | `model_proxy_index` | index | 0.703 | **0.743** | 0.781 | 0.737 |

### Binary Threshold Events (Brier-Scorable)
| Event ID | Type | Statement | Predicted Prob |
|---|---|---|---:|
| `24m_capex_annual` | `market_observable` | Big-5 AI Capex >= 1000.0 $B/yr by 2028-Q4 | **69.1%** |
| `24m_ai_revenue_annual` | `market_observable` | Direct AI Cloud/API Revenue >= 450.0 $B/yr by 2028-Q4 | **49.8%** |
| `24m_gw_energized` | `market_observable` | Global Energized DC Power >= 160.0 GW by 2028-Q4 | **51.5%** |
| `24m_credit_spread_bps` | `market_observable` | AI / Neocloud Credit Spread >= 260.0 bps by 2028-Q4 | **16.9%** |
| `24m_us_open_gap` | `model_proxy_index` | US-Closed vs Open-Weight Gap <= 0.35 index by 2028-Q4 | **12.8%** |
| `24m_hbm_adequacy` | `model_proxy_index` | HBM Memory Adequacy >= 0.85 index by 2028-Q4 | **0.1%** |

