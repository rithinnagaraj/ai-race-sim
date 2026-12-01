# AI Race `v5.6` Falsifiable 12- & 24-Month Prediction Ledger

- **Model:** `v5.6` | **Worldview:** `empirical_baseline` | **Git SHA:** `3c69c09` | **Ensemble N:** `65,536` | **Created (UTC):** `2026-12-01T18:28:02Z`
- **Scoring:** `python scripts/score_ledger.py --ledger <path>/prediction_ledger.json --actuals actuals.json`
- **Observability Note:** Four series (`capex_annual`, `ai_revenue_annual`, `gw_energized`, `credit_spread_bps`) are directly market-observable; two (`us_open_gap`, `hbm_adequacy`) are internal model proxy indices and should be scored separately.

## 12-Month Horizon (Q4 2027)

### Continuous Forecasts
| Observable | Type | Unit | P10 | Median (P50) | P90 | Mean |
|---|---|---|---:|---:|---:|---:|
| **Big-5 AI Capex** (`capex_annual`) | `market_observable` | $B/yr | 858.019 | **1060.851** | 1192.619 | 1040.218 |
| **Direct AI Cloud/API Revenue** (`ai_revenue_annual`) | `market_observable` | $B/yr | 247.882 | **309.045** | 360.027 | 306.045 |
| **Global Energized DC Power** (`gw_energized`) | `market_observable` | GW | 119.298 | **130.232** | 141.861 | 130.422 |
| **AI / Neocloud Credit Spread** (`credit_spread_bps`) | `market_observable` | bps | 133.764 | **170.905** | 325.421 | 201.706 |
| **US-Closed vs Open-Weight Gap** (`us_open_gap`) | `model_proxy_index` | index | 0.339 | **0.445** | 0.572 | 0.451 |
| **HBM Memory Adequacy** (`hbm_adequacy`) | `model_proxy_index` | index | 0.713 | **0.75** | 0.786 | 0.745 |

### Binary Threshold Events (Brier-Scorable)
| Event ID | Type | Statement | Predicted Prob |
|---|---|---|---:|
| `12m_capex_annual` | `market_observable` | Big-5 AI Capex >= 1000.0 $B/yr by 2027-Q4 | **68.9%** |
| `12m_ai_revenue_annual` | `market_observable` | Direct AI Cloud/API Revenue >= 450.0 $B/yr by 2027-Q4 | **0.0%** |
| `12m_gw_energized` | `market_observable` | Global Energized DC Power >= 160.0 GW by 2027-Q4 | **0.1%** |
| `12m_credit_spread_bps` | `market_observable` | AI / Neocloud Credit Spread >= 260.0 bps by 2027-Q4 | **18.2%** |
| `12m_us_open_gap` | `model_proxy_index` | US-Closed vs Open-Weight Gap <= 0.35 index by 2027-Q4 | **12.9%** |
| `12m_hbm_adequacy` | `model_proxy_index` | HBM Memory Adequacy >= 0.85 index by 2027-Q4 | **0.0%** |

## 24-Month Horizon (Q4 2028)

### Continuous Forecasts
| Observable | Type | Unit | P10 | Median (P50) | P90 | Mean |
|---|---|---|---:|---:|---:|---:|
| **Big-5 AI Capex** (`capex_annual`) | `market_observable` | $B/yr | 819.221 | **1149.262** | 1318.687 | 1101.407 |
| **Direct AI Cloud/API Revenue** (`ai_revenue_annual`) | `market_observable` | $B/yr | 362.462 | **457.573** | 541.545 | 454.594 |
| **Global Energized DC Power** (`gw_energized`) | `market_observable` | GW | 142.422 | **160.549** | 179.078 | 160.666 |
| **AI / Neocloud Credit Spread** (`credit_spread_bps`) | `market_observable` | bps | 126.254 | **177.915** | 322.155 | 207.521 |
| **US-Closed vs Open-Weight Gap** (`us_open_gap`) | `model_proxy_index` | index | 0.345 | **0.455** | 0.583 | 0.46 |
| **HBM Memory Adequacy** (`hbm_adequacy`) | `model_proxy_index` | index | 0.7 | **0.74** | 0.778 | 0.734 |

### Binary Threshold Events (Brier-Scorable)
| Event ID | Type | Statement | Predicted Prob |
|---|---|---|---:|
| `24m_capex_annual` | `market_observable` | Big-5 AI Capex >= 1000.0 $B/yr by 2028-Q4 | **76.2%** |
| `24m_ai_revenue_annual` | `market_observable` | Direct AI Cloud/API Revenue >= 450.0 $B/yr by 2028-Q4 | **54.3%** |
| `24m_gw_energized` | `market_observable` | Global Energized DC Power >= 160.0 GW by 2028-Q4 | **51.5%** |
| `24m_credit_spread_bps` | `market_observable` | AI / Neocloud Credit Spread >= 260.0 bps by 2028-Q4 | **20.4%** |
| `24m_us_open_gap` | `model_proxy_index` | US-Closed vs Open-Weight Gap <= 0.35 index by 2028-Q4 | **11.3%** |
| `24m_hbm_adequacy` | `model_proxy_index` | HBM Memory Adequacy >= 0.85 index by 2028-Q4 | **0.0%** |

