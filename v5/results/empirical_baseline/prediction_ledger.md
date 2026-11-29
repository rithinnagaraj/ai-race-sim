# AI Race `v5.1` Falsifiable 12- & 24-Month Prediction Ledger

- **Model:** `v5.1` | **Worldview:** `empirical_baseline` | **Ensemble N:** `65,536` | **Created (UTC):** `2026-11-29T09:58:47Z`
- **Scoring:** `python scripts/score_ledger.py --ledger <path>/prediction_ledger.json --actuals actuals.json`

## 12-Month Horizon (Q4 2027)

### Continuous Observable Forecasts
| Observable | Unit | P10 | Median (P50) | P90 | Mean |
|---|---|---:|---:|---:|---:|
| **Big-5 AI Capex** (`capex_annual`) | $B/yr | 524.189 | **681.459** | 694.998 | 631.784 |
| **Direct AI Cloud/API Revenue** (`ai_revenue_annual`) | $B/yr | 285.808 | **301.994** | 318.842 | 301.819 |
| **Global Energized DC Power** (`gw_energized`) | GW | 122.919 | **129.474** | 136.402 | 129.589 |
| **US-Closed vs Open-Weight Gap** (`us_open_gap`) | index | 0.347 | **0.424** | 0.492 | 0.422 |
| **HBM Memory Adequacy** (`hbm_adequacy`) | index | 0.761 | **0.771** | 0.791 | 0.767 |
| **AI / Neocloud Credit Spread** (`credit_spread_bps`) | bps | 119.763 | **122.654** | 135.92 | 128.107 |

### Binary Threshold Events (Brier-Scorable)
| Event ID | Statement | Predicted Prob |
|---|---|---:|
| `12m_capex_annual` | Big-5 AI Capex >= 1000.0 $B/yr by 2027-Q4 | **0.0%** |
| `12m_ai_revenue_annual` | Direct AI Cloud/API Revenue >= 450.0 $B/yr by 2027-Q4 | **0.0%** |
| `12m_gw_energized` | Global Energized DC Power >= 160.0 GW by 2027-Q4 | **0.0%** |
| `12m_us_open_gap` | US-Closed vs Open-Weight Gap <= 0.35 index by 2027-Q4 | **10.8%** |
| `12m_hbm_adequacy` | HBM Memory Adequacy >= 0.85 index by 2027-Q4 | **0.0%** |
| `12m_credit_spread_bps` | AI / Neocloud Credit Spread >= 260.0 bps by 2027-Q4 | **0.4%** |

## 24-Month Horizon (Q4 2028)

### Continuous Observable Forecasts
| Observable | Unit | P10 | Median (P50) | P90 | Mean |
|---|---|---:|---:|---:|---:|
| **Big-5 AI Capex** (`capex_annual`) | $B/yr | 475.964 | **607.48** | 632.835 | 568.426 |
| **Direct AI Cloud/API Revenue** (`ai_revenue_annual`) | $B/yr | 387.568 | **434.566** | 482.71 | 434.016 |
| **Global Energized DC Power** (`gw_energized`) | GW | 146.556 | **160.204** | 174.748 | 160.48 |
| **US-Closed vs Open-Weight Gap** (`us_open_gap`) | index | 0.38 | **0.469** | 0.541 | 0.465 |
| **HBM Memory Adequacy** (`hbm_adequacy`) | index | 0.766 | **0.786** | 0.809 | 0.778 |
| **AI / Neocloud Credit Spread** (`credit_spread_bps`) | bps | 113.237 | **115.396** | 135.381 | 123.829 |

### Binary Threshold Events (Brier-Scorable)
| Event ID | Statement | Predicted Prob |
|---|---|---:|
| `24m_capex_annual` | Big-5 AI Capex >= 1000.0 $B/yr by 2028-Q4 | **0.0%** |
| `24m_ai_revenue_annual` | Direct AI Cloud/API Revenue >= 450.0 $B/yr by 2028-Q4 | **33.7%** |
| `24m_gw_energized` | Global Energized DC Power >= 160.0 GW by 2028-Q4 | **50.8%** |
| `24m_us_open_gap` | US-Closed vs Open-Weight Gap <= 0.35 index by 2028-Q4 | **4.6%** |
| `24m_hbm_adequacy` | HBM Memory Adequacy >= 0.85 index by 2028-Q4 | **0.0%** |
| `24m_credit_spread_bps` | AI / Neocloud Credit Spread >= 260.0 bps by 2028-Q4 | **0.6%** |

