# Ablation table: `empirical_baseline`

- **full model**: version `v5.6`, preset `full`, policies: trained in this run
- **heuristic-agents**: version `v5.6`, preset `full`, policies: full-model policies (fixed-policy ablation)
- **no-paradigm_jumps**: version `v5.6`, preset `full`, policies: full-model policies (fixed-policy ablation)
- **no-rsi_boost**: version `v5.6`, preset `full`, policies: full-model policies (fixed-policy ablation)
- **no-rsi_ceiling_floor**: version `v5.6`, preset `full`, policies: full-model policies (fixed-policy ablation)

## 3yr

| Run | RSI % | Broad AGI % | Catastrophe % | Taiwan % | Capex bust % | Treaty % | GW P50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| full model | 0.02 | 0.0 | 0.002 | 6.13 | 27.71 | 0.64 | 193.8 |
| heuristic-agents | 0.02 | 0.0 | 0.003 | 6.12 | 31.08 | 0.99 | 193.4 |
| no-paradigm_jumps | 0.02 | 0.0 | 0.002 | 6.13 | 27.85 | 0.64 | 193.7 |
| no-rsi_boost | 0.02 | 0.0 | 0.002 | 6.13 | 27.71 | 0.64 | 193.8 |
| no-rsi_ceiling_floor | 0.02 | 0.0 | 0.002 | 6.13 | 27.71 | 0.64 | 193.8 |

## 5yr

| Run | RSI % | Broad AGI % | Catastrophe % | Taiwan % | Capex bust % | Treaty % | GW P50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| full model | 1.55 | 0.02 | 0.017 | 10.25 | 45.54 | 5.89 | 254.9 |
| heuristic-agents | 0.81 | 0.01 | 0.014 | 10.23 | 54.27 | 6.79 | 253.4 |
| no-paradigm_jumps | 1.22 | 0.01 | 0.011 | 10.25 | 45.72 | 5.87 | 254.8 |
| no-rsi_boost | 1.55 | 0.02 | 0.017 | 10.25 | 45.54 | 5.89 | 254.9 |
| no-rsi_ceiling_floor | 1.55 | 0.02 | 0.017 | 10.25 | 45.54 | 5.89 | 254.9 |

## 10yr

| Run | RSI % | Broad AGI % | Catastrophe % | Taiwan % | Capex bust % | Treaty % | GW P50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| full model | 20.69 | 20.38 | 0.327 | 19.23 | 87.81 | 42.09 | 406.1 |
| heuristic-agents | 14.96 | 11.86 | 0.186 | 19.11 | 92.23 | 43.81 | 402.3 |
| no-paradigm_jumps | 17.49 | 16.17 | 0.218 | 19.22 | 87.81 | 42.01 | 405.7 |
| no-rsi_boost | 20.69 | 19.81 | 0.226 | 19.23 | 87.81 | 42.23 | 406.1 |
| no-rsi_ceiling_floor | 20.69 | 20.37 | 0.327 | 19.23 | 87.81 | 42.09 | 406.1 |
