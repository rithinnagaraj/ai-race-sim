# Ablation table: `empirical_baseline`

- **full model**: version `v5.7`, preset `full`, policies: cached
- **heuristic-agents**: version `v5.7`, preset `full`, policies: full-model policies (fixed-policy ablation)
- **no-paradigm_jumps**: version `v5.7`, preset `full`, policies: full-model policies (fixed-policy ablation)
- **no-rsi_boost**: version `v5.7`, preset `full`, policies: full-model policies (fixed-policy ablation)
- **no-rsi_ceiling_floor**: version `v5.7`, preset `full`, policies: full-model policies (fixed-policy ablation)

## 3yr

| Run | RSI % | Broad AGI % | Catastrophe % | Taiwan % | Capex bust % | Treaty % | GW P50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| full model | 0.02 | 0.0 | 0.003 | 6.13 | 30.42 | 0.6 | 191.3 |
| heuristic-agents | 0.01 | 0.0 | 0.003 | 6.13 | 35.81 | 0.98 | 189.7 |
| no-paradigm_jumps | 0.02 | 0.0 | 0.003 | 6.13 | 30.45 | 0.59 | 191.3 |
| no-rsi_boost | 0.02 | 0.0 | 0.003 | 6.13 | 30.42 | 0.6 | 191.3 |
| no-rsi_ceiling_floor | 0.02 | 0.0 | 0.003 | 6.13 | 30.42 | 0.6 | 191.3 |

## 5yr

| Run | RSI % | Broad AGI % | Catastrophe % | Taiwan % | Capex bust % | Treaty % | GW P50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| full model | 1.38 | 0.0 | 0.014 | 10.24 | 61.24 | 6.05 | 250.4 |
| heuristic-agents | 1.09 | 0.0 | 0.012 | 10.24 | 68.8 | 7.01 | 248.5 |
| no-paradigm_jumps | 1.07 | 0.0 | 0.011 | 10.23 | 61.3 | 6.03 | 250.4 |
| no-rsi_boost | 1.38 | 0.0 | 0.014 | 10.24 | 61.24 | 6.05 | 250.4 |
| no-rsi_ceiling_floor | 1.38 | 0.0 | 0.014 | 10.24 | 61.24 | 6.05 | 250.4 |

## 10yr

| Run | RSI % | Broad AGI % | Catastrophe % | Taiwan % | Capex bust % | Treaty % | GW P50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| full model | 21.71 | 16.19 | 0.272 | 19.17 | 79.41 | 45.67 | 446.0 |
| heuristic-agents | 18.73 | 12.73 | 0.256 | 19.0 | 83.93 | 47.09 | 440.1 |
| no-paradigm_jumps | 18.28 | 12.76 | 0.198 | 19.16 | 79.95 | 45.49 | 444.6 |
| no-rsi_boost | 21.71 | 15.46 | 0.206 | 19.17 | 79.41 | 45.79 | 446.0 |
| no-rsi_ceiling_floor | 21.71 | 16.18 | 0.272 | 19.17 | 79.41 | 45.67 | 446.0 |
