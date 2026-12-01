# Parameter Recovery (v5.6)

20 synthetic ground truths, 1024 particles, 10 max SMC steps, observation noise = 0.25 x sigma.

Criteria: IDENTIFIED if 90% coverage >= 0.70 and mean posterior/prior SD ratio <= 0.90.

| Parameter | 90% coverage | Mean bias (prior SD) | RMSE (prior SD) | Posterior/prior SD | Status |
|---|---:|---:|---:|---:|---|
| `algo_efficiency_rate` | 1.0 | -0.049 | 0.447 | 0.66 | IDENTIFIED |
| `enterprise_overhead_mult` | 0.9 | -0.161 | 0.84 | 0.871 | IDENTIFIED |
| `grid_fab_lead_friction` | 0.95 | +0.005 | 0.218 | 0.436 | IDENTIFIED |
| `price_erosion_elasticity` | 1.0 | -0.068 | 0.652 | 0.876 | IDENTIFIED |
| `china_indigenization_rate` | 1.0 | -0.019 | 0.704 | 0.923 | NOT_IDENTIFIED |
| `labor_displacement_elasticity` | 0.95 | -0.233 | 0.588 | 0.759 | IDENTIFIED |
| `capex_saturation_level` | 0.8 | +0.189 | 1.109 | 0.822 | IDENTIFIED |
