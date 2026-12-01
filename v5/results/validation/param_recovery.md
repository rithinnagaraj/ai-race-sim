# Parameter Recovery (v5.7)

20 synthetic ground truths, 1024 particles, 10 max SMC steps, observation noise = 0.25 x sigma.

Criteria: IDENTIFIED if 90% coverage >= 0.70 and mean posterior/prior SD ratio <= 0.90.

| Parameter | 90% coverage | Mean bias (prior SD) | RMSE (prior SD) | Posterior/prior SD | Status |
|---|---:|---:|---:|---:|---|
| `algo_efficiency_rate` | 1.0 | -0.048 | 0.404 | 0.631 | IDENTIFIED |
| `enterprise_overhead_mult` | 0.9 | -0.213 | 0.913 | 0.908 | NOT_IDENTIFIED |
| `grid_fab_lead_friction` | 0.95 | +0.004 | 0.208 | 0.436 | IDENTIFIED |
| `price_erosion_elasticity` | 1.0 | -0.076 | 0.651 | 0.856 | IDENTIFIED |
| `china_indigenization_rate` | 1.0 | -0.055 | 0.701 | 0.904 | NOT_IDENTIFIED |
| `labor_displacement_elasticity` | 0.95 | -0.258 | 0.625 | 0.765 | IDENTIFIED |
| `capex_saturation_level` | 0.9 | +0.243 | 1.094 | 0.818 | IDENTIFIED |
| `ai_rev_level` | 0.9 | -0.12 | 0.679 | 0.794 | IDENTIFIED |
| `ai_rev_cap_elasticity` | 0.95 | -0.051 | 0.297 | 0.441 | IDENTIFIED |
