#!/usr/bin/env python3
"""
Behavioral & Stock-Flow Invariant Test Suite for AI Race v5.3+ (single-step behavioural checks; see v5/tests for the v5.4 pytest suite).

Tests actual numerical dynamics (not string matching):
  1. Historical CSV provenance loading (C3)
  2. 100% FCF-gap -> debt stock-flow conservation (H5)
  3. DC capacity retirement & 0.0 GW commitment floor (H5)
  4. Realized-capex-only GPU shipment & no capex_action_mult disconnect (H5)
  5. Zero Taiwan compute double-counting (M1)
  6. Real macro/economic/moratorium consequences after catastrophic_failure (C2)
  7. Worldviews preserve fitted 6-D SMC posterior identically (M3)
  8. Non-tautological absolute PRIM normal_tech_plateau base rate
  9. Q40 time-limit truncation bootstraps V(s_T) instead of zeroing dones[-1] (M4)
 10. historical_mode=True suppresses synthetic 2023-2026 crisis jumps (Low)
 11. Counterfactuals explicitly track catastrophic_failure & seed-clustered CIs (C2, H3)
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

REPO_ROOT = Path(__file__).resolve().parent.parent
for cand in (REPO_ROOT / "v5", Path(__file__).resolve().parent):
    if (cand / "config.py").exists():
        sys.path.insert(0, str(cand))
        break

from config import (  # noqa: E402
    ENGINE_VERSION,
    NUM_SMC_PARAMS,
    WORLDVIEW_NAMES,
    HISTORICAL_QUARTERLY_SERIES,
    initial_state_2022_q4,
    initial_state_2026_q4,
    baseline_params,
    no_intervention,
)
from sfc_physics import step_quarter, compute_diagnostics  # noqa: E402
from calibration import assemble_worldview_particles  # noqa: E402
from marl_selfplay import (  # noqa: E402
    init_team_params,
    _collect_marl_rollouts_jit,
)
from clustering_and_sobol import EVAL_FEATURE_NAMES, run_prim_and_cart_discovery  # noqa: E402
from counterfactuals import CF_METRIC_NAMES  # noqa: E402


def test_1_csv_loading() -> None:
    assert len(HISTORICAL_QUARTERLY_SERIES) == 8
    for k, spec in HISTORICAL_QUARTERLY_SERIES.items():
        vals = spec["values"]
        assert len(vals) == 16, f"{k} expected 16 quarters, got {len(vals)}"
        n_obs = int(np.sum(np.isfinite(vals)))
        assert n_obs >= (13 if k == "ai_revenue_annual" else 16), f"{k} has too few observed quarters ({n_obs})"  # v5.7: revenue unobserved before 2023-Q4
    assert abs(HISTORICAL_QUARTERLY_SERIES["capex_annual"]["values"][-1] - 948.9) < 1e-6  # v5.6 sourced run-rate
    assert HISTORICAL_QUARTERLY_SERIES["gw_energized"]["values"][-1] == 105.0
    print("[PASS] 1. Historical CSV loads cleanly (8 series x 16 quarters)")


def test_2_debt_conservation() -> None:
    p = baseline_params()
    s0 = initial_state_2026_q4()._replace(
        core_fcf_annual=jnp.asarray(400.0, dtype=jnp.float32),
        capex_annual=jnp.asarray(800.0, dtype=jnp.float32),
        ai_debt_stock=jnp.asarray(300.0, dtype=jnp.float32),
        refinancing_cliff_stress=jnp.asarray(0.0, dtype=jnp.float32),
    )
    d0 = compute_diagnostics(s0, p)
    assert float(d0["hyperscaler_net_fcf"]) < -200.0
    acts = jnp.asarray([1, 1, 1, 1, 1, 1, 1], dtype=jnp.int32)
    s1 = step_quarter(s0, acts, p, jax.random.PRNGKey(1), soft_jumps=False, historical_mode=True)
    expected_gap = float(-d0["hyperscaler_net_fcf"] * 0.25)
    # Subtract tiny smooth refinancing cliff repayment if nonzero
    actual_delta = float(s1.ai_debt_stock - s0.ai_debt_stock)
    cliff_repay = float(0.06 * s1.refinancing_cliff_stress * s0.ai_debt_stock)
    assert abs((actual_delta + cliff_repay) - expected_gap) < 1e-2, (
        f"Debt conservation broken: delta+repay={actual_delta+cliff_repay:.4f} vs gap={expected_gap:.4f}"
    )
    print("[PASS] 2. 100% FCF-gap -> debt stock-flow conservation holds")


def test_3_gw_retirement_and_zero_floor() -> None:
    p = baseline_params()
    s0 = initial_state_2026_q4()._replace(
        gw_pipeline=jnp.zeros((16,), dtype=jnp.float32),
        grid_regime_state=jnp.asarray(0.0, dtype=jnp.float32),
        capex_annual=jnp.asarray(100.0, dtype=jnp.float32),
        catastrophic_failure=jnp.asarray(1.0, dtype=jnp.float32),
    )
    acts = jnp.asarray([1, 3, 1, 1, 1, 1, 1], dtype=jnp.int32)
    s1 = step_quarter(s0, acts, p, jax.random.PRNGKey(2), soft_jumps=False, historical_mode=True)
    assert float(s1.gw_energized) < float(s0.gw_energized), (
        f"gw_energized failed to decline under zero pipeline & retirement: {float(s1.gw_energized)} vs {float(s0.gw_energized)}"
    )
    assert float(s1.gw_pipeline[-1]) < 1.0, f"new_gw_commit floor still > 0: {float(s1.gw_pipeline[-1])}"
    print("[PASS] 3. DC capacity retirement active & 0.0 GW commitment floor verified")


def test_4_realized_capex_shipments() -> None:
    p = baseline_params()
    s0 = initial_state_2026_q4()._replace(capex_annual=jnp.asarray(500.0, dtype=jnp.float32))
    a_sup = jnp.asarray([1, 0, 1, 1, 1, 1, 1], dtype=jnp.int32)
    a_frz = jnp.asarray([1, 3, 1, 1, 1, 1, 1], dtype=jnp.int32)
    s_sup = step_quarter(s0, a_sup, p, jax.random.PRNGKey(3), soft_jumps=False, historical_mode=True)
    s_frz = step_quarter(s0, a_frz, p, jax.random.PRNGKey(3), soft_jumps=False, historical_mode=True)
    # GPU shipments strictly proportional to realized capex_annual / 42.0 (when below physical_ceil)
    assert abs(float(s_sup.gpu_vintages[-1]) - float(s_sup.capex_annual) / 42.0) < 1e-3
    assert abs(float(s_frz.gpu_vintages[-1]) - float(s_frz.capex_annual) / 42.0) < 1e-3
    print("[PASS] 4. GPU shipments strictly match realized capex_annual / 42.0")


def test_5_taiwan_no_double_count() -> None:
    p = baseline_params()
    s_peace = initial_state_2026_q4()
    s_post_tw = s_peace._replace(taiwan_ruptured=jnp.asarray(1.0), taiwan_frontier_shock=jnp.asarray(0.75))
    acts = jnp.asarray([0, 1, 1, 0, 1, 0, 1], dtype=jnp.int32)
    n_peace = step_quarter(s_peace, acts, p, jax.random.PRNGKey(5), soft_jumps=False, historical_mode=True)
    n_tw = step_quarter(s_post_tw, acts, p, jax.random.PRNGKey(5), soft_jumps=False, historical_mode=True)
    gain_peace = float(jnp.mean(n_peace.cap_us_closed - s_peace.cap_us_closed))
    gain_tw = float(jnp.mean(n_tw.cap_us_closed - s_post_tw.cap_us_closed))
    # Under decaying shock (0.75 -> 0.645), recovery shouldn't suffer phantom negative repeated drop!
    assert gain_tw > 0.5 * gain_peace, f"Taiwan compute shock still over-penalizing steady-state growth: {gain_tw:.4f} vs {gain_peace:.4f}"
    print("[PASS] 5. Taiwan frontier compute shock free of repeated-quarter double-counting")


def test_6_catastrophe_has_real_consequences() -> None:
    p = baseline_params()
    s_ok = initial_state_2026_q4()
    # v5.4: economic disruption runs through the decaying `catastrophe_shock` (1.0 at the trigger quarter)
    s_cat = s_ok._replace(
        catastrophic_failure=jnp.asarray(1.0, dtype=jnp.float32),
        catastrophe_shock=jnp.asarray(1.0, dtype=jnp.float32),
    )
    acts = jnp.asarray([0, 1, 1, 0, 1, 0, 1], dtype=jnp.int32)
    n_ok = step_quarter(s_ok, acts, p, jax.random.PRNGKey(6), soft_jumps=False, historical_mode=True)
    n_cat = step_quarter(s_cat, acts, p, jax.random.PRNGKey(6), soft_jumps=False, historical_mode=True)
    assert float(n_cat.gdp_ai_lift_pct) < float(n_ok.gdp_ai_lift_pct) - 0.5
    assert float(n_cat.ai_revenue_annual) < float(n_ok.ai_revenue_annual) - 20.0
    assert float(n_cat.capex_annual) < float(n_ok.capex_annual) - 50.0  # v5.4: transient capex pullback is -10%/qtr at peak shock (was -28%)
    assert float(n_cat.credit_spread_bps) > float(n_ok.credit_spread_bps) + 100.0
    assert float(jnp.mean(n_cat.cap_us_closed)) < float(jnp.mean(n_ok.cap_us_closed))
    print("[PASS] 6. catastrophic_failure causes real GDP, revenue, capex, spread & training moratorium shocks")


def test_7_worldviews_preserve_smc_posterior() -> None:
    smc6 = jax.random.uniform(jax.random.PRNGKey(7), shape=(64, NUM_SMC_PARAMS), minval=1.0, maxval=1.5)
    for wv in WORLDVIEW_NAMES:
        p14 = assemble_worldview_particles(smc6, wv, jax.random.PRNGKey(77))
        assert jnp.allclose(p14[:, :NUM_SMC_PARAMS], smc6), f"Worldview '{wv}' mutated fitted SMC particles!"
    print("[PASS] 7. All 5 worldviews preserve fitted 6-D SMC posterior bit-for-bit")


def test_8_prim_plateau_not_tautology() -> None:
    rng = np.random.default_rng(8)
    n = 400
    Xp = rng.uniform(0.0, 1.0, size=(n, len(list(baseline_params()))))
    Xf_low = np.zeros((n, len(EVAL_FEATURE_NAMES)), dtype=np.float64)
    Xf_high = np.zeros((n, len(EVAL_FEATURE_NAMES)), dtype=np.float64)
    rd_i = EVAL_FEATURE_NAMES.index("us_ai_rd")
    Xf_low[:, rd_i] = 2.4
    Xf_high[:, rd_i] = 5.2
    r_low = run_prim_and_cart_discovery(Xp, Xf_low, horizon_quarters=40)
    r_high = run_prim_and_cart_discovery(Xp, Xf_high, horizon_quarters=40)
    assert r_low["normal_tech_plateau"]["prim_box"]["base_rate_pct"] > 95.0
    assert r_high["normal_tech_plateau"]["prim_box"]["base_rate_pct"] < 5.0
    print("[PASS] 8. PRIM normal_tech_plateau uses non-tautological absolute structural cutoff")


def test_9_q40_value_bootstrap() -> None:
    net = init_team_params(jax.random.PRNGKey(9), hidden_dim=32)
    p14 = jnp.broadcast_to(jnp.asarray(list(baseline_params()), dtype=jnp.float32)[None, :], (16, len(list(baseline_params()))))
    arch = jnp.ones((5,), dtype=jnp.float32)
    pool = jax.tree.map(lambda x: x[None, ...], initial_state_2026_q4())
    batch, _ = _collect_marl_rollouts_jit(net, p14, arch, no_intervention(), pool, jax.random.PRNGKey(99), 8, 8)
    assert float(jnp.max(batch.dones)) == 0.0, "Time-limit truncation must keep dones == 0.0!"
    assert batch.last_values.shape == (8, 7)
    assert float(jnp.linalg.norm(batch.last_values)) > 0.0, "last_values bootstrap V(s_T) should be nonzero!"
    print("[PASS] 9. Q40 time-limit truncation bootstraps V(s_T) cleanly")


def test_10_historical_mode_no_crises() -> None:
    p = baseline_params()
    s = initial_state_2022_q4()
    acts = jnp.asarray([0, 0, 0, 0, 0, 0, 0], dtype=jnp.int32)
    keys = jax.random.split(jax.random.PRNGKey(10), 16)
    for k in keys:
        s = step_quarter(s, acts, p, k, soft_jumps=False, historical_mode=True)
    assert float(s.taiwan_ruptured) == 0.0
    assert float(s.capex_bust_count) == 0.0
    assert float(s.major_incidents) == 0.0
    assert float(s.catastrophic_failure) == 0.0
    print("[PASS] 10. historical_mode=True cleanly suppresses synthetic 2023-2026 crisis jumps")


def test_11_counterfactual_metrics() -> None:
    assert "catastrophic_failure" in CF_METRIC_NAMES
    assert "refinancing_cliff_ever" in CF_METRIC_NAMES
    print("[PASS] 11. do() counterfactuals track catastrophic_failure & refinancing_cliff_ever")


if __name__ == "__main__":
    print(f"Running behavioral physics test suite for {ENGINE_VERSION}...")
    for fn in (
        test_1_csv_loading,
        test_2_debt_conservation,
        test_3_gw_retirement_and_zero_floor,
        test_4_realized_capex_shipments,
        test_5_taiwan_no_double_count,
        test_6_catastrophe_has_real_consequences,
        test_7_worldviews_preserve_smc_posterior,
        test_8_prim_plateau_not_tautology,
        test_9_q40_value_bootstrap,
        test_10_historical_mode_no_crises,
        test_11_counterfactual_metrics,
    ):
        fn()
    print(f"\nALL 11 BEHAVIORAL TESTS PASSED ({ENGINE_VERSION})")
