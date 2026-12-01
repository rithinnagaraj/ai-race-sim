"""
v5.4 invariant and behaviour tests (pytest, CPU).

Run from the repo root:   pytest v5/tests -q
Covers the v5.4 changes: exact debt flow identity over many random draws, FIFO queue conservation,
decaying catastrophe shock, state-only rewards, no direct credit-freeze revenue penalty, ablation
switches, behaviour-prior KL in PPO, archetype-stratified bootstrap, baseline CRPS, initial-state
consistency and the parameter-recovery data generator.
"""

from __future__ import annotations

import math

import numpy as np
import jax
import jax.numpy as jnp
import pytest

import config
from config import (
    NUM_AGENTS,
    NUM_ACTIONS,
    initial_state_2026_q4,
    baseline_params,
    params_from_vector,
    prior_bounds_arrays,
    no_intervention,
)
from sfc_physics import (
    step_quarter,
    compute_diagnostics,
    compute_agent_rewards,
    qre_heuristic_logits,
    qre_heuristic_policy,
)

_step_hist = jax.jit(lambda s, a, p, k: step_quarter(s, a, p, k, soft_jumps=False, historical_mode=True))


def _random_params(key, n):
    lows, highs, means, stds = prior_bounds_arrays()
    z = jax.random.truncated_normal(key, (lows - means) / stds, (highs - means) / stds, shape=(n, lows.shape[0]))
    return means + stds * z


# --------------------------------------------------------------------------------------------
# Stock-flow identities
# --------------------------------------------------------------------------------------------

def test_debt_flow_identity_random_draws():
    """ai_debt[t+1] = ai_debt[t] + funding_gap - repayment, exactly (no leak, no $20B floor)."""
    k_p, k_a, k_s = jax.random.split(jax.random.PRNGKey(0), 3)
    thetas = _random_params(k_p, 32)
    for i in range(32):
        p = params_from_vector(thetas[i])
        s = initial_state_2026_q4()
        # Vary the balance sheet so both deficit and surplus regimes are exercised
        s = s._replace(
            core_fcf_annual=jnp.asarray(300.0 + 30.0 * i, dtype=jnp.float32),
            ai_debt_stock=jnp.asarray(5.0 + 20.0 * i, dtype=jnp.float32),
        )
        for t in range(6):
            acts = jax.random.randint(jax.random.fold_in(k_a, i * 100 + t), (NUM_AGENTS,), 0, NUM_ACTIONS)
            d0 = compute_diagnostics(s, p)
            s1 = _step_hist(s, acts, p, jax.random.fold_in(k_s, i * 100 + t))
            fcf = float(d0["hyperscaler_net_fcf"])
            gap = max(0.0, -fcf) * 0.25
            repay = max(0.0, fcf) * 0.25 * 0.35 + 0.06 * float(s1.refinancing_cliff_stress) * float(s.ai_debt_stock)
            repay = min(repay, float(s.ai_debt_stock) + gap)
            expected = min(4000.0, max(0.0, float(s.ai_debt_stock) + gap - repay))
            assert abs(float(s1.ai_debt_stock) - expected) < 1e-2 * max(1.0, expected), (i, t)
            assert float(s1.ai_debt_stock) >= 0.0
            s = s1


def test_fifo_queues_conserve():
    p = baseline_params()
    s = initial_state_2026_q4()
    acts = jnp.asarray([1, 1, 1, 1, 1, 1, 1], dtype=jnp.int32)
    s1 = _step_hist(s, acts, p, jax.random.PRNGKey(1))
    np.testing.assert_allclose(np.asarray(s1.gpu_vintages[:-1]), np.asarray(s.gpu_vintages[1:]), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(s1.gw_pipeline[:-1]), np.asarray(s.gw_pipeline[1:]), rtol=1e-6)
    np.testing.assert_allclose(
        np.asarray(s1.fab_nontaiwan_pipeline[:-1]), np.asarray(s.fab_nontaiwan_pipeline[1:]), rtol=1e-6
    )


# --------------------------------------------------------------------------------------------
# Catastrophe: transient shock + permanent flag
# --------------------------------------------------------------------------------------------

def test_catastrophe_shock_decays_and_flag_persists():
    p = baseline_params()
    s = initial_state_2026_q4()._replace(
        catastrophic_failure=jnp.asarray(1.0, dtype=jnp.float32),
        catastrophe_shock=jnp.asarray(1.0, dtype=jnp.float32),
    )
    acts = jnp.asarray([1, 1, 1, 1, 1, 1, 1], dtype=jnp.int32)
    for t in range(12):
        s = _step_hist(s, acts, p, jax.random.PRNGKey(10 + t))
    assert float(s.catastrophic_failure) == 1.0
    assert abs(float(s.catastrophe_shock) - config.CATASTROPHE_SHOCK_DECAY ** 12) < 1e-4


def test_catastrophe_capex_damage_is_bounded():
    """With a decaying shock, capex should not be driven to the floor (v5.3 compounded -28%/qtr forever)."""
    p = baseline_params()
    s = initial_state_2026_q4()._replace(
        catastrophic_failure=jnp.asarray(1.0, dtype=jnp.float32),
        catastrophe_shock=jnp.asarray(1.0, dtype=jnp.float32),
    )
    acts = jnp.asarray([1, 1, 1, 1, 1, 1, 1], dtype=jnp.int32)
    for t in range(20):
        s = _step_hist(s, acts, p, jax.random.PRNGKey(30 + t))
    assert float(s.capex_annual) > 200.0


# --------------------------------------------------------------------------------------------
# Rewards and credit-freeze mechanics
# --------------------------------------------------------------------------------------------

def test_rewards_depend_only_on_states():
    p = baseline_params()
    s0 = initial_state_2026_q4()
    s1 = _step_hist(s0, jnp.asarray([0, 1, 2, 3, 0, 1, 2], dtype=jnp.int32), p, jax.random.PRNGKey(2))
    r_a = compute_agent_rewards(s0, s1, jnp.asarray([0, 0, 0, 0, 0, 0, 0], dtype=jnp.int32), p)
    r_b = compute_agent_rewards(s0, s1, jnp.asarray([3, 3, 3, 3, 3, 3, 3], dtype=jnp.int32), p)
    np.testing.assert_allclose(np.asarray(r_a), np.asarray(r_b), atol=1e-6)


def test_credit_freeze_has_no_direct_revenue_penalty():
    """Freeze vs balanced finance action at the same state: revenue may differ only via the fleet channel (<2%)."""
    p = baseline_params()
    s0 = initial_state_2026_q4()
    a_bal = jnp.asarray([1, 1, 1, 1, 1, 1, 1], dtype=jnp.int32)
    a_frz = jnp.asarray([1, 3, 1, 1, 1, 1, 1], dtype=jnp.int32)
    r_bal = float(_step_hist(s0, a_bal, p, jax.random.PRNGKey(3)).ai_revenue_annual)
    r_frz = float(_step_hist(s0, a_frz, p, jax.random.PRNGKey(3)).ai_revenue_annual)
    assert abs(r_bal - r_frz) / r_bal < 0.02


# --------------------------------------------------------------------------------------------
# Ablation switches (step_quarter run un-jitted so the switch is re-read on every call)
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("switch", ["rsi_boost", "rsi_ceiling_floor"])
def test_ablation_switch_reduces_post_rsi_growth(switch):
    p = baseline_params()
    caps = jnp.asarray([5.5, 5.0, 5.8, 4.5, 3.0], dtype=jnp.float32)
    s0 = initial_state_2026_q4()._replace(
        rsi_activated=jnp.asarray(1.0, dtype=jnp.float32),
        cap_us_closed=caps,
        year=jnp.asarray(2030.0, dtype=jnp.float32),
    )
    acts = jnp.asarray([0, 1, 0, 1, 0, 0, 1], dtype=jnp.int32)
    key = jax.random.PRNGKey(4)
    p_low = p._replace(paradigm_ceiling=jnp.asarray(3.0, dtype=jnp.float32))  # make the ceiling bind
    with jax.disable_jit():
        on = step_quarter(s0, acts, p_low, key, historical_mode=True)
        old = config.MODEL_SWITCHES[switch]
        config.MODEL_SWITCHES[switch] = False
        try:
            off = step_quarter(s0, acts, p_low, key, historical_mode=True)
        finally:
            config.MODEL_SWITCHES[switch] = old
    gain_on = float(jnp.sum(on.cap_us_closed - caps))
    gain_off = float(jnp.sum(off.cap_us_closed - caps))
    assert gain_off < gain_on


# --------------------------------------------------------------------------------------------
# Behaviour prior
# --------------------------------------------------------------------------------------------

def test_heuristic_logits_and_policy_shapes():
    p = baseline_params()
    s = initial_state_2026_q4()
    lg = qre_heuristic_logits(s, p)
    assert lg.shape == (NUM_AGENTS, NUM_ACTIONS)
    a = qre_heuristic_policy(s, p, jax.random.PRNGKey(5))
    assert a.shape == (NUM_AGENTS,)


def test_behavior_prior_kl_pulls_policy_toward_heuristic():
    from marl_selfplay import init_team_params, _collect_marl_rollouts_jit, _ppo_update_jit, _BASE_PPO_OPT

    p14 = jnp.broadcast_to(jnp.asarray(list(baseline_params()), dtype=jnp.float32)[None, :], (8, len(list(baseline_params()))))
    arch = jnp.ones((5,), dtype=jnp.float32)
    pool = jax.tree.map(lambda x: x[None, ...], initial_state_2026_q4())

    def train(coef):
        net = init_team_params(jax.random.PRNGKey(6), hidden_dim=32)
        opt = _BASE_PPO_OPT.init(net)
        kl = None
        for u in range(6):
            batch, _ = _collect_marl_rollouts_jit(net, p14, arch, no_intervention(), pool, jax.random.PRNGKey(60 + u), 4, 16)
            net, opt, aux = _ppo_update_jit(
                net, opt, batch, jnp.asarray(0.0), jnp.asarray(3e-3), jax.random.PRNGKey(600 + u),
                num_envs=16, gamma=0.96, gae_lambda=0.95, clip_eps=0.2, ppo_epochs=2, num_minibatches=4,
                prior_kl_coef=jnp.asarray(coef),
            )
            kl = float(aux[5])
        return kl

    assert train(5.0) < train(0.0)


# --------------------------------------------------------------------------------------------
# Counterfactual bootstrap
# --------------------------------------------------------------------------------------------

def test_archetype_stratified_bootstrap_excludes_archetype_spread():
    from counterfactuals import _seed_clustered_bootstrap_ci90

    rng = np.random.default_rng(0)
    n_arch, reps, per = 5, 2, 200
    n_pop = n_arch * reps
    pop_idx = np.repeat(np.arange(n_pop), per)
    arch_effect = np.linspace(-1.0, 1.0, n_arch)
    diffs = arch_effect[pop_idx % n_arch] + rng.normal(0.0, 0.01, size=pop_idx.size)
    _, lo_s, hi_s = _seed_clustered_bootstrap_ci90(diffs, pop_idx, n_pop, np.random.default_rng(1), n_archetypes=n_arch)
    _, lo_m, hi_m = _seed_clustered_bootstrap_ci90(diffs, pop_idx, n_pop, np.random.default_rng(1), n_archetypes=None)
    assert (hi_s - lo_s) < 0.1 * (hi_m - lo_m)


# --------------------------------------------------------------------------------------------
# Baselines, initial states, parameter recovery
# --------------------------------------------------------------------------------------------

def test_gaussian_crps_known_value():
    from calibration import _gaussian_crps

    expected = 2.0 / math.sqrt(2.0 * math.pi) - 1.0 / math.sqrt(math.pi)
    assert abs(_gaussian_crps(0.0, 1.0, 0.0) - expected) < 1e-9


def test_initial_state_pool_keeps_stocks_consistent_with_capex():
    from calibration import sample_q16_initial_states

    smc6 = jnp.broadcast_to(jnp.asarray(list(baseline_params())[:config.NUM_SMC_PARAMS], dtype=jnp.float32)[None, :], (16, config.NUM_SMC_PARAMS))
    pool = sample_q16_initial_states(smc6, jax.random.PRNGKey(7), n_states=8)
    anchor = initial_state_2026_q4()
    ratio = np.asarray(pool.capex_annual) / float(anchor.capex_annual)
    np.testing.assert_allclose(
        np.asarray(pool.gpu_vintages).sum(axis=1), float(anchor.gpu_vintages.sum()) * ratio, rtol=1e-4
    )


def test_param_recovery_target_generator():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "param_recovery", Path(__file__).resolve().parent.parent / "validation" / "param_recovery.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    theta6 = jnp.asarray(list(baseline_params())[:config.NUM_SMC_PARAMS], dtype=jnp.float32)
    tg = mod.make_synthetic_targets(theta6, jax.random.PRNGKey(8), 0.25)
    for k in ("capex_annual", "gw_energized", "ai_revenue_annual"):
        assert tg[k].shape == (16,)
        assert bool(jnp.all(jnp.isfinite(tg[k])))
    assert "q16_shortfall" in tg
