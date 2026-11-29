"""
Stage 3D: Equilibrium Counterfactual Policy Testing (`do()`-Calculus) with Matched Control (v5.1).

Red-Team Fixes Applied:
1. Unconfounded Causal ATE via Matched Control Population:
   - Fine-tunes `control_adapted_pop` under `no_intervention()` with the EXACT same `horizon_quarters`,
     `finetune_updates`, LR/entropy schedule, and seed structure so `Equilibrium ATE = eq(interv) - eq(control_adapted)`
     has ZERO horizon-mismatch or optimizer-drift confounding!
   - Explicitly logs `placebo_drift = eq(control_adapted) - base` as an internal sanity check.
2. Unscrambled Naive (Fixed-Policy) Counterfactual:
   - Separates `obs_intervention` from `env_intervention`: the Naive run passes `obs_intervention = no_intervention()`
     into `build_agent_observations` (while `env_intervention = interv` drives `step_quarter`) so frozen baseline
     policies never receive un-trained intervention inputs, yielding a clean `lucas_adaptation_delta`!
"""

from __future__ import annotations
from typing import Dict, Tuple
import numpy as np
import jax
import jax.numpy as jnp

from config import (
    DO_INTERVENTIONS,
    EVAL_ACTION_TEMP,
    PolicyIntervention,
    no_intervention,
    initial_state_2026_q4,
    params_from_vector,
)
from sfc_physics import (
    step_quarter,
    build_agent_observations,
    compute_diagnostics,
)
from marl_selfplay import (
    ActorCriticParams,
    sample_marl_actions,
    finetune_population_under_intervention,
)

CF_METRIC_NAMES: Tuple[str, ...] = (
    "us_mean_cap",
    "us_china_gap",
    "ai_revenue_usd_b",
    "gw_energized",
    "max_capex_drawdown",
    "taiwan_ruptured",
    "rsi_activated",
    "broad_agi_activated",
    "alignment_assurance",
    "china_gdp_shock_pct",
)


def _eval_paired_policy_batch(
    horizon_quarters: int,
    posterior_particles: jnp.ndarray,
    marl_population: ActorCriticParams,
    env_intervention: PolicyIntervention,
    obs_intervention: PolicyIntervention,
    p_idx: jnp.ndarray,
    pop_idx: jnp.ndarray,
    r_keys: jnp.ndarray,
) -> jnp.ndarray:
    """Paired-seed rollout matrix with separate `env_intervention` and `obs_intervention`."""
    init_s = initial_state_2026_q4()
    thetas = posterior_particles[p_idx]

    def sim_one(theta_vec, m_idx, r_key):
        p = params_from_vector(theta_vec)
        net = jax.tree.map(lambda arr: arr[m_idx], marl_population)
        step_keys = jax.random.split(r_key, horizon_quarters)

        def body(s, k):
            k_obs, k_act, k_env = jax.random.split(k, 3)
            obs = build_agent_observations(s, p, k_obs, intervention=obs_intervention)
            acts, _, _ = sample_marl_actions(net, obs, k_act, temperature=EVAL_ACTION_TEMP)
            ns = step_quarter(s, acts, p, k_env, soft_jumps=False, intervention=env_intervention)
            return ns, None

        fs, _ = jax.lax.scan(body, init_s, step_keys)
        d = compute_diagnostics(fs, p)
        return jnp.asarray([
            d["us_mean"],
            d["us_china_gap"],
            fs.ai_revenue_annual,
            fs.gw_energized,
            fs.max_capex_drawdown,
            fs.taiwan_ruptured,
            fs.rsi_activated,
            fs.broad_agi_activated,
            fs.alignment_assurance,
            fs.china_gdp_shock_pct,
        ], dtype=jnp.float32)

    return jax.vmap(sim_one)(thetas, pop_idx, r_keys)


def _paired_bootstrap_ci90(diffs: np.ndarray, rng: np.random.Generator, n_boot: int = 500) -> Tuple[float, float, float]:
    n = diffs.shape[0]
    ate = float(np.mean(diffs))
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diffs[idx], axis=1)
    return ate, float(np.percentile(boot_means, 5)), float(np.percentile(boot_means, 95))


def run_equilibrium_do_counterfactuals(
    horizon_quarters: int,
    posterior_particles: jnp.ndarray,
    base_population: ActorCriticParams,
    finetune_updates: int = 30,
    finetune_num_envs: int = 512,
    eval_rollouts: int = 2048,
    seed: int = 8800,
) -> Dict:
    """
    Evaluate all 4 structural `do()` policy interventions against a matched fine-tuned control
    population to produce unconfounded Equilibrium ATEs (90% CIs) + clean Lucas-Critique Deltas!
    """
    n_post = posterior_particles.shape[0]
    n_pop = jax.tree.leaves(base_population)[0].shape[0]

    key = jax.random.PRNGKey(seed)
    k_p, k_m, k_r = jax.random.split(key, 3)
    p_idx = jax.random.randint(k_p, shape=(eval_rollouts,), minval=0, maxval=n_post)
    pop_idx = jax.random.randint(k_m, shape=(eval_rollouts,), minval=0, maxval=n_pop)
    r_keys = jax.random.split(k_r, eval_rollouts)

    eval_jit = jax.jit(
        lambda pop, env_iv, obs_iv: _eval_paired_policy_batch(
            horizon_quarters, posterior_particles, pop, env_iv, obs_iv, p_idx, pop_idx, r_keys
        )
    )

    no_iv = no_intervention()
    raw_base_mat = np.asarray(jax.device_get(eval_jit(base_population, no_iv, no_iv)), dtype=np.float64)

    # Matched Control Population: fine-tuned under `no_intervention()` at identical horizon & schedule!
    control_adapted_pop = finetune_population_under_intervention(
        base_population=base_population,
        posterior_particles=posterior_particles,
        intervention=no_iv,
        horizon_quarters=horizon_quarters,
        num_envs=finetune_num_envs,
        finetune_updates=finetune_updates,
        base_seed=seed + 500,
    )
    ctrl_mat = np.asarray(jax.device_get(eval_jit(control_adapted_pop, no_iv, no_iv)), dtype=np.float64)

    baseline_means = {
        CF_METRIC_NAMES[j]: round(float(np.mean(ctrl_mat[:, j])), 4)
        for j in range(len(CF_METRIC_NAMES))
    }
    placebo_drift = {
        CF_METRIC_NAMES[j]: round(float(np.mean(ctrl_mat[:, j] - raw_base_mat[:, j])), 4)
        for j in range(len(CF_METRIC_NAMES))
    }

    rng = np.random.default_rng(seed + 17)
    interventions_out = {}

    for i_idx, (do_key, do_spec) in enumerate(DO_INTERVENTIONS.items()):
        interv = do_spec["policy"]

        # 1. Clean Naive (Fixed-Policy) Counterfactual: hold `control_adapted_pop` fixed with obs_iv=no_iv
        naive_mat = np.asarray(jax.device_get(eval_jit(control_adapted_pop, interv, no_iv)), dtype=np.float64)

        # 2. Equilibrium Counterfactual: rival MARL re-optimized with full policy visibility (obs_iv=interv)
        adapted_pop = finetune_population_under_intervention(
            base_population=base_population,
            posterior_particles=posterior_particles,
            intervention=interv,
            horizon_quarters=horizon_quarters,
            num_envs=finetune_num_envs,
            finetune_updates=finetune_updates,
            base_seed=seed + 1000 + i_idx * 311,
        )
        eq_mat = np.asarray(jax.device_get(eval_jit(adapted_pop, interv, interv)), dtype=np.float64)

        ate_report = {}
        for j, mname in enumerate(CF_METRIC_NAMES):
            eq_diff = eq_mat[:, j] - ctrl_mat[:, j]
            naive_diff = naive_mat[:, j] - ctrl_mat[:, j]
            ate, lo90, hi90 = _paired_bootstrap_ci90(eq_diff, rng, n_boot=500)
            naive_ate = float(np.mean(naive_diff))
            ate_report[mname] = {
                "equilibrium_ate": round(ate, 4),
                "ci90": [round(lo90, 4), round(hi90, 4)],
                "significant_90pct": bool((lo90 > 0.0) or (hi90 < 0.0)),
                "naive_unadapted_ate": round(naive_ate, 4),
                "lucas_adaptation_delta": round(ate - naive_ate, 4),
                "post_intervention_mean": round(float(np.mean(eq_mat[:, j])), 4),
            }

        interventions_out[do_key] = {
            "label": do_spec["label"],
            "description": do_spec["description"],
            "finetune_updates": finetune_updates,
            "eval_rollouts": eval_rollouts,
            "ate_by_metric": ate_report,
        }

    return {
        "horizon_quarters": horizon_quarters,
        "eval_rollouts": eval_rollouts,
        "matched_control_baseline_means": baseline_means,
        "matched_control_placebo_drift": placebo_drift,
        "interventions": interventions_out,
    }
