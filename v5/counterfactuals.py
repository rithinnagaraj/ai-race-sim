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
    MacroState,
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
    "catastrophic_failure",
    "refinancing_cliff_ever",
    "china_gdp_shock_pct",
)


def _eval_paired_policy_batch(
    horizon_quarters: int,
    posterior_particles: jnp.ndarray,
    marl_population: ActorCriticParams,
    env_intervention: PolicyIntervention,
    obs_intervention: PolicyIntervention,
    init_state_pool: MacroState,
    p_idx: jnp.ndarray,
    s_idx: jnp.ndarray,
    pop_idx: jnp.ndarray,
    r_keys: jnp.ndarray,
) -> jnp.ndarray:
    """Paired-seed rollout matrix with separate `env_intervention`, `obs_intervention` & Stage-1 initial states."""
    thetas = posterior_particles[p_idx]
    init_states = jax.tree.map(lambda a: a[s_idx], init_state_pool)

    def sim_one(theta_vec, init_s, m_idx, r_key):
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
            fs.catastrophic_failure,
            (fs.max_refinancing_cliff >= 0.50).astype(jnp.float32),
            fs.china_gdp_shock_pct,
        ], dtype=jnp.float32)

    return jax.vmap(sim_one)(thetas, init_states, pop_idx, r_keys)


def _seed_clustered_bootstrap_ci90(
    diffs: np.ndarray,
    pop_idx_np: np.ndarray,
    n_pop: int,
    rng: np.random.Generator,
    n_boot: int = 500,
    n_archetypes: int | None = None,
) -> Tuple[float, float, float]:
    """
    Cluster bootstrap over MARL population members plus within-member rollout SE.

    v5.4: when the population holds >1 independent training seed per archetype
    (member i -> archetype i % n_archetypes), seeds are resampled WITHIN each archetype and archetype
    means are averaged with fixed equal weights. The CI then reflects training-seed noise and rollout
    noise, not differences between behaviour archetypes (which are a modelling choice, reported
    separately). With one seed per archetype this falls back to resampling members, as in v5.3, and
    the CI mixes archetype differences with training noise.
    """
    ate = float(np.mean(diffs))
    n_arch = n_pop if n_archetypes is None else int(n_archetypes)
    if n_pop > n_arch >= 1:
        groups = [diffs[pop_idx_np == m] for m in range(n_pop)]
        means = np.asarray([float(np.mean(g)) if g.size > 0 else ate for g in groups], dtype=np.float64)
        ses = np.asarray(
            [float(np.std(g, ddof=1) / np.sqrt(max(1, g.size))) if g.size > 1 else 0.0 for g in groups],
            dtype=np.float64,
        )
        members_by_arch = [np.arange(a, n_pop, n_arch) for a in range(n_arch)]
        boot_means = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            arch_vals = []
            for mem in members_by_arch:
                draw = rng.choice(mem, size=mem.size, replace=True)
                arch_vals.append(float(np.mean(means[draw] + rng.normal(0.0, 1.0, size=mem.size) * ses[draw])))
            boot_means[b] = float(np.mean(arch_vals))
        return ate, float(np.percentile(boot_means, 5)), float(np.percentile(boot_means, 95))
    if n_pop <= 1:
        n = diffs.shape[0]
        idx = rng.integers(0, n, size=(n_boot, n))
        bm = np.mean(diffs[idx], axis=1)
        return ate, float(np.percentile(bm, 5)), float(np.percentile(bm, 95))

    seed_groups = [diffs[pop_idx_np == s] for s in range(n_pop)]
    seed_means = np.asarray([float(np.mean(g)) if g.size > 0 else ate for g in seed_groups], dtype=np.float64)
    seed_ses = np.asarray(
        [float(np.std(g, ddof=1) / np.sqrt(max(1, g.size))) if g.size > 1 else 0.0 for g in seed_groups],
        dtype=np.float64,
    )
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_draw = rng.integers(0, n_pop, size=n_pop)
        # Include both across-seed variation and within-seed rollout SE
        boot_means[b] = float(np.mean(seed_means[s_draw] + rng.normal(0.0, 1.0, size=n_pop) * seed_ses[s_draw]))
    return ate, float(np.percentile(boot_means, 5)), float(np.percentile(boot_means, 95))


def run_equilibrium_do_counterfactuals(
    horizon_quarters: int,
    posterior_particles: jnp.ndarray,
    base_population: ActorCriticParams,
    finetune_updates: int = 30,
    finetune_num_envs: int = 512,
    eval_rollouts: int = 2048,
    seed: int = 8800,
    init_state_pool: MacroState | None = None,
    n_archetypes: int | None = None,
) -> Dict:
    """
    Evaluate all 4 structural `do()` policy interventions against a matched fine-tuned control
    population with seed-clustered 90% CIs, explicit `catastrophic_failure` ATE, and placebo-noise flags!
    """
    if init_state_pool is None:
        init_state_pool = jax.tree.map(lambda x: x[None, ...], initial_state_2026_q4())
    n_post = posterior_particles.shape[0]
    n_init = int(init_state_pool.quarter.shape[0])
    n_pop = jax.tree.leaves(base_population)[0].shape[0]

    key = jax.random.PRNGKey(seed)
    k_p, k_s, k_m, k_r = jax.random.split(key, 4)
    p_idx = jax.random.randint(k_p, shape=(eval_rollouts,), minval=0, maxval=n_post)
    s_idx = jax.random.randint(k_s, shape=(eval_rollouts,), minval=0, maxval=n_init)
    pop_idx = jax.random.randint(k_m, shape=(eval_rollouts,), minval=0, maxval=n_pop)
    pop_idx_np = np.asarray(jax.device_get(pop_idx), dtype=np.int32)
    r_keys = jax.random.split(k_r, eval_rollouts)

    eval_jit = jax.jit(
        lambda pop, env_iv, obs_iv: _eval_paired_policy_batch(
            horizon_quarters, posterior_particles, pop, env_iv, obs_iv, init_state_pool, p_idx, s_idx, pop_idx, r_keys
        )
    )

    no_iv = no_intervention()
    raw_base_mat = np.asarray(jax.device_get(eval_jit(base_population, no_iv, no_iv)), dtype=np.float64)

    control_adapted_pop = finetune_population_under_intervention(
        base_population=base_population,
        posterior_particles=posterior_particles,
        intervention=no_iv,
        horizon_quarters=horizon_quarters,
        num_envs=finetune_num_envs,
        finetune_updates=finetune_updates,
        base_seed=seed + 500,
        init_state_pool=init_state_pool,
        n_archetypes=n_archetypes,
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

        naive_mat = np.asarray(jax.device_get(eval_jit(control_adapted_pop, interv, no_iv)), dtype=np.float64)

        adapted_pop = finetune_population_under_intervention(
            base_population=base_population,
            posterior_particles=posterior_particles,
            intervention=interv,
            horizon_quarters=horizon_quarters,
            num_envs=finetune_num_envs,
            finetune_updates=finetune_updates,
            base_seed=seed + 1000 + i_idx * 311,
            init_state_pool=init_state_pool,
            n_archetypes=n_archetypes,
        )
        eq_mat = np.asarray(jax.device_get(eval_jit(adapted_pop, interv, interv)), dtype=np.float64)

        ate_report = {}
        for j, mname in enumerate(CF_METRIC_NAMES):
            eq_diff = eq_mat[:, j] - ctrl_mat[:, j]
            naive_diff = naive_mat[:, j] - ctrl_mat[:, j]
            ate, lo90, hi90 = _seed_clustered_bootstrap_ci90(
                eq_diff, pop_idx_np, n_pop, rng, n_boot=500, n_archetypes=n_archetypes
            )
            naive_ate = float(np.mean(naive_diff))
            p_drift = abs(float(placebo_drift[mname]))
            ci_sig = bool((lo90 > 0.0) or (hi90 < 0.0))
            exceeds_placebo = bool(abs(ate) > max(1e-4, 1.5 * p_drift))
            ate_report[mname] = {
                "equilibrium_ate": round(ate, 4),
                "ci90": [round(lo90, 4), round(hi90, 4)],
                "significant_90pct": ci_sig,
                "exceeds_placebo_drift": exceeds_placebo,
                "signal_status": "SIGNAL" if (ci_sig and exceeds_placebo) else "BELOW_PLACEBO_OR_CI_NOISE",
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
