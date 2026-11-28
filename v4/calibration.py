"""
Stage 1: 2022–2026 Historical Bayesian Calibration (Pure JAX, GPU-Accelerated).

Infers the joint posterior distribution P(theta | Y_2024, Y_2026) over all 10 structural
parameters using a two-step Bayesian pipeline:
  1. Differentiable MAP Warm-Start (`optax.adam` on the smooth `soft_jumps=True` simulator)
     to verify gradient identifiability and locate the high-density posterior mode.
  2. Adaptive Tempered Sequential Monte Carlo (SMC / Likelihood-Tempered Particle Filter)
     over the EXACT discrete-jump stochastic simulator (`soft_jumps=False`), automatically
     stepping inverse temperature beta: 0 -> 1 via bisection to keep Effective Sample Size
     (ESS >= 0.60 * N), with adaptive covariance Random-Walk Metropolis-Hastings rejuvenation.

Outputs:
- Posterior parameter particles (N_particles, 10) passed directly into Stage 2 & Stage 3!
- Posterior mean, std, 90% credible intervals, ESS trace, and Posterior Predictive Check (PPC)
  against Q4 2024 and Q4 2026 empirical anchors.
"""

from __future__ import annotations
from typing import Dict, Tuple
import jax
import jax.numpy as jnp
import optax

from config import (
    PARAM_NAMES,
    HISTORICAL_OBSERVATIONS,
    initial_state_2022_q4,
    params_from_vector,
    prior_bounds_arrays,
)
from sfc_physics import (
    step_quarter,
    compute_diagnostics,
    qre_heuristic_policy,
)


def _unconstrained_to_params_vec(z: jnp.ndarray, lows: jnp.ndarray, highs: jnp.ndarray) -> jnp.ndarray:
    return lows + (highs - lows) * jax.nn.sigmoid(z)


def _params_vec_to_unconstrained(theta: jnp.ndarray, lows: jnp.ndarray, highs: jnp.ndarray) -> jnp.ndarray:
    u = jnp.clip((theta - lows) / jnp.maximum(1e-6, highs - lows), 1e-4, 1.0 - 1e-4)
    return jnp.log(u / (1.0 - u))


def log_prior_density(theta_vec: jnp.ndarray) -> jnp.ndarray:
    """Truncated Gaussian log-prior on the 10 structural parameters."""
    lows, highs, means, stds = prior_bounds_arrays()
    in_bounds = jnp.all((theta_vec >= lows) & (theta_vec <= highs), axis=-1)
    quad = -0.5 * jnp.sum(((theta_vec - means) / stds) ** 2, axis=-1)
    return jnp.where(in_bounds, quad, -1e9)


def simulate_2022_to_2026_summary(
    theta_vec: jnp.ndarray,
    key: jax.Array,
    soft_jumps: bool = False,
) -> Dict[str, jnp.ndarray]:
    """Run one 16-quarter rollout Q4 2022 -> Q4 2026 and extract Q8 (2024) & Q16 (2026) observables."""
    p = params_from_vector(theta_vec)
    init_s = initial_state_2022_q4()
    step_keys = jax.random.split(key, 16)

    def scan_body(s, k):
        k_act, k_env = jax.random.split(k)
        actions = qre_heuristic_policy(s, p, k_act)
        ns = step_quarter(s, actions, p, k_env, soft_jumps=soft_jumps)
        return ns, ns

    final_s, traj = jax.lax.scan(scan_body, init_s, step_keys)
    s_q8 = jax.tree.map(lambda arr: arr[7], traj)   # Q4 2024 (index 7 = 8th quarter)
    s_q16 = final_s                                 # Q4 2026 (index 15 = 16th quarter)
    d_q16 = compute_diagnostics(s_q16, p)

    return {
        "q8_capex": s_q8.capex_annual,
        "q8_gw": s_q8.gw_energized,
        "q8_rev": s_q8.ai_revenue_annual,
        "q8_code": s_q8.cap_us_closed[0],
        "q16_capex": s_q16.capex_annual,
        "q16_gw": s_q16.gw_energized,
        "q16_shortfall": d_q16["power_shortfall"],
        "q16_rev": s_q16.ai_revenue_annual,
        "q16_code": s_q16.cap_us_closed[0],
        "q16_open_gap": d_q16["us_open_gap"],
        "q16_hbm": s_q16.hbm_adequacy,
        "q16_disp": s_q16.displacement_rate,
        "q16_rsi": s_q16.rsi_activated,
        "q16_taiwan": s_q16.taiwan_ruptured,
        "q16_neg_fcf": (d_q16["hyperscaler_net_fcf"] < 0.0).astype(jnp.float32),
    }


def log_likelihood_from_summary(summ: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Gaussian observation log-likelihood across Q4 2024 + Q4 2026 empirical checkpoints."""
    obs8 = HISTORICAL_OBSERVATIONS["q8_2024"]
    obs16 = HISTORICAL_OBSERVATIONS["q16_2026"]

    terms = [
        (summ["q8_capex"],     obs8["capex_annual"]),
        (summ["q8_gw"],        obs8["gw_energized"]),
        (summ["q8_rev"],       obs8["ai_revenue_annual"]),
        (summ["q8_code"],      obs8["us_code_math"]),
        (summ["q16_capex"],    obs16["capex_annual"]),
        (summ["q16_gw"],       obs16["gw_energized"]),
        (summ["q16_shortfall"],obs16["power_shortfall"]),
        (summ["q16_rev"],      obs16["ai_revenue_annual"]),
        (summ["q16_code"],     obs16["us_code_math"]),
        (summ["q16_open_gap"], obs16["us_open_gap"]),
        (summ["q16_hbm"],      obs16["hbm_adequacy"]),
        (summ["q16_disp"],     obs16["displacement_rate"]),
        (summ["q16_rsi"],      obs16["rsi_not_yet_active"]),
        (summ["q16_taiwan"],   obs16["taiwan_intact"]),
    ]
    ll = jnp.asarray(0.0, dtype=jnp.float32)
    for pred, (target, sigma) in terms:
        ll = ll - 0.5 * ((pred - target) / sigma) ** 2
    return ll


def run_differentiable_map_warmstart(
    key: jax.Array,
    num_steps: int = 200,
    crn_replicates: int = 8,
    lr: float = 0.03,
) -> Tuple[jnp.ndarray, float]:
    """
    Smooth differentiable MAP optimization via `optax.adam` over `soft_jumps=True` rollouts.
    Uses Common Random Numbers (CRN) across `crn_replicates` for low-variance gradients.
    """
    lows, highs, means, _ = prior_bounds_arrays()
    z_init = _params_vec_to_unconstrained(means, lows, highs)
    crn_keys = jax.random.split(key, crn_replicates)

    def loss_fn(z):
        theta = _unconstrained_to_params_vec(z, lows, highs)
        summs = jax.vmap(lambda k: simulate_2022_to_2026_summary(theta, k, soft_jumps=True))(crn_keys)
        lls = jax.vmap(log_likelihood_from_summary)(summs)
        lp = log_prior_density(theta)
        return -(jnp.mean(lls) + lp)

    optimizer = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(lr))
    opt_state = optimizer.init(z_init)

    @jax.jit
    def opt_step(carry, _):
        z, st = carry
        loss, grads = jax.value_and_grad(loss_fn)(z)
        grads = jnp.nan_to_num(grads, nan=0.0, posinf=0.0, neginf=0.0)
        updates, st = optimizer.update(grads, st, z)
        z = optax.apply_updates(z, updates)
        return (z, st), loss

    (z_final, _), losses = jax.lax.scan(opt_step, (z_init, opt_state), None, length=num_steps)
    theta_map = _unconstrained_to_params_vec(z_final, lows, highs)
    return theta_map, float(losses[-1])


def run_tempered_smc_calibration(
    key: jax.Array,
    n_particles: int = 4096,
    max_smc_steps: int = 12,
    ess_target_ratio: float = 0.60,
    mh_rejuv_steps: int = 3,
    map_steps: int = 200,
) -> Dict:
    """
    GPU-vectorized Adaptive Tempered SMC Calibration over the exact discrete-jump simulator.
    Returns posterior particles (n_particles, 10) + full posterior predictive diagnostics.
    """
    k_map, k_init, k_loop = jax.random.split(key, 3)
    lows, highs, means, stds = prior_bounds_arrays()

    # Step 1: Differentiable MAP warm-start (for diagnostics & proposal scale reference)
    theta_map, final_map_loss = run_differentiable_map_warmstart(k_map, num_steps=map_steps)

    # Step 2: Sample initial particles from the truncated Gaussian prior
    z_raw = jax.random.normal(k_init, shape=(n_particles, len(PARAM_NAMES)), dtype=jnp.float32)
    particles = jnp.clip(means[None, :] + stds[None, :] * z_raw, lows[None, :], highs[None, :])

    # Evaluate exact stochastic log-likelihood (averaged over 8 replicates per particle for low-variance SMC)
    n_replicates = 8

    @jax.jit
    def eval_batch_ll(thetas: jnp.ndarray, eval_key: jax.Array) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
        p_keys = jax.random.split(eval_key, thetas.shape[0])

        def eval_one(th, k):
            r_keys = jax.random.split(k, n_replicates)
            summs = jax.vmap(lambda rk: simulate_2022_to_2026_summary(th, rk, soft_jumps=False))(r_keys)
            lls = jax.vmap(log_likelihood_from_summary)(summs)
            # Unbiased log-mean-exp marginal likelihood estimate over stochastic trajectories
            lme = jax.scipy.special.logsumexp(lls) - jnp.log(float(n_replicates))
            mean_summ = jax.tree.map(lambda x: jnp.mean(x, axis=0), summs)
            return lme, mean_summ

        return jax.vmap(eval_one)(thetas, p_keys)

    @jax.jit
    def mh_rejuvenation_step(
        thetas: jnp.ndarray,
        lls: jnp.ndarray,
        beta: jnp.ndarray,
        prop_chol: jnp.ndarray,
        step_key: jax.Array,
    ):
        k_prop, k_eval, k_acc = jax.random.split(step_key, 3)
        eps = jax.random.normal(k_prop, shape=thetas.shape, dtype=jnp.float32)
        cand = thetas + eps @ prop_chol.T
        in_bounds = jnp.all((cand >= lows[None, :]) & (cand <= highs[None, :]), axis=-1)
        cand_clipped = jnp.clip(cand, lows[None, :], highs[None, :])

        cand_lls, cand_summs = eval_batch_ll(cand_clipped, k_eval)
        lp_curr = log_prior_density(thetas)
        lp_cand = log_prior_density(cand_clipped)

        log_alpha = (lp_cand + beta * cand_lls) - (lp_curr + beta * lls)
        log_alpha = jnp.where(in_bounds, log_alpha, -1e9)
        u = jnp.log(jnp.maximum(1e-12, jax.random.uniform(k_acc, shape=(thetas.shape[0],), dtype=jnp.float32)))
        accept = u < log_alpha

        new_thetas = jnp.where(accept[:, None], cand_clipped, thetas)
        new_lls = jnp.where(accept, cand_lls, lls)
        return new_thetas, new_lls, jnp.mean(accept.astype(jnp.float32)), cand_summs

    k_eval0, k_loop = jax.random.split(k_loop)
    lls, last_summs = eval_batch_ll(particles, k_eval0)

    beta = 0.0
    beta_schedule = [0.0]
    ess_trace = [float(n_particles)]
    accept_trace = []

    for step_idx in range(max_smc_steps):
        if beta >= 1.0 - 1e-5:
            break

        # Bisection on delta_beta in (0, 1 - beta] to match target ESS
        lo_db, hi_db = 0.0, 1.0 - beta
        ll_np = jax.device_get(lls)

        def compute_ess(db: float) -> float:
            lw = db * ll_np
            lw = lw - jnp.max(lw)
            w = jnp.exp(lw)
            w_sum = jnp.sum(w)
            return float((w_sum * w_sum) / jnp.maximum(1e-12, jnp.sum(w * w)))

        if compute_ess(hi_db) >= ess_target_ratio * n_particles:
            db = hi_db
        else:
            for _ in range(18):
                mid = 0.5 * (lo_db + hi_db)
                if compute_ess(mid) >= ess_target_ratio * n_particles:
                    lo_db = mid
                else:
                    hi_db = mid
            db = max(0.02, lo_db)

        beta = min(1.0, beta + db)
        beta_schedule.append(round(beta, 4))

        # Systematic resampling using tempered weights
        log_w = db * lls
        log_w = log_w - jnp.max(log_w)
        w = jnp.exp(log_w)
        w = w / jnp.sum(w)
        ess = float(1.0 / jnp.sum(w * w))
        ess_trace.append(round(ess, 1))

        k_res, k_mh, k_loop = jax.random.split(k_loop, 3)
        cdf = jnp.cumsum(w)
        u0 = jax.random.uniform(k_res, dtype=jnp.float32) / n_particles
        positions = u0 + jnp.arange(n_particles, dtype=jnp.float32) / n_particles
        idx = jnp.clip(jnp.searchsorted(cdf, positions), 0, n_particles - 1)
        particles = particles[idx]
        lls = lls[idx]

        # Empirical covariance Cholesky for adaptive RW-MH rejuvenation (with guaranteed SPD jitter)
        centered = particles - jnp.mean(particles, axis=0, keepdims=True)
        cov = (centered.T @ centered) / max(1, n_particles - 1)
        dim = len(PARAM_NAMES)
        scale = (2.38 ** 2) / dim * 0.45
        cov_reg = scale * cov + (1e-4 * (stds ** 2)) * jnp.eye(dim, dtype=jnp.float32)
        cov_reg = 0.5 * (cov_reg + cov_reg.T)
        prop_chol = jnp.linalg.cholesky(cov_reg)

        mh_keys = jax.random.split(k_mh, mh_rejuv_steps)
        acc_rates = []
        for mk in mh_keys:
            particles, lls, acc, last_summs = mh_rejuvenation_step(
                particles, lls, jnp.asarray(beta, dtype=jnp.float32), prop_chol, mk
            )
            acc_rates.append(float(acc))
        accept_trace.append(round(sum(acc_rates) / len(acc_rates), 3))

    # Final Posterior Predictive Check (PPC) using converged posterior particles
    k_ppc = jax.random.fold_in(k_loop, 999)
    _, ppc_summs = eval_batch_ll(particles, k_ppc)

    p_np = jax.device_get(particles)
    posterior_summary = {}
    for j, name in enumerate(PARAM_NAMES):
        col = p_np[:, j]
        posterior_summary[name] = {
            "prior_mean": float(means[j]),
            "map_estimate": round(float(theta_map[j]), 4),
            "post_mean": round(float(col.mean()), 4),
            "post_std": round(float(col.std()), 4),
            "ci90": [round(float(jnp.percentile(col, 5)), 4), round(float(jnp.percentile(col, 95)), 4)],
        }

    ppc_report = {}
    ppc_targets = {
        "q8_capex": HISTORICAL_OBSERVATIONS["q8_2024"]["capex_annual"],
        "q8_gw": HISTORICAL_OBSERVATIONS["q8_2024"]["gw_energized"],
        "q16_capex": HISTORICAL_OBSERVATIONS["q16_2026"]["capex_annual"],
        "q16_gw": HISTORICAL_OBSERVATIONS["q16_2026"]["gw_energized"],
        "q16_shortfall": HISTORICAL_OBSERVATIONS["q16_2026"]["power_shortfall"],
        "q16_rev": HISTORICAL_OBSERVATIONS["q16_2026"]["ai_revenue_annual"],
        "q16_code": HISTORICAL_OBSERVATIONS["q16_2026"]["us_code_math"],
        "q16_open_gap": HISTORICAL_OBSERVATIONS["q16_2026"]["us_open_gap"],
        "q16_hbm": HISTORICAL_OBSERVATIONS["q16_2026"]["hbm_adequacy"],
        "q16_disp": HISTORICAL_OBSERVATIONS["q16_2026"]["displacement_rate"],
    }
    in_90_count = 0
    for k_obs, (target, sigma) in ppc_targets.items():
        vals = jax.device_get(ppc_summs[k_obs])
        p05, p50, p95 = float(jnp.percentile(vals, 5)), float(jnp.percentile(vals, 50)), float(jnp.percentile(vals, 95))
        in_90 = (target >= p05) and (target <= p95)
        if in_90:
            in_90_count += 1
        ppc_report[k_obs] = {
            "empirical_target": target,
            "ppc_median": round(p50, 3),
            "ppc_ci90": [round(p05, 3), round(p95, 3)],
            "z_score": round((target - float(vals.mean())) / max(1e-6, float(vals.std())), 2),
            "within_90pct_ppc": in_90,
        }

    return {
        "posterior_particles": particles,  # jax.Array (n_particles, 10)
        "theta_map": theta_map,
        "diagnostics": {
            "n_particles": n_particles,
            "final_beta": round(beta, 4),
            "beta_schedule": beta_schedule,
            "ess_trace": ess_trace,
            "mh_accept_trace": accept_trace,
            "map_final_loss": round(final_map_loss, 3),
            "ppc_targets_within_90pct": f"{in_90_count}/{len(ppc_targets)}",
            "ppc_negative_fcf_rate_pct": round(float(jnp.mean(ppc_summs["q16_neg_fcf"])) * 100.0, 1),
            "ppc_pre_rsi_rate_pct": round(float(jnp.mean(1.0 - ppc_summs["q16_rsi"])) * 100.0, 1),
            "posterior_summary": posterior_summary,
            "posterior_predictive_check": ppc_report,
        },
    }
