"""
Stage 3B: 2-Stage Strategic Fork Tree Evaluation + GPU Au & Beck Subset Simulation (v5.1 Post-Red-Team).

Red-Team Fixes Applied:
1. Strategic Fork Tree:
   - Uses paired CRN (`k_base`) across all Year-1 and Year-2 forks for low-variance leverage scores.
   - Extracts `vals_hist[min(4, horizon-1)]` (post-Year-1 continuation critic value) instead of `vals_hist[0]`.
   - Unified `EVAL_ACTION_TEMP = 1.0`.
2. Au & Beck Multilevel Subset Simulation:
   - Enforces exact divisibility `n_per_level = n_keep * chain_len` (eliminating upward sorted-chain
     truncation bias!).
   - Computes empirical `p_lvl = mean(scores >= thresh)` (handles ties cleanly).
   - Estimates actual Au & Beck within-level Markov chain correlation `1 + gamma_k` from the
     `(n_keep, chain_len)` indicator matrix instead of hardcoding `2.2`.
   - Computes true **log-normal 95% CIs** (`[prob*exp(-1.96*s), min(1, prob*exp(1.96*s))]`,
     `s = sqrt(log(1 + cv^2))`) and includes chain correlation inflation in zero-hit upper bounds.
   - Evaluates `systemic_credit_collapse` (`g2`) on path-max `max_credit_spread_bps` &
     `max_refinancing_cliff` so mid-horizon credit collapses are never missed!
"""

from __future__ import annotations
import math
from typing import Dict, List, Tuple
import numpy as np
import jax
import jax.numpy as jnp

from config import (
    NUM_AGENTS,
    EVAL_ACTION_TEMP,
    CAP_AI_RD,
    CAP_CYBER_BIO,
    MacroState,
    initial_state_2026_q4,
    params_from_vector,
)
from sfc_physics import (
    step_quarter,
    build_agent_observations,
    compute_diagnostics,
    mean_cap,
)
from marl_selfplay import ActorCriticParams, forward_all_agents, sample_marl_actions

STRATEGIC_FORKS: List[Dict] = [
    {"id": "us_all_in_rsi",         "label": "US Labs Aggressive RSI + Supercycle Leverage",       "overrides": ((0, 0), (1, 0))},
    {"id": "us_secret_natsec",      "label": "US Labs Secret Hoard + DoD NatSec Co-Option",        "overrides": ((0, 3), (4, 2))},
    {"id": "wall_st_credit_freeze", "label": "Credit Freeze Deleveraging + Inference Pivot",       "overrides": ((1, 3), (0, 2))},
    {"id": "open_weight_blitz",     "label": "Open-Weight Efficiency Dump + China Soft Power",     "overrides": ((2, 0), (3, 1))},
    {"id": "china_espionage_blitz", "label": "China Weight Espionage + US Export/Cyber Crackdown", "overrides": ((3, 2), (4, 1))},
    {"id": "china_taiwan_coercion", "label": "Beijing Taiwan/Rare-Earth Coercion Escalation",      "overrides": ((3, 3), (4, 2))},
    {"id": "safety_treaty_push",    "label": "US Safety-Gated Scale + Binding Licensing/Treaty",   "overrides": ((0, 1), (4, 3), (6, 3))},
    {"id": "gulf_allied_surge",     "label": "Gulf Sovereign Bridge + Hyperscaler Supercycle",     "overrides": ((5, 1), (1, 0))},
]


def _make_override_arrays(overrides: Tuple[Tuple[int, int], ...]) -> Tuple[jnp.ndarray, jnp.ndarray]:
    mask = jnp.zeros((NUM_AGENTS,), dtype=jnp.bool_)
    vals = jnp.zeros((NUM_AGENTS,), dtype=jnp.int32)
    for agent_idx, act_idx in overrides:
        mask = mask.at[agent_idx].set(True)
        vals = vals.at[agent_idx].set(act_idx)
    return mask, vals


def _run_batch_with_fork(
    horizon_quarters: int,
    posterior_particles: jnp.ndarray,
    marl_population: ActorCriticParams,
    fork_mask_y1: jnp.ndarray,
    fork_vals_y1: jnp.ndarray,
    fork_mask_y2: jnp.ndarray,
    fork_vals_y2: jnp.ndarray,
    n_rollouts: int,
    key: jax.Array,
    init_state_pool: MacroState | None = None,
) -> Dict[str, jnp.ndarray]:
    n_post = posterior_particles.shape[0]
    n_pop = jax.tree.leaves(marl_population)[0].shape[0]
    if init_state_pool is None:
        init_state_pool = jax.tree.map(lambda x: x[None, ...], initial_state_2026_q4())
    n_init = int(init_state_pool.quarter.shape[0])

    k_p, k_m, k_r = jax.random.split(key, 3)
    p_idx = jax.random.randint(k_p, shape=(n_rollouts,), minval=0, maxval=n_post)
    pop_idx = jax.random.randint(k_m, shape=(n_rollouts,), minval=0, maxval=n_pop)
    thetas = posterior_particles[p_idx]
    # v5.5: start from the sampled Q4-2026 state pool (paired to the particle index, as in the tails)
    init_states = jax.tree.map(lambda a: a[p_idx % n_init], init_state_pool)
    r_keys = jax.random.split(k_r, n_rollouts)
    post_y1_idx = min(4, horizon_quarters - 1)

    def rollout_one(theta_vec, init_s, m_idx, r_key):
        p = params_from_vector(theta_vec)
        team_net = jax.tree.map(lambda arr: arr[m_idx], marl_population)
        step_keys = jax.random.split(r_key, horizon_quarters)

        def body(s, q_and_k):
            q_idx, k = q_and_k
            k_obs, k_act, k_env = jax.random.split(k, 3)
            obs = build_agent_observations(s, p, k_obs)
            actions, _, vals = sample_marl_actions(team_net, obs, k_act, temperature=EVAL_ACTION_TEMP)
            in_y1 = q_idx < 4
            in_y2 = (q_idx >= 4) & (q_idx < 8)
            actions = jnp.where(in_y1 & fork_mask_y1, fork_vals_y1, actions)
            actions = jnp.where(in_y2 & fork_mask_y2, fork_vals_y2, actions)
            ns = step_quarter(s, actions, p, k_env, soft_jumps=False)
            return ns, vals

        final_s, vals_hist = jax.lax.scan(body, init_s, (jnp.arange(horizon_quarters), step_keys))
        d = compute_diagnostics(final_s, p)
        return {
            "us_mean_cap": d["us_mean"],
            "us_china_gap": d["us_china_gap"],
            "revenue": final_s.ai_revenue_annual,
            "max_dd": final_s.max_capex_drawdown,
            "taiwan": final_s.taiwan_ruptured,
            "catastrophic": final_s.catastrophic_failure,
            "rsi": final_s.rsi_activated,
            "broad_agi": final_s.broad_agi_activated,
            "treaty": (final_s.treaty_strength >= 0.45).astype(jnp.float32),
            # Post-Year-1 continuation critic value (responds to Year-1 fork!)
            "critic_val_mean": jnp.mean(vals_hist[post_y1_idx]),
        }

    return jax.vmap(rollout_one)(thetas, init_states, pop_idx, r_keys)


def run_batched_neural_mcts(
    horizon_quarters: int,
    posterior_particles: jnp.ndarray,
    marl_population: ActorCriticParams,
    rollouts_per_fork: int = 2048,
    key: jax.Array | None = None,
    init_state_pool: MacroState | None = None,
) -> Dict:
    """
    2-Stage GPU-Batched Strategic Fork Tree Evaluation (paired CRN across all forks):
      1. Evaluates unforced MARL equilibrium baseline.
      2. Evaluates all 8 Year-1 coalition forks using paired CRN (`k_base`).
      3. Expands top-3 highest-leverage Year-1 forks across all 8 Year-2 counter-moves.
    """
    if key is None:
        key = jax.random.PRNGKey(777)

    no_mask = jnp.zeros((NUM_AGENTS,), dtype=jnp.bool_)
    no_vals = jnp.zeros((NUM_AGENTS,), dtype=jnp.int32)

    eval_jit = jax.jit(
        lambda m1, v1, m2, v2, k: _run_batch_with_fork(
            horizon_quarters, posterior_particles, marl_population, m1, v1, m2, v2, rollouts_per_fork, k,
            init_state_pool,
        )
    )

    k_base, k_d2, k_prior = jax.random.split(key, 3)
    base_res = jax.tree.map(lambda x: float(jnp.mean(x)), eval_jit(no_mask, no_vals, no_mask, no_vals, k_base))

    init_s0 = initial_state_2026_q4()
    mean_theta = jnp.mean(posterior_particles, axis=0)
    obs0 = build_agent_observations(init_s0, params_from_vector(mean_theta), k_prior)
    pop_logits, _ = jax.vmap(lambda net: forward_all_agents(net, obs0))(marl_population)
    mean_probs0 = jnp.mean(jax.nn.softmax(pop_logits, axis=-1), axis=0)

    # Depth 1: Paired CRN (`k_base`) across all 8 forks for clean counterfactual leverage
    y1_table = []
    for fork in STRATEGIC_FORKS:
        m1, v1 = _make_override_arrays(fork["overrides"])
        marl_prior = 1.0
        for ag_i, ac_i in fork["overrides"]:
            marl_prior *= float(mean_probs0[ag_i, ac_i])
        res = jax.tree.map(lambda x: float(jnp.mean(x)), eval_jit(m1, v1, no_mask, no_vals, k_base))
        leverage = float(
            jnp.sqrt(
                ((res["us_mean_cap"] - base_res["us_mean_cap"]) / 0.8) ** 2
                + ((res["us_china_gap"] - base_res["us_china_gap"]) / 0.4) ** 2
                + ((res["max_dd"] - base_res["max_dd"]) / 0.15) ** 2
                + ((res["taiwan"] - base_res["taiwan"]) / 0.10) ** 2
                + ((res["rsi"] - base_res["rsi"]) / 0.20) ** 2
            )
        )
        y1_table.append({
            "fork_id": fork["id"],
            "label": fork["label"],
            "marl_policy_prior_pct": round(marl_prior * 100.0, 2),
            "strategic_leverage": round(leverage, 3),
            "post_y1_critic_value": round(res["critic_val_mean"], 3),
            "outcomes": {
                "us_mean_cap": round(res["us_mean_cap"], 3),
                "us_china_gap": round(res["us_china_gap"], 3),
                "revenue_usd_b": round(res["revenue"], 1),
                "max_drawdown_pct": round(res["max_dd"] * 100.0, 1),
                "taiwan_pct": round(res["taiwan"] * 100.0, 2),
                "catastrophic_pct": round(res["catastrophic"] * 100.0, 2),
                "rsi_pct": round(res["rsi"] * 100.0, 1),
                "broad_agi_pct": round(res["broad_agi"] * 100.0, 1),
                "treaty_pct": round(res["treaty"] * 100.0, 1),
            },
        })

    y1_table.sort(key=lambda x: x["strategic_leverage"], reverse=True)

    depth2_lines = []
    if horizon_quarters >= 8:
        top3_ids = [r["fork_id"] for r in y1_table[:3]]
        fork_by_id = {f["id"]: f for f in STRATEGIC_FORKS}
        sub_rollouts = max(128, rollouts_per_fork // 2)
        eval_d2 = jax.jit(
            lambda m1, v1, m2, v2, k: _run_batch_with_fork(
                horizon_quarters, posterior_particles, marl_population, m1, v1, m2, v2, sub_rollouts, k,
                init_state_pool,
            )
        )
        for f1_id in top3_ids:
            m1, v1 = _make_override_arrays(fork_by_id[f1_id]["overrides"])
            best_counter = None
            best_shift = -1.0
            for f2 in STRATEGIC_FORKS:
                m2, v2 = _make_override_arrays(f2["overrides"])
                res2 = jax.tree.map(lambda x: float(jnp.mean(x)), eval_d2(m1, v1, m2, v2, k_d2))
                shift = abs(res2["us_china_gap"] - base_res["us_china_gap"]) + abs(res2["max_dd"] - base_res["max_dd"]) + abs(res2["taiwan"] - base_res["taiwan"])
                if shift > best_shift:
                    best_shift = shift
                    best_counter = {
                        "y1_fork": f1_id,
                        "y2_counter_fork": f2["id"],
                        "y2_label": f2["label"],
                        "compound_shift": round(float(shift), 3),
                        "outcomes": {
                            "us_mean_cap": round(res2["us_mean_cap"], 3),
                            "us_china_gap": round(res2["us_china_gap"], 3),
                            "max_drawdown_pct": round(res2["max_dd"] * 100.0, 1),
                            "taiwan_pct": round(res2["taiwan"] * 100.0, 2),
                            "rsi_pct": round(res2["rsi"] * 100.0, 1),
                        },
                    }
            depth2_lines.append(best_counter)

    return {
        "method": "2-Stage Paired-CRN Strategic Fork Tree Evaluation",
        "rollouts_per_fork": rollouts_per_fork,
        "equilibrium_baseline": {k: round(v, 4) for k, v in base_res.items()},
        "year1_strategic_forks": y1_table,
        "depth2_highest_impact_countermoves": depth2_lines,
    }


# =============================================================================
# GPU-VECTORIZED AU & BECK MULTILEVEL SUBSET SIMULATION + EXACT LOG-NORMAL CIs
# =============================================================================

TAIL_NAMES: Tuple[str, ...] = (
    "catastrophic_alignment_or_bio",
    "unipolar_asi_escape",
    "systemic_credit_collapse",
    "taiwan_kinetic_rupture",
)


def _tail_performance_score(s: MacroState, tail_idx: int) -> jnp.ndarray:
    us_m = mean_cap(s.cap_us_closed)
    cn_m = mean_cap(s.cap_china_sovereign)

    raw0 = (
        0.52 * jnp.maximum(0.0, (jnp.maximum(s.cap_us_closed[CAP_AI_RD], s.cap_us_closed[CAP_CYBER_BIO]) - 1.8) / 4.8)
        + 0.48 * jnp.maximum(0.0, (0.78 - s.alignment_assurance) / 0.58)
    )
    g0 = jnp.where(s.catastrophic_failure > 0.5, 1.25, 0.98 * jnp.tanh(1.15 * raw0))

    lead = us_m - cn_m
    # Conjunctive bottleneck proxy so Subset Simulation drives BOTH (us_m >= 7.0) AND (lead >= 0.85)
    cap_ratio = jnp.maximum(0.0, us_m / 7.0)
    lead_ratio = jnp.maximum(0.0, lead / 0.85)
    raw1 = jnp.minimum(cap_ratio, lead_ratio) + 0.05 * jnp.maximum(cap_ratio, lead_ratio)
    g1 = jnp.where((us_m >= 7.0) & (lead >= 0.85), 1.0 + 0.1 * (us_m - 7.0), 0.98 * jnp.tanh(1.15 * raw1))

    # Path-max Systemic Credit Collapse (catches mid-horizon collapses that recover before Q40!)
    raw2 = 0.50 * (s.max_capex_drawdown / 0.45) + 0.30 * (s.max_credit_spread_bps / 480.0) + 0.20 * (s.max_refinancing_cliff / 0.70)
    g2 = jnp.where(
        (s.max_capex_drawdown >= 0.45) & ((s.max_credit_spread_bps >= 480.0) | (s.max_refinancing_cliff >= 0.70)),
        1.15,
        0.98 * jnp.tanh(1.15 * raw2),
    )

    raw3 = 0.60 * (s.geopol_tension / 1.4) + 0.40 * (s.hawkes_geopol / 0.18)
    g3 = jnp.where(s.taiwan_ruptured > 0.5, 1.20, 0.98 * jnp.tanh(1.15 * raw3))

    return jnp.asarray([g0, g1, g2, g3], dtype=jnp.float32)[tail_idx]


def _estimate_au_beck_gamma(indicators_2d: np.ndarray, p_lvl: float) -> float:
    """
    Au & Beck (2001) Eq. (27)-(28) empirical chain autocorrelation factor gamma_k
    from indicator matrix shape `(chain_len, n_keep)` in {0, 1}.
    """
    chain_len, n_keep = indicators_2d.shape
    if chain_len <= 1 or p_lvl <= 1e-6 or p_lvl >= 1.0 - 1e-6:
        return 0.0
    var_i = p_lvl * (1.0 - p_lvl)
    gamma = 0.0
    for lag in range(1, chain_len):
        prod_mean = float(np.mean(indicators_2d[:-lag, :] * indicators_2d[lag:, :]))
        r_lag = (prod_mean - p_lvl * p_lvl) / max(1e-12, var_i)
        r_lag = max(0.0, min(1.0, r_lag))
        gamma += 2.0 * (1.0 - lag / float(chain_len)) * r_lag
    return float(max(0.0, gamma))


def run_all_gpu_subset_simulations(
    horizon_quarters: int,
    posterior_particles: jnp.ndarray,
    marl_population: ActorCriticParams,
    n_per_level: int = 2000,
    p0: float = 0.20,
    max_levels: int = 5,
    base_key: jax.Array | None = None,
    init_state_pool: MacroState | None = None,
) -> Dict[str, Dict]:
    """
    Au & Beck subset simulation for 4 tail events. v5.5: each sample's initial state is drawn from
    the same sampled Q4-2026 state pool as the main forecast sweep, paired to its posterior-particle
    index (state = pool[p_idx % n_init]), so the MCMC refresh of p_idx also refreshes the state.
    """
    if base_key is None:
        base_key = jax.random.PRNGKey(31415)

    n_post = posterior_particles.shape[0]
    n_pop = jax.tree.leaves(marl_population)[0].shape[0]
    if init_state_pool is None:
        init_state_pool = jax.tree.map(lambda x: x[None, ...], initial_state_2026_q4())
    n_init = int(init_state_pool.quarter.shape[0])

    # Exact divisibility eliminates sorted-chain truncation bias!
    chain_len = max(2, int(round(1.0 / p0)))
    n_keep = max(32, n_per_level // chain_len)
    n_eff = n_keep * chain_len

    @jax.jit
    def eval_pool(p_idxs: jnp.ndarray, m_idxs: jnp.ndarray, q_seeds: jnp.ndarray, tail_idx: jnp.ndarray) -> jnp.ndarray:
        thetas = posterior_particles[p_idxs]
        init_states = jax.tree.map(lambda a: a[p_idxs % n_init], init_state_pool)

        def sim_one(th, init_s, mi, seeds_row):
            p = params_from_vector(th)
            net = jax.tree.map(lambda arr: arr[mi], marl_population)

            def body(s, q_seed):
                k = jax.random.PRNGKey(q_seed)
                k_obs, k_act, k_env = jax.random.split(k, 3)
                obs = build_agent_observations(s, p, k_obs)
                actions, _, _ = sample_marl_actions(net, obs, k_act, temperature=EVAL_ACTION_TEMP)
                ns = step_quarter(s, actions, p, k_env, soft_jumps=False)
                return ns, None

            final_s, _ = jax.lax.scan(body, init_s, seeds_row)
            return _tail_performance_score(final_s, tail_idx)

        return jax.vmap(sim_one)(thetas, init_states, m_idxs, q_seeds)

    out: Dict[str, Dict] = {}

    for tail_idx, tail_name in enumerate(TAIL_NAMES):
        t_idx_arr = jnp.asarray(tail_idx, dtype=jnp.int32)
        key = jax.random.fold_in(base_key, tail_idx * 97)
        k0, k_loop = jax.random.split(key)
        k_p, k_m, k_s = jax.random.split(k0, 3)
        p_idxs = jax.random.randint(k_p, (n_eff,), 0, n_post)
        m_idxs = jax.random.randint(k_m, (n_eff,), 0, n_pop)
        q_seeds = jax.random.randint(k_s, (n_eff, horizon_quarters), 0, 2**31 - 1, dtype=jnp.uint32)
        scores = eval_pool(p_idxs, m_idxs, q_seeds, t_idx_arr)

        prob = 1.0
        thresholds = []
        cond_probs = []
        level_cv2_sum = 0.0
        gamma_trace = []
        mh_accept_rates = []
        levels_used = 0
        # Keep scores shaped (chain_len, n_keep) for lvl >= 1 to compute empirical gamma_k
        scores_2d_np = None

        for lvl in range(max_levels):
            levels_used = lvl + 1
            order = jnp.argsort(-scores)
            p_idxs = p_idxs[order]
            m_idxs = m_idxs[order]
            q_seeds = q_seeds[order]
            scores_sorted = scores[order]

            hits = int(jnp.sum(scores_sorted >= 1.0))
            thresh = float(scores_sorted[n_keep - 1])
            thresholds.append(round(thresh, 4))

            if thresh >= 1.0 or lvl == max_levels - 1:
                p_lvl = hits / float(n_eff)
                prob *= p_lvl
                cond_probs.append(round(p_lvl, 4))
                if lvl == 0 or scores_2d_np is None:
                    gamma_k = 0.0
                else:
                    gamma_k = _estimate_au_beck_gamma((scores_2d_np >= 1.0).astype(np.float64), p_lvl)
                gamma_trace.append(round(gamma_k, 3))
                if p_lvl > 0.0:
                    level_cv2_sum += (1.0 + gamma_k) * (1.0 - p_lvl) / max(1.0, p_lvl * n_eff)
                break

            # Empirical fraction exceeding thresh (handles ties faithfully!)
            p_lvl = float(jnp.mean(scores_sorted >= thresh))
            prob *= p_lvl
            cond_probs.append(round(p_lvl, 4))
            if lvl == 0 or scores_2d_np is None:
                gamma_k = 0.0
            else:
                gamma_k = _estimate_au_beck_gamma((scores_2d_np >= thresh).astype(np.float64), p_lvl)
            gamma_trace.append(round(gamma_k, 3))
            level_cv2_sum += (1.0 + gamma_k) * (1.0 - p_lvl) / max(1.0, p_lvl * n_eff)

            cur_p = p_idxs[:n_keep]
            cur_m = m_idxs[:n_keep]
            cur_s = q_seeds[:n_keep]
            cur_sc = scores_sorted[:n_keep]

            next_p_list, next_m_list, next_s_list, next_sc_list = [cur_p], [cur_m], [cur_s], [cur_sc]
            acc_lvl = []

            for _ in range(chain_len - 1):
                k_step, k_loop = jax.random.split(k_loop)
                km1, km2, km3, km4, km5, km6 = jax.random.split(k_step, 6)
                refresh_q = jax.random.uniform(km1, cur_s.shape) < 0.25
                cand_s = jnp.where(refresh_q, jax.random.randint(km2, cur_s.shape, 0, 2**31 - 1, dtype=jnp.uint32), cur_s)
                refresh_p = jax.random.uniform(km3, cur_p.shape) < 0.15
                cand_p = jnp.where(refresh_p, jax.random.randint(km4, cur_p.shape, 0, n_post), cur_p)
                refresh_m = jax.random.uniform(km5, cur_m.shape) < 0.15
                cand_m = jnp.where(refresh_m, jax.random.randint(km6, cur_m.shape, 0, n_pop), cur_m)

                cand_sc = eval_pool(cand_p, cand_m, cand_s, t_idx_arr)
                acc = cand_sc >= thresh
                acc_lvl.append(float(jnp.mean(acc.astype(jnp.float32))))
                cur_p = jnp.where(acc, cand_p, cur_p)
                cur_m = jnp.where(acc, cand_m, cur_m)
                cur_s = jnp.where(acc[:, None], cand_s, cur_s)
                cur_sc = jnp.where(acc, cand_sc, cur_sc)

                next_p_list.append(cur_p)
                next_m_list.append(cur_m)
                next_s_list.append(cur_s)
                next_sc_list.append(cur_sc)

            mh_accept_rates.append(round(sum(acc_lvl) / max(1, len(acc_lvl)), 3))
            scores_2d_np = np.asarray(jax.device_get(jnp.stack(next_sc_list, axis=0)), dtype=np.float64)  # (chain_len, n_keep)
            p_idxs = jnp.concatenate(next_p_list, axis=0)
            m_idxs = jnp.concatenate(next_m_list, axis=0)
            q_seeds = jnp.concatenate(next_s_list, axis=0)
            scores = jnp.concatenate(next_sc_list, axis=0)

        cv = math.sqrt(max(0.0, level_cv2_sum))
        # True Log-Normal 95% CI for strictly positive rare-event probabilities
        if prob > 0.0:
            s_ln = math.sqrt(math.log(1.0 + cv * cv))
            ci_lo = prob * math.exp(-1.96 * s_ln)
            ci_hi = min(1.0, prob * math.exp(1.96 * s_ln))
        else:
            # Rule-of-three zero-hit upper bound using ACTUAL achieved prefix probability
            # (prevents overconfident [0.000, 0.000] when intermediate thresholds stall below 1.0!)
            prob_prefix = 1.0
            for cp in cond_probs[:-1]:
                prob_prefix *= float(cp)
            mean_corr = 1.0 + (sum(gamma_trace) / max(1, len(gamma_trace))) if gamma_trace else 2.5
            ci_lo = 0.0
            ci_hi = min(1.0, prob_prefix * (3.0 * mean_corr / max(1.0, float(n_eff))))

        out[tail_name] = {
            "tail_name": tail_name,
            "probability": round(prob, 6),
            "probability_pct": round(prob * 100.0, 3),
            "ci95_pct": [round(ci_lo * 100.0, 3), round(ci_hi * 100.0, 3)],
            "approx_cv": round(cv, 3),
            "levels_used": levels_used,
            "conditional_probs": cond_probs,
            "level_thresholds": thresholds,
            "au_beck_gamma_trace": gamma_trace,
            "mh_accept_rates": mh_accept_rates,
        }

    return out
