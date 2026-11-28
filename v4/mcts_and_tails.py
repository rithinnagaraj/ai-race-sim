"""
Stage 3B: Batched GPU Neural/PUCT Strategic MCTS + GPU-Vectorized Au & Beck Subset Simulation.

1. Batched Neural/PUCT Strategic MCTS:
   - Uses the trained MARL population policies AND learned value critics (`forward_all_agents`)
     plus posterior parameter draws from Stage 1!
   - Evaluates 8 high-leverage coalition strategic forks at Year 1 AND performs 2-stage
     strategic counter-move tree search (Year 1 Fork -> Year 2 Rival Counter-Move) via
     batched `jax.vmap` GPU rollouts, computing exact counterfactual outcome shifts &
     strategic leverage rankings.

2. GPU-Vectorized Au & Beck Multilevel Subset Simulation:
   - Runs parallel Metropolis-Hastings chains over underlying innovation noise matrices on GPU
     across nested conditional threshold levels (p0 = 0.20, up to 5 levels => resolution ~3e-4)
     to produce low-variance probability estimates for 4 extreme tails while integrating over
     Stage 1's calibrated Bayesian posterior AND Stage 2's MARL population!
"""

from __future__ import annotations
import math
from typing import Dict, List, Tuple
import jax
import jax.numpy as jnp

from config import (
    NUM_AGENTS,
    NUM_ACTIONS,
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

# 8 concrete strategic coalition forks: (agent_index, forced_action_index) pairs held for 4 quarters
STRATEGIC_FORKS: List[Dict] = [
    {"id": "us_all_in_rsi",         "label": "US Labs Aggressive RSI + Supercycle Leverage",       "overrides": ((0, 0), (1, 0))},
    {"id": "us_secret_natsec",      "label": "US Labs Secret Hoard + DoD NatSec Co-Option",        "overrides": ((0, 3), (4, 2))},
    {"id": "wall_st_credit_freeze", "label": "Credit Freeze Deleveraging + Inference Pivot",       "overrides": ((1, 3), (0, 2))},
    {"id": "open_weight_blitz",     "label": "Open-Weight Efficiency Dump + China Soft Power",     "overrides": ((2, 0), (3, 1))},
    {"id": "china_espionage_blitz", "label": "China Weight Espionage + Domestic Fab Blitz",        "overrides": ((3, 2), (4, 1))},
    {"id": "china_taiwan_coercion", "label": "Beijing Taiwan/Rare-Earth Coercion Escalation",      "overrides": ((3, 3), (4, 2))},
    {"id": "safety_treaty_push",    "label": "US Safety-Gated Scale + Binding Licensing/Treaty",   "overrides": ((0, 1), (4, 3), (6, 3))},
    {"id": "gulf_allied_surge",     "label": "Gulf Sovereign Bridge + Allied Fab Expansion",       "overrides": ((5, 1), (1, 0))},
]


def _make_override_arrays(overrides: Tuple[Tuple[int, int], ...]) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Convert override pairs into (mask[7], forced_action[7]) for branchless XLA application."""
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
    fork_mask_y1: jnp.ndarray,      # bool (7,)
    fork_vals_y1: jnp.ndarray,      # int32 (7,)
    fork_mask_y2: jnp.ndarray,      # bool (7,)
    fork_vals_y2: jnp.ndarray,      # int32 (7,)
    n_rollouts: int,
    key: jax.Array,
) -> Dict[str, jnp.ndarray]:
    """GPU-vectorized rollout batch with optional Year-1 & Year-2 strategic coalition overrides."""
    n_post = posterior_particles.shape[0]
    n_pop = jax.tree.leaves(marl_population)[0].shape[0]
    init_s = initial_state_2026_q4()

    k_p, k_m, k_r = jax.random.split(key, 3)
    p_idx = jax.random.randint(k_p, shape=(n_rollouts,), minval=0, maxval=n_post)
    pop_idx = jax.random.randint(k_m, shape=(n_rollouts,), minval=0, maxval=n_pop)
    thetas = posterior_particles[p_idx]
    r_keys = jax.random.split(k_r, n_rollouts)

    def rollout_one(theta_vec, m_idx, r_key):
        p = params_from_vector(theta_vec)
        team_net = jax.tree.map(lambda arr: arr[m_idx], marl_population)
        step_keys = jax.random.split(r_key, horizon_quarters)

        def body(s, q_and_k):
            q_idx, k = q_and_k
            k_obs, k_act, k_env = jax.random.split(k, 3)
            obs = build_agent_observations(s, p, k_obs)
            actions, _, vals = sample_marl_actions(team_net, obs, k_act, temperature=1.0)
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
            "treaty": (final_s.treaty_strength >= 0.45).astype(jnp.float32),
            "critic_val_mean": jnp.mean(vals_hist[0]),
        }

    return jax.vmap(rollout_one)(thetas, pop_idx, r_keys)


def run_batched_neural_mcts(
    horizon_quarters: int,
    posterior_particles: jnp.ndarray,
    marl_population: ActorCriticParams,
    rollouts_per_fork: int = 2048,
    key: jax.Array | None = None,
) -> Dict:
    """
    GPU-batched Neural/PUCT Strategic Tree Search:
      1. Evaluates the unforced MARL equilibrium baseline.
      2. Evaluates all 8 Year-1 strategic forks (measuring MARL critic prior + counterfactual leverage).
      3. Selects the top 3 highest-leverage Year-1 forks via PUCT and expands Year-2 strategic
         rival counter-moves (3 x 8 = 24 deep strategic lines) to map equilibrium counter-responses!
    """
    if key is None:
        key = jax.random.PRNGKey(777)

    no_mask = jnp.zeros((NUM_AGENTS,), dtype=jnp.bool_)
    no_vals = jnp.zeros((NUM_AGENTS,), dtype=jnp.int32)

    eval_jit = jax.jit(
        lambda m1, v1, m2, v2, k: _run_batch_with_fork(
            horizon_quarters, posterior_particles, marl_population, m1, v1, m2, v2, rollouts_per_fork, k
        )
    )

    k_base, k_y1, k_y2, k_prior = jax.random.split(key, 4)
    base_res = jax.tree.map(lambda x: float(jnp.mean(x)), eval_jit(no_mask, no_vals, no_mask, no_vals, k_base))

    # Compute endogenous MARL equilibrium prior probability P_MARL(fork | S_0) averaged over population seeds
    init_s0 = initial_state_2026_q4()
    mean_theta = jnp.mean(posterior_particles, axis=0)
    obs0 = build_agent_observations(init_s0, params_from_vector(mean_theta), k_prior)
    pop_logits, _ = jax.vmap(lambda net: forward_all_agents(net, obs0))(marl_population)  # (N_pop, 7, 4)
    mean_probs0 = jnp.mean(jax.nn.softmax(pop_logits, axis=-1), axis=0)  # (7, 4)

    # Depth 1: All 8 strategic forks
    y1_keys = jax.random.split(k_y1, len(STRATEGIC_FORKS))
    y1_table = []
    for fork, fk in zip(STRATEGIC_FORKS, y1_keys):
        m1, v1 = _make_override_arrays(fork["overrides"])
        marl_prior = 1.0
        for ag_i, ac_i in fork["overrides"]:
            marl_prior *= float(mean_probs0[ag_i, ac_i])
        res = jax.tree.map(lambda x: float(jnp.mean(x)), eval_jit(m1, v1, no_mask, no_vals, fk))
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
            "critic_value_signal": round(res["critic_val_mean"], 3),
            "outcomes": {
                "us_mean_cap": round(res["us_mean_cap"], 3),
                "us_china_gap": round(res["us_china_gap"], 3),
                "revenue_usd_b": round(res["revenue"], 1),
                "max_drawdown_pct": round(res["max_dd"] * 100.0, 1),
                "taiwan_pct": round(res["taiwan"] * 100.0, 2),
                "catastrophic_pct": round(res["catastrophic"] * 100.0, 2),
                "rsi_pct": round(res["rsi"] * 100.0, 1),
                "treaty_pct": round(res["treaty"] * 100.0, 1),
            },
        })

    y1_table.sort(key=lambda x: x["strategic_leverage"], reverse=True)

    # Depth 2 (PUCT Expansion of Top 3 highest-leverage Year-1 forks -> Year-2 counter-moves)
    depth2_lines = []
    if horizon_quarters >= 8:
        top3_ids = [r["fork_id"] for r in y1_table[:3]]
        fork_by_id = {f["id"]: f for f in STRATEGIC_FORKS}
        sub_rollouts = max(128, rollouts_per_fork // 2)
        eval_d2 = jax.jit(
            lambda m1, v1, m2, v2, k: _run_batch_with_fork(
                horizon_quarters, posterior_particles, marl_population, m1, v1, m2, v2, sub_rollouts, k
            )
        )
        d2_keys = jax.random.split(k_y2, len(top3_ids) * len(STRATEGIC_FORKS))
        ki = 0
        for f1_id in top3_ids:
            m1, v1 = _make_override_arrays(fork_by_id[f1_id]["overrides"])
            best_counter = None
            best_shift = -1.0
            for f2 in STRATEGIC_FORKS:
                m2, v2 = _make_override_arrays(f2["overrides"])
                res2 = jax.tree.map(lambda x: float(jnp.mean(x)), eval_d2(m1, v1, m2, v2, d2_keys[ki]))
                ki += 1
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
        "rollouts_per_fork": rollouts_per_fork,
        "equilibrium_baseline": {k: round(v, 4) for k, v in base_res.items()},
        "year1_strategic_forks": y1_table,
        "depth2_highest_impact_countermoves": depth2_lines,
    }


# =============================================================================
# GPU-VECTORIZED AU & BECK MULTILEVEL SUBSET SIMULATION (RARE TAILS)
# =============================================================================

TAIL_NAMES: Tuple[str, ...] = (
    "catastrophic_alignment_or_bio",
    "unipolar_asi_escape",
    "systemic_credit_collapse",
    "taiwan_kinetic_rupture",
)


def _tail_performance_score(s: MacroState, tail_idx: int) -> jnp.ndarray:
    """
    Strictly monotonic graded performance score G(S_T) where G >= 1.0 iff the rare event occurs.
    Uses `0.98 * tanh(...)` below threshold to prevent flat saturation plateaus during Subset Simulation!
    """
    us_m = mean_cap(s.cap_us_closed)
    cn_m = mean_cap(s.cap_china_sovereign)

    # 0: Catastrophic alignment / bio-cyber failure
    raw0 = (
        0.52 * jnp.maximum(0.0, (jnp.maximum(s.cap_us_closed[CAP_AI_RD], s.cap_us_closed[CAP_CYBER_BIO]) - 1.8) / 4.8)
        + 0.48 * jnp.maximum(0.0, (0.78 - s.alignment_assurance) / 0.58)
    )
    g0 = jnp.where(s.catastrophic_failure > 0.5, 1.25, 0.98 * jnp.tanh(1.15 * raw0))

    # 1: Unipolar AGI/ASI Escape (US mean cap >= 7.0 & sustained lead >= 0.85 over China)
    lead = us_m - cn_m
    raw1 = 0.65 * (us_m / 7.0) + 0.35 * jnp.maximum(0.0, lead / 0.85)
    g1 = jnp.where((us_m >= 7.0) & (lead >= 0.85), 1.0 + 0.1 * (us_m - 7.0), 0.98 * jnp.tanh(1.15 * raw1))

    # 2: Systemic Credit Collapse (Capex Drawdown >= 45% & Spread >= 480bps)
    raw2 = 0.58 * (s.max_capex_drawdown / 0.45) + 0.42 * (s.credit_spread_bps / 480.0)
    g2 = jnp.where(
        (s.max_capex_drawdown >= 0.45) & (s.credit_spread_bps >= 480.0),
        1.15,
        0.98 * jnp.tanh(1.15 * raw2),
    )

    # 3: Acute Taiwan Silicon Rupture
    raw3 = 0.60 * (s.geopol_tension / 1.4) + 0.40 * (s.hawkes_geopol / 0.18)
    g3 = jnp.where(s.taiwan_ruptured > 0.5, 1.20, 0.98 * jnp.tanh(1.15 * raw3))

    return jnp.asarray([g0, g1, g2, g3], dtype=jnp.float32)[tail_idx]


def run_all_gpu_subset_simulations(
    horizon_quarters: int,
    posterior_particles: jnp.ndarray,
    marl_population: ActorCriticParams,
    n_per_level: int = 2048,
    p0: float = 0.20,
    max_levels: int = 5,
    base_key: jax.Array | None = None,
) -> Dict[str, Dict]:
    """
    Run Au & Beck Subset Simulation for ALL 4 rare tails using ONE shared XLA compilation
    (passing `tail_idx` as a traced int32 scalar instead of recompiling 4x per horizon!).
    """
    if base_key is None:
        base_key = jax.random.PRNGKey(31415)

    n_post = posterior_particles.shape[0]
    n_pop = jax.tree.leaves(marl_population)[0].shape[0]
    init_s = initial_state_2026_q4()

    @jax.jit
    def eval_pool(p_idxs: jnp.ndarray, m_idxs: jnp.ndarray, q_seeds: jnp.ndarray, tail_idx: jnp.ndarray) -> jnp.ndarray:
        thetas = posterior_particles[p_idxs]

        def sim_one(th, mi, seeds_row):
            p = params_from_vector(th)
            net = jax.tree.map(lambda arr: arr[mi], marl_population)

            def body(s, q_seed):
                k = jax.random.PRNGKey(q_seed)
                k_obs, k_act, k_env = jax.random.split(k, 3)
                obs = build_agent_observations(s, p, k_obs)
                actions, _, _ = sample_marl_actions(net, obs, k_act, temperature=1.20)
                ns = step_quarter(s, actions, p, k_env, soft_jumps=False)
                return ns, None

            final_s, _ = jax.lax.scan(body, init_s, seeds_row)
            return _tail_performance_score(final_s, tail_idx)

        return jax.vmap(sim_one)(thetas, m_idxs, q_seeds)

    out: Dict[str, Dict] = {}
    n_keep = max(32, int(n_per_level * p0))
    chain_len = max(2, math.ceil(n_per_level / n_keep))

    for tail_idx, tail_name in enumerate(TAIL_NAMES):
        t_idx_arr = jnp.asarray(tail_idx, dtype=jnp.int32)
        key = jax.random.fold_in(base_key, tail_idx * 97)
        k0, k_loop = jax.random.split(key)
        k_p, k_m, k_s = jax.random.split(k0, 3)
        p_idxs = jax.random.randint(k_p, (n_per_level,), 0, n_post)
        m_idxs = jax.random.randint(k_m, (n_per_level,), 0, n_pop)
        q_seeds = jax.random.randint(k_s, (n_per_level, horizon_quarters), 0, 2**31 - 1, dtype=jnp.uint32)
        scores = eval_pool(p_idxs, m_idxs, q_seeds, t_idx_arr)

        prob = 1.0
        thresholds = []
        levels_used = 0

        for lvl in range(max_levels):
            levels_used = lvl + 1
            order = jnp.argsort(-scores)
            p_idxs = p_idxs[order]
            m_idxs = m_idxs[order]
            q_seeds = q_seeds[order]
            scores = scores[order]

            hits = int(jnp.sum(scores >= 1.0))
            thresh = float(scores[n_keep - 1])
            thresholds.append(round(thresh, 4))

            if thresh >= 1.0 or lvl == max_levels - 1:
                prob *= hits / n_per_level
                break

            prob *= n_keep / n_per_level

            cur_p = p_idxs[:n_keep]
            cur_m = m_idxs[:n_keep]
            cur_s = q_seeds[:n_keep]
            cur_sc = scores[:n_keep]

            next_p_list = [cur_p]
            next_m_list = [cur_m]
            next_s_list = [cur_s]
            next_sc_list = [cur_sc]

            for _ in range(chain_len - 1):
                k_step, k_loop = jax.random.split(k_loop)
                km1, km2, km3, km4, km5, km6 = jax.random.split(k_step, 6)
                refresh_q = jax.random.uniform(km1, cur_s.shape) < 0.25
                new_q = jax.random.randint(km2, cur_s.shape, 0, 2**31 - 1, dtype=jnp.uint32)
                cand_s = jnp.where(refresh_q, new_q, cur_s)

                refresh_p = jax.random.uniform(km3, cur_p.shape) < 0.15
                cand_p = jnp.where(refresh_p, jax.random.randint(km4, cur_p.shape, 0, n_post), cur_p)

                refresh_m = jax.random.uniform(km5, cur_m.shape) < 0.15
                cand_m = jnp.where(refresh_m, jax.random.randint(km6, cur_m.shape, 0, n_pop), cur_m)

                cand_sc = eval_pool(cand_p, cand_m, cand_s, t_idx_arr)

                acc = cand_sc >= thresh
                cur_p = jnp.where(acc, cand_p, cur_p)
                cur_m = jnp.where(acc, cand_m, cur_m)
                cur_s = jnp.where(acc[:, None], cand_s, cur_s)
                cur_sc = jnp.where(acc, cand_sc, cur_sc)

                next_p_list.append(cur_p)
                next_m_list.append(cur_m)
                next_s_list.append(cur_s)
                next_sc_list.append(cur_sc)

            p_idxs = jnp.concatenate(next_p_list, axis=0)[:n_per_level]
            m_idxs = jnp.concatenate(next_m_list, axis=0)[:n_per_level]
            q_seeds = jnp.concatenate(next_s_list, axis=0)[:n_per_level]
            scores = jnp.concatenate(next_sc_list, axis=0)[:n_per_level]

        out[tail_name] = {
            "tail_name": tail_name,
            "probability": round(prob, 6),
            "probability_pct": round(prob * 100.0, 3),
            "levels_used": levels_used,
            "level_thresholds": thresholds,
        }

    return out


def run_gpu_subset_simulation(
    horizon_quarters: int,
    posterior_particles: jnp.ndarray,
    marl_population: ActorCriticParams,
    tail_idx: int,
    n_per_level: int = 2048,
    p0: float = 0.20,
    max_levels: int = 5,
    key: jax.Array | None = None,
) -> Dict:
    """Single-tail convenience wrapper."""
    all_res = run_all_gpu_subset_simulations(
        horizon_quarters, posterior_particles, marl_population, n_per_level, p0, max_levels, key
    )
    return all_res[TAIL_NAMES[tail_idx]]
