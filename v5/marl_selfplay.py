"""
Stage 2: Multi-Seed Deep MARL Self-Play + True RL Best-Response NashConv Guard (v5.1 Post-Red-Team).

Red-Team Fixes Applied:
1. Zero-initialized `w1[24:28, :]` (`POLICY_OBS_SLICE`) in `init_single_agent_net` so untrained
   `PolicyIntervention` observation slots NEVER inject random noise into baseline policies!
2. Fixed NashConv discount-factor mismatch: `j_base` and `j_br` are evaluated using exact
   `gamma`-discounted cumulative returns matching PPO training, BR entropy anneals toward `0.002`,
   and each agent's exploitability takes `max(warm_start_BR, fresh_init_BR)` to escape local basins!
3. Unified `EVAL_ACTION_TEMP = 1.0` across training and evaluation.
"""

from __future__ import annotations
import functools
from typing import Dict, List, NamedTuple, Tuple
import jax
import jax.numpy as jnp
import optax

from config import (
    NUM_AGENTS,
    NUM_ACTIONS,
    AGENT_NAMES,
    EVAL_ACTION_TEMP,
    MacroState,
    PolicyIntervention,
    no_intervention,
    initial_state_2026_q4,
    initial_state_2022_q4,
    params_from_vector,
    BEHAVIOR_PRIOR_KL_START,
    BEHAVIOR_PRIOR_KL_END,
    MARL_HISTORICAL_EPISODE_EVERY,
)
from sfc_physics import (
    OBS_DIM,
    POLICY_OBS_SLICE,
    step_quarter,
    build_agent_observations,
    compute_agent_rewards,
    qre_heuristic_logits,
)


class ActorCriticParams(NamedTuple):
    w1: jnp.ndarray      # (OBS_DIM, H)
    b1: jnp.ndarray      # (H,)
    ln1_g: jnp.ndarray   # (H,)
    ln1_b: jnp.ndarray   # (H,)
    w2: jnp.ndarray      # (H, H)
    b2: jnp.ndarray      # (H,)
    ln2_g: jnp.ndarray   # (H,)
    ln2_b: jnp.ndarray   # (H,)
    w_pi: jnp.ndarray    # (H, NUM_ACTIONS)
    b_pi: jnp.ndarray    # (NUM_ACTIONS,)
    w_v: jnp.ndarray     # (H, 1)
    b_v: jnp.ndarray     # (1,)


def _ortho_init(key: jax.Array, shape: Tuple[int, int], scale: float = 1.0) -> jnp.ndarray:
    return jax.nn.initializers.orthogonal(scale=scale)(key, shape, dtype=jnp.float32)


def init_single_agent_net(key: jax.Array, hidden_dim: int = 64) -> ActorCriticParams:
    k1, k2, k3, k4 = jax.random.split(key, 4)
    w1 = _ortho_init(k1, (OBS_DIM, hidden_dim), scale=jnp.sqrt(2.0))
    # CRITICAL FIX: Zero-initialize the 4 PolicyIntervention input rows so untrained channels
    # contribute exactly 0 until activated during counterfactual fine-tuning!
    p_lo, p_hi = POLICY_OBS_SLICE
    w1 = w1.at[p_lo:p_hi, :].set(0.0)
    return ActorCriticParams(
        w1=w1,
        b1=jnp.zeros((hidden_dim,), dtype=jnp.float32),
        ln1_g=jnp.ones((hidden_dim,), dtype=jnp.float32),
        ln1_b=jnp.zeros((hidden_dim,), dtype=jnp.float32),
        w2=_ortho_init(k2, (hidden_dim, hidden_dim), scale=jnp.sqrt(2.0)),
        b2=jnp.zeros((hidden_dim,), dtype=jnp.float32),
        ln2_g=jnp.ones((hidden_dim,), dtype=jnp.float32),
        ln2_b=jnp.zeros((hidden_dim,), dtype=jnp.float32),
        w_pi=_ortho_init(k3, (hidden_dim, NUM_ACTIONS), scale=0.01),
        b_pi=jnp.zeros((NUM_ACTIONS,), dtype=jnp.float32),
        w_v=_ortho_init(k4, (hidden_dim, 1), scale=1.0),
        b_v=jnp.zeros((1,), dtype=jnp.float32),
    )


def init_team_params(key: jax.Array, hidden_dim: int = 64) -> ActorCriticParams:
    keys = jax.random.split(key, NUM_AGENTS)
    return jax.vmap(lambda k: init_single_agent_net(k, hidden_dim))(keys)


def _layer_norm(x: jnp.ndarray, g: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    mu = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.var(x, axis=-1, keepdims=True)
    return g * (x - mu) / jnp.sqrt(var + 1e-5) + b


def forward_single_agent(net: ActorCriticParams, obs: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    h = jnp.tanh(_layer_norm(obs @ net.w1 + net.b1, net.ln1_g, net.ln1_b))
    h = jnp.tanh(_layer_norm(h @ net.w2 + net.b2, net.ln2_g, net.ln2_b))
    logits = h @ net.w_pi + net.b_pi
    value = jnp.squeeze(h @ net.w_v + net.b_v, axis=-1)
    return logits, value


def forward_all_agents(team_params: ActorCriticParams, obs_all: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    obs_a_first = jnp.moveaxis(obs_all, -2, 0)
    logits_a, values_a = jax.vmap(forward_single_agent)(team_params, obs_a_first)
    return jnp.moveaxis(logits_a, 0, -2), jnp.moveaxis(values_a, 0, -1)


def sample_marl_actions(
    team_params: ActorCriticParams,
    obs_all: jnp.ndarray,
    key: jax.Array,
    temperature: float = EVAL_ACTION_TEMP,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    logits, values = forward_all_agents(team_params, obs_all)
    scaled_logits = logits / jnp.maximum(0.05, temperature)
    log_probs_all = jax.nn.log_softmax(scaled_logits, axis=-1)
    keys = jax.random.split(key, NUM_AGENTS)
    actions = jax.vmap(jax.random.categorical)(keys, scaled_logits).astype(jnp.int32)
    chosen_lp = log_probs_all[jnp.arange(NUM_AGENTS), actions]
    return actions, chosen_lp, values


class RolloutBatch(NamedTuple):
    obs: jnp.ndarray
    actions: jnp.ndarray
    log_probs: jnp.ndarray
    values: jnp.ndarray
    rewards: jnp.ndarray
    dones: jnp.ndarray
    last_values: jnp.ndarray  # Terminal-step bootstrap V(s_T) for M4 time-limit truncation fix!
    prior_logits: jnp.ndarray  # v5.4: (T, envs, agents, actions) QRE-heuristic behaviour-prior logits


POPULATION_ARCHETYPES: Tuple[Tuple[str, Tuple[float, float, float, float, float]], ...] = (
    ("empirical_balanced",      (1.00, 1.00, 1.00, 1.00, 1.00)),
    ("hubristic_fomo_race",     (1.50, 0.55, 1.55, 1.15, 0.65)),
    ("precautionary_safety",    (0.65, 1.75, 0.70, 0.80, 1.45)),
    ("geopolitical_hardline",   (1.30, 0.85, 1.10, 1.70, 1.10)),
    ("frugal_roi_disciplined",  (0.80, 1.10, 0.45, 0.85, 1.25)),
)


def _replace_agent_net(team_params: ActorCriticParams, agent_idx: jnp.ndarray, single_net: ActorCriticParams) -> ActorCriticParams:
    return jax.tree.map(lambda team_arr, single_arr: team_arr.at[agent_idx].set(single_arr), team_params, single_net)


def _extract_agent_net(team_params: ActorCriticParams, agent_idx: int) -> ActorCriticParams:
    return jax.tree.map(lambda team_arr: team_arr[agent_idx], team_params)


def evaluate_nashconv_guard(
    team_params: ActorCriticParams,
    posterior_particles: jnp.ndarray,
    archetype_w: jnp.ndarray,
    key: jax.Array,
    horizon_quarters: int = 40,
    num_envs: int = 512,
    br_updates: int = 45,
    intervention: PolicyIntervention | None = None,
    gamma: float = 0.96,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.20,
    lr: float = 6e-4,
    hidden_dim: int = 64,
    init_state_pool: MacroState | None = None,
) -> Dict:
    """
    Approximate IPPO Best-Response Stability Check (v5.3):
    - Honest framing: IPPO has no theoretical Nash equilibrium guarantee; this measures
      single-agent RL best-response gain (`eps_i`) from BOTH warm-started and fresh-init networks.
    - Reports reward-shift-invariant dispersion-normalized exploitability `mean_i(eps_i / std(J_i))`
      alongside raw NashConv, and bootstraps `V(s_T)` at time-limit truncation (M4).
    """
    if intervention is None:
        intervention = no_intervention()
    if init_state_pool is None:
        init_state_pool = jax.tree.map(lambda x: x[None, ...], initial_state_2026_q4())
    n_post = posterior_particles.shape[0]
    n_init = int(init_state_pool.quarter.shape[0])
    discounts = jnp.power(gamma, jnp.arange(horizon_quarters, dtype=jnp.float32))[:, None]  # (T, 1)

    optimizer = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr, eps=1e-5))

    @jax.jit
    def collect_br_rollout(br_net: ActorCriticParams, agent_idx: jnp.ndarray, roll_key: jax.Array, br_temp: jnp.ndarray):
        eff_team = _replace_agent_net(team_params, agent_idx, br_net)
        k_pidx, k_sidx, k_scan, k_last = jax.random.split(roll_key, 4)
        p_idx = jax.random.randint(k_pidx, shape=(num_envs,), minval=0, maxval=n_post)
        s_idx = jax.random.randint(k_sidx, shape=(num_envs,), minval=0, maxval=n_init)
        env_params = params_from_vector(posterior_particles[p_idx])
        init_states = jax.tree.map(lambda x: x[s_idx], init_state_pool)
        step_keys = jax.random.split(k_scan, horizon_quarters)

        def scan_step(states, sk):
            k_obs, k_act, k_env = jax.random.split(sk, 3)
            obs = jax.vmap(lambda st, pr, k: build_agent_observations(st, pr, k, intervention))(
                states, env_params, jax.random.split(k_obs, num_envs)
            )
            def act_one(o, k):
                logits, vals = forward_all_agents(eff_team, o)
                temps = jnp.full((NUM_AGENTS, 1), EVAL_ACTION_TEMP, dtype=jnp.float32).at[agent_idx, 0].set(br_temp)
                s_logits = logits / jnp.maximum(0.05, temps)
                lp_all = jax.nn.log_softmax(s_logits, axis=-1)
                acts = jax.vmap(jax.random.categorical)(jax.random.split(k, NUM_AGENTS), s_logits).astype(jnp.int32)
                chosen_lp = lp_all[jnp.arange(NUM_AGENTS), acts]
                return acts, chosen_lp, vals

            acts, lps, vals = jax.vmap(act_one)(obs, jax.random.split(k_act, num_envs))
            next_states = jax.vmap(
                lambda st, ac, pr, k: step_quarter(st, ac, pr, k, soft_jumps=False, intervention=intervention)
            )(states, acts, env_params, jax.random.split(k_env, num_envs))
            rews = 0.25 * jax.vmap(lambda s1, s2, a, pr: compute_agent_rewards(s1, s2, a, pr, archetype_w))(
                states, next_states, acts, env_params
            )
            return next_states, (obs[:, agent_idx, :], acts[:, agent_idx], lps[:, agent_idx], vals[:, agent_idx], rews[:, agent_idx])

        final_states, (obs_i, act_i, lp_i, val_i, rew_i) = jax.lax.scan(scan_step, init_states, step_keys)
        final_obs = jax.vmap(lambda st, pr, k: build_agent_observations(st, pr, k, intervention))(
            final_states, env_params, jax.random.split(k_last, num_envs)
        )
        _, last_val_i = jax.vmap(lambda o: forward_single_agent(br_net, o))(final_obs[:, agent_idx, :])
        return obs_i, act_i, lp_i, val_i, rew_i, last_val_i

    @jax.jit
    def br_ppo_step(br_net: ActorCriticParams, opt_st, obs_i, act_i, lp_i, val_i, rew_i, last_v_i, ent_c: jnp.ndarray, upd_key):
        T = rew_i.shape[0]
        # True time-limit truncation: dones=0 and bootstrap GAE from V(s_T) = last_v_i!
        dones = jnp.zeros((T, num_envs), dtype=jnp.float32)

        def gae_body(carry, t_in):
            gae_next, next_v = carry
            r, v, dn = t_in
            nd = 1.0 - dn
            delta = r + gamma * next_v * nd - v
            gae = delta + gamma * gae_lambda * nd * gae_next
            return (gae, v), gae

        init_c = (jnp.zeros((num_envs,), dtype=jnp.float32), last_v_i)
        _, adv_rev = jax.lax.scan(gae_body, init_c, (rew_i[::-1], val_i[::-1], dones[::-1]))
        adv = adv_rev[::-1]
        ret = adv + val_i

        N = T * num_envs
        f_obs = obs_i.reshape((N, OBS_DIM))
        f_act = act_i.reshape((N,))
        f_lp = lp_i.reshape((N,))
        f_adv = (adv.reshape((N,)) - jnp.mean(adv)) / (jnp.std(adv) + 1e-6)
        f_ret = ret.reshape((N,))

        num_mb = 4
        mb_sz = N // num_mb

        def epoch_body(carry, ek):
            net, ost = carry
            perm = jax.random.permutation(ek, N)[: mb_sz * num_mb].reshape((num_mb, mb_sz))

            def mb_body(c_in, idx):
                n_, o_ = c_in
                bo, ba, bolp, badv, bret = f_obs[idx], f_act[idx], f_lp[idx], f_adv[idx], f_ret[idx]

                def loss_fn(pnet):
                    logits, vals = forward_single_agent(pnet, bo)
                    lpa = jax.nn.log_softmax(logits, axis=-1)
                    probs = jnp.exp(lpa)
                    nlp = jnp.take_along_axis(lpa, ba[:, None], axis=-1).squeeze(-1)
                    log_r = jnp.clip(nlp - bolp, -10.0, 10.0)
                    ratio = jnp.exp(log_r)
                    pg = jnp.mean(jnp.maximum(-badv * ratio, -badv * jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)))
                    vl = jnp.mean(optax.huber_loss(vals, bret, delta=2.0))
                    ent = -jnp.mean(jnp.sum(probs * lpa, axis=-1))
                    return pg + 0.5 * vl - ent_c * ent

                grads = jax.grad(loss_fn)(n_)
                grads = jax.tree.map(lambda g: jnp.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0), grads)
                updates, o_ = optimizer.update(grads, o_, n_)
                n_ = optax.apply_updates(n_, updates)
                return (n_, o_), None

            return jax.lax.scan(mb_body, (net, ost), perm)[0], None

        (br_net, opt_st), _ = jax.lax.scan(epoch_body, (br_net, opt_st), jax.random.split(upd_key, 3))
        return br_net, opt_st

    epsilons = {}
    std_norm_eps = {}
    base_returns = {}
    br_returns = {}
    total_nashconv = 0.0
    total_abs_base = 0.0
    t_one = jnp.asarray(EVAL_ACTION_TEMP, dtype=jnp.float32)
    t_greedy = jnp.asarray(0.15, dtype=jnp.float32)

    for a_idx, a_name in enumerate(AGENT_NAMES):
        k_agent = jax.random.fold_in(key, a_idx * 997)
        k_warm, k_fresh_init, k_fresh_tr, k_eval = jax.random.split(k_agent, 4)
        a_arr = jnp.asarray(a_idx, dtype=jnp.int32)
        base_net_i = _extract_agent_net(team_params, a_idx)

        def train_br(start_net, k_tr):
            net = start_net
            ost = optimizer.init(net)
            for u in range(br_updates):
                k_r, k_u, k_tr = jax.random.split(k_tr, 3)
                frac = u / max(1, br_updates - 1)
                ent_c = jnp.asarray(0.020 + frac * (0.002 - 0.020), dtype=jnp.float32)
                obs_i, act_i, lp_i, val_i, rew_i, lv_i = collect_br_rollout(net, a_arr, k_r, t_one)
                net, ost = br_ppo_step(net, ost, obs_i, act_i, lp_i, val_i, rew_i, lv_i, ent_c, k_u)
            return net

        br_warm = train_br(base_net_i, k_warm)
        br_fresh = train_br(init_single_agent_net(k_fresh_init, hidden_dim=hidden_dim), k_fresh_tr)

        # Paired-seed exact GAMMA-DISCOUNTED return comparison (matches PPO objective!)
        _, _, _, _, base_rew, _ = collect_br_rollout(base_net_i, a_arr, k_eval, t_one)
        _, _, _, _, br_w_rew, _ = collect_br_rollout(br_warm, a_arr, k_eval, t_greedy)
        _, _, _, _, br_f_rew, _ = collect_br_rollout(br_fresh, a_arr, k_eval, t_greedy)

        base_ep = jnp.sum(base_rew * discounts, axis=0)
        j_base = float(jnp.mean(base_ep))
        std_base = float(jnp.std(base_ep))
        j_br = max(
            float(jnp.mean(jnp.sum(br_w_rew * discounts, axis=0))),
            float(jnp.mean(jnp.sum(br_f_rew * discounts, axis=0))),
        )
        eps_i = max(0.0, j_br - j_base)
        # Reward-shift-invariant exploitability normalized by baseline episode return dispersion std(J_i)!
        std_norm_i = eps_i / max(0.10, std_base)

        epsilons[a_name] = round(eps_i, 4)
        std_norm_eps[a_name] = round(std_norm_i, 3)
        base_returns[a_name] = round(j_base, 3)
        br_returns[a_name] = round(j_br, 3)
        total_nashconv += eps_i
        total_abs_base += max(0.5, abs(j_base))

    norm_exploit_pct = (total_nashconv / max(1e-6, total_abs_base)) * 100.0
    mean_std_norm = float(sum(std_norm_eps.values()) / max(1, len(std_norm_eps)))
    gate_status = "PASS" if (norm_exploit_pct <= 12.0 and mean_std_norm <= 0.35) else "WARN_HIGH_EXPLOITABILITY"
    return {
        "method": "approximate_ippo_best_response_stability",
        "discount_gamma": gamma,
        "nashconv_total": round(total_nashconv, 4),
        "mean_exploitability": round(total_nashconv / NUM_AGENTS, 4),
        "mean_std_normalized_exploitability": round(mean_std_norm, 3),
        "normalized_exploitability_pct": round(norm_exploit_pct, 2),
        "gate_status": gate_status,
        "br_updates_per_agent": br_updates,
        "exploitability_by_agent": epsilons,
        "std_normalized_exploitability_by_agent": std_norm_eps,
        "baseline_returns": base_returns,
        "best_response_returns": br_returns,
    }


_BASE_PPO_OPT = optax.chain(optax.clip_by_global_norm(0.5), optax.scale_by_adam(eps=1e-5))


@functools.partial(jax.jit, static_argnames=("horizon_quarters", "num_envs", "historical_mode"))
def _collect_marl_rollouts_jit(
    params_net: ActorCriticParams,
    posterior_particles: jnp.ndarray,
    archetype_w: jnp.ndarray,
    intervention: PolicyIntervention,
    init_state_pool: MacroState,
    roll_key: jax.Array,
    horizon_quarters: int,
    num_envs: int,
    historical_mode: bool = False,
):
    """Module-level JIT rollout collector with Stage-1 initial-state sampling (H1) & Q40 V(s_T) bootstrap (M4)!"""
    n_post = posterior_particles.shape[0]
    n_init = init_state_pool.quarter.shape[0]
    k_pidx, k_sidx, k_scan, k_last = jax.random.split(roll_key, 4)
    p_idx = jax.random.randint(k_pidx, shape=(num_envs,), minval=0, maxval=n_post)
    s_idx = jax.random.randint(k_sidx, shape=(num_envs,), minval=0, maxval=n_init)
    env_params = params_from_vector(posterior_particles[p_idx])
    init_states = jax.tree.map(lambda x: x[s_idx], init_state_pool)
    step_keys = jax.random.split(k_scan, horizon_quarters)

    def scan_step(states, step_k):
        k_obs, k_act, k_env = jax.random.split(step_k, 3)
        obs = jax.vmap(lambda st, pr, k: build_agent_observations(st, pr, k, intervention))(
            states, env_params, jax.random.split(k_obs, num_envs)
        )
        actions, log_probs, values = jax.vmap(
            lambda o, k: sample_marl_actions(params_net, o, k, temperature=EVAL_ACTION_TEMP)
        )(obs, jax.random.split(k_act, num_envs))

        # Behaviour-prior logits of the Stage-1 QRE heuristic at the same states (v5.4)
        prior = jax.vmap(qre_heuristic_logits)(states, env_params)

        next_states = jax.vmap(
            lambda st, ac, pr, k: step_quarter(
                st, ac, pr, k, soft_jumps=False, intervention=intervention, historical_mode=historical_mode
            )
        )(states, actions, env_params, jax.random.split(k_env, num_envs))

        rewards = 0.25 * jax.vmap(lambda s1, s2, a, pr: compute_agent_rewards(s1, s2, a, pr, archetype_w))(
            states, next_states, actions, env_params
        )
        # Time-limit truncation (NOT universe-ending terminal state): dones stay 0.0 and GAE bootstraps V(s_T)!
        dones = jnp.zeros((num_envs,), dtype=jnp.float32)
        return next_states, (obs, actions, log_probs, values, rewards, dones, prior)

    final_states, (obs_t, act_t, lp_t, val_t, rew_t, done_t, prior_t) = jax.lax.scan(
        scan_step, init_states, step_keys
    )
    final_obs = jax.vmap(lambda st, pr, k: build_agent_observations(st, pr, k, intervention))(
        final_states, env_params, jax.random.split(k_last, num_envs)
    )
    _, last_values = jax.vmap(lambda o: forward_all_agents(params_net, o))(final_obs)
    return (
        RolloutBatch(
            obs=obs_t,
            actions=act_t,
            log_probs=lp_t,
            values=val_t,
            rewards=rew_t,
            dones=done_t,
            last_values=last_values,
            prior_logits=prior_t,
        ),
        final_states,
    )


@functools.partial(jax.jit, static_argnames=("num_envs", "gamma", "gae_lambda", "clip_eps", "ppo_epochs", "num_minibatches"))
def _ppo_update_jit(
    params_net: ActorCriticParams,
    opt_st,
    batch: RolloutBatch,
    ent_coef: jnp.ndarray,
    lr_scalar: jnp.ndarray,
    upd_key: jax.Array,
    num_envs: int,
    gamma: float,
    gae_lambda: float,
    clip_eps: float,
    ppo_epochs: int,
    num_minibatches: int,
    prior_kl_coef: jnp.ndarray = 0.0,
):
    """Module-level JIT PPO update with proper time-limit bootstrap `V(s_T) = batch.last_values` (M4)!"""
    T = batch.rewards.shape[0]

    def gae_body(carry, t_inputs):
        gae_next, next_val = carry
        rew, val, done = t_inputs
        not_done = (1.0 - done)[:, None]
        delta = rew + gamma * next_val * not_done - val
        gae = delta + gamma * gae_lambda * not_done * gae_next
        return (gae, val), gae

    init_carry = (
        jnp.zeros((num_envs, NUM_AGENTS), dtype=jnp.float32),
        batch.last_values,
    )
    _, adv_rev = jax.lax.scan(gae_body, init_carry, (batch.rewards[::-1], batch.values[::-1], batch.dones[::-1]))
    advantages = adv_rev[::-1]
    returns = advantages + batch.values

    N = T * num_envs
    flat_obs = batch.obs.reshape((N, NUM_AGENTS, OBS_DIM))
    flat_act = batch.actions.reshape((N, NUM_AGENTS))
    flat_lp = batch.log_probs.reshape((N, NUM_AGENTS))
    flat_adv = advantages.reshape((N, NUM_AGENTS))
    flat_ret = returns.reshape((N, NUM_AGENTS))
    flat_prior_lp = jax.nn.log_softmax(batch.prior_logits.reshape((N, NUM_AGENTS, NUM_ACTIONS)), axis=-1)

    flat_adv = (flat_adv - jnp.mean(flat_adv, axis=0, keepdims=True)) / (jnp.std(flat_adv, axis=0, keepdims=True) + 1e-6)
    mb_size = N // num_minibatches

    def epoch_body(carry, ep_key):
        p_net, o_st = carry
        perm = jax.random.permutation(ep_key, N)[: mb_size * num_minibatches]
        mb_indices = perm.reshape((num_minibatches, mb_size))

        def mb_body(c_inner, idx):
            pn, os_ = c_inner
            b_obs, b_act, b_old_lp, b_adv, b_ret, b_prior_lp = (
                flat_obs[idx], flat_act[idx], flat_lp[idx], flat_adv[idx], flat_ret[idx], flat_prior_lp[idx]
            )

            def loss_fn(net):
                logits, vals = forward_all_agents(net, b_obs)
                log_probs_all = jax.nn.log_softmax(logits, axis=-1)
                probs_all = jnp.exp(log_probs_all)
                new_lp = jnp.take_along_axis(log_probs_all, b_act[..., None], axis=-1).squeeze(-1)

                log_ratio = jnp.clip(new_lp - b_old_lp, -10.0, 10.0)
                ratio = jnp.exp(log_ratio)
                pg_loss = jnp.mean(jnp.maximum(-b_adv * ratio, -b_adv * jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)))
                v_loss = jnp.mean(optax.huber_loss(vals, b_ret, delta=2.0))
                entropy = -jnp.mean(jnp.sum(probs_all * log_probs_all, axis=-1))
                approx_kl = jnp.mean((ratio - 1.0) - log_ratio)
                # v5.4 behaviour prior: KL(pi || pi_heuristic), averaged over agents and samples
                prior_kl = jnp.mean(jnp.sum(probs_all * (log_probs_all - b_prior_lp), axis=-1))
                total = pg_loss + 0.5 * v_loss - ent_coef * entropy + prior_kl_coef * prior_kl
                return total, (pg_loss, v_loss, entropy, approx_kl, prior_kl)

            (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(pn)
            grads = jax.tree.map(lambda g: jnp.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0), grads)
            updates, os_ = _BASE_PPO_OPT.update(grads, os_, pn)
            updates = jax.tree.map(lambda u: -lr_scalar * u, updates)
            pn = optax.apply_updates(pn, updates)
            return (pn, os_), aux

        (p_net, o_st), aux_mbs = jax.lax.scan(mb_body, (p_net, o_st), mb_indices)
        return (p_net, o_st), jax.tree.map(jnp.mean, aux_mbs)

    (params_net, opt_st), aux_eps = jax.lax.scan(epoch_body, (params_net, opt_st), jax.random.split(upd_key, ppo_epochs))
    pg_l, v_l, ent_l, kl_l, prior_kl_l = jax.tree.map(lambda x: jnp.mean(x), aux_eps)
    mean_ep_ret = jnp.mean(jnp.sum(batch.rewards, axis=0), axis=0)
    return params_net, opt_st, (pg_l, v_l, ent_l, kl_l, mean_ep_ret, prior_kl_l)


def train_single_population_seed(
    posterior_particles: jnp.ndarray,
    seed: int,
    archetype_idx: int = 0,
    horizon_quarters: int = 40,
    num_envs: int = 1024,
    num_updates: int = 150,
    lr: float = 3e-4,
    gamma: float = 0.96,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.20,
    ent_coef_start: float = 0.045,
    ent_coef_end: float = 0.018,
    ppo_epochs: int = 4,
    num_minibatches: int = 8,
    hidden_dim: int = 64,
    init_team: ActorCriticParams | None = None,
    intervention: PolicyIntervention | None = None,
    run_nashconv: bool = True,
    nashconv_br_updates: int = 45,
    nashconv_num_envs: int = 512,
    init_state_pool: MacroState | None = None,
    prior_kl_start: float = BEHAVIOR_PRIOR_KL_START,
    prior_kl_end: float = BEHAVIOR_PRIOR_KL_END,
    historical_every: int = MARL_HISTORICAL_EPISODE_EVERY,
) -> Tuple[ActorCriticParams, Dict]:
    """
    Train one 7-agent IPPO team for one behaviour archetype.

    v5.4 additions:
    - Behaviour prior: PPO loss adds coef * KL(pi || pi_QRE_heuristic), annealed prior_kl_start -> prior_kl_end.
    - Historical episodes: every `historical_every` updates (0 = off), an extra PPO update is run on
      Q4-2022 -> Q4-2026 episodes (historical_mode=True) so the agents are trained in the regime they are
      later checked against by the Stage 2B continuity diagnostic.
    """
    if intervention is None:
        intervention = no_intervention()
    if init_state_pool is None:
        init_state_pool = jax.tree.map(lambda x: x[None, ...], initial_state_2026_q4())
    hist_pool = jax.tree.map(lambda x: x[None, ...], initial_state_2022_q4())
    hist_envs = max(num_minibatches, (num_envs // 4) // num_minibatches * num_minibatches)

    key = jax.random.PRNGKey(seed)
    k_net, k_train = jax.random.split(key, 2)

    arch_name, arch_tuple = POPULATION_ARCHETYPES[archetype_idx % len(POPULATION_ARCHETYPES)]
    archetype_w = jnp.asarray(arch_tuple, dtype=jnp.float32)

    team_params = init_team_params(k_net, hidden_dim=hidden_dim) if init_team is None else init_team
    opt_state = _BASE_PPO_OPT.init(team_params)

    metrics_history = []
    for u in range(num_updates):
        k_roll, k_upd, k_train = jax.random.split(k_train, 3)
        frac = u / max(1, num_updates - 1)
        ent_c = jnp.asarray(ent_coef_start + frac * (ent_coef_end - ent_coef_start), dtype=jnp.float32)
        lr_now = jnp.asarray(lr * (1.0 - 0.75 * frac), dtype=jnp.float32)
        kl_c = jnp.asarray(prior_kl_start + frac * (prior_kl_end - prior_kl_start), dtype=jnp.float32)
        batch, _ = _collect_marl_rollouts_jit(
            team_params, posterior_particles, archetype_w, intervention, init_state_pool, k_roll,
            horizon_quarters=horizon_quarters, num_envs=num_envs,
        )
        team_params, opt_state, (pg_l, v_l, ent_l, kl_l, mean_ret, prior_kl_l) = _ppo_update_jit(
            team_params, opt_state, batch, ent_c, lr_now, k_upd,
            num_envs=num_envs, gamma=gamma, gae_lambda=gae_lambda, clip_eps=clip_eps,
            ppo_epochs=ppo_epochs, num_minibatches=num_minibatches, prior_kl_coef=kl_c,
        )
        if historical_every > 0 and u % historical_every == 0:
            k_hr, k_hu = jax.random.split(jax.random.fold_in(k_upd, 17))
            h_batch, _ = _collect_marl_rollouts_jit(
                team_params, posterior_particles, archetype_w, intervention, hist_pool, k_hr,
                horizon_quarters=16, num_envs=hist_envs, historical_mode=True,
            )
            team_params, opt_state, _ = _ppo_update_jit(
                team_params, opt_state, h_batch, ent_c, lr_now, k_hu,
                num_envs=hist_envs, gamma=gamma, gae_lambda=gae_lambda, clip_eps=clip_eps,
                ppo_epochs=ppo_epochs, num_minibatches=num_minibatches, prior_kl_coef=kl_c,
            )
        if u == 0 or (u + 1) % max(1, num_updates // 5) == 0 or u == num_updates - 1:
            metrics_history.append({
                "update": u + 1,
                "pg_loss": round(float(pg_l), 4),
                "v_loss": round(float(v_l), 4),
                "entropy": round(float(ent_l), 4),
                "approx_kl": round(float(kl_l), 5),
                "behavior_prior_kl": round(float(prior_kl_l), 5),
                "behavior_prior_coef": round(float(kl_c), 4),
                "mean_agent_returns": [round(float(x), 3) for x in jax.device_get(mean_ret)],
            })

    k_diag, k_nc = jax.random.split(jax.random.fold_in(k_train, 555))
    final_batch, _ = _collect_marl_rollouts_jit(
        team_params, posterior_particles, archetype_w, intervention, init_state_pool, k_diag,
        horizon_quarters=horizon_quarters, num_envs=num_envs,
    )
    act_np = jax.device_get(final_batch.actions)
    action_mix = {}
    for a_idx, a_name in enumerate(AGENT_NAMES):
        action_mix[a_name] = [round(float((act_np[:, :, a_idx] == k).mean()), 3) for k in range(NUM_ACTIONS)]

    nashconv_report = None
    if run_nashconv:
        nashconv_report = evaluate_nashconv_guard(
            team_params=team_params,
            posterior_particles=posterior_particles,
            archetype_w=archetype_w,
            key=k_nc,
            horizon_quarters=horizon_quarters,
            num_envs=min(nashconv_num_envs, num_envs),
            br_updates=nashconv_br_updates,
            intervention=intervention,
            hidden_dim=hidden_dim,
            init_state_pool=init_state_pool,
        )

    return team_params, {
        "seed": seed,
        "archetype": arch_name,
        "archetype_weights": list(arch_tuple),
        "final_entropy": metrics_history[-1]["entropy"],
        "final_approx_kl": metrics_history[-1]["approx_kl"],
        "final_behavior_prior_kl": metrics_history[-1]["behavior_prior_kl"],
        "nashconv_guard": nashconv_report,
        "action_mix": action_mix,
        "training_curve": metrics_history,
    }


def train_marl_population(
    posterior_particles: jnp.ndarray,
    num_seeds: int = 5,
    horizon_quarters: int = 40,
    num_envs: int = 2048,
    num_updates: int = 220,
    nashconv_br_updates: int = 80,
    nashconv_num_envs: int = 1024,
    base_seed: int = 1000,
    init_state_pool: MacroState | None = None,
    seeds_per_archetype: int = 1,
) -> Tuple[ActorCriticParams, List[Dict]]:
    """
    Train `num_seeds` behaviour archetypes x `seeds_per_archetype` independent training seeds.
    Population member i has archetype `i % num_seeds` and replicate `i // num_seeds`
    (see `population_archetype_index`). v5.4: >1 seed per archetype lets counterfactual CIs separate
    training noise from archetype differences.
    """
    pop_list = []
    logs = []
    for s_idx in range(num_seeds * max(1, seeds_per_archetype)):
        tp, log = train_single_population_seed(
            posterior_particles=posterior_particles,
            seed=base_seed + s_idx * 101,
            archetype_idx=s_idx % num_seeds,
            horizon_quarters=horizon_quarters,
            num_envs=num_envs,
            num_updates=num_updates,
            run_nashconv=True,
            nashconv_br_updates=nashconv_br_updates,
            nashconv_num_envs=nashconv_num_envs,
            init_state_pool=init_state_pool,
        )
        log["population_index"] = s_idx
        log["archetype_idx"] = s_idx % num_seeds
        log["replicate"] = s_idx // num_seeds
        pop_list.append(tp)
        logs.append(log)

    stacked_population = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *pop_list)
    return stacked_population, logs


def finetune_population_under_intervention(
    base_population: ActorCriticParams,
    posterior_particles: jnp.ndarray,
    intervention: PolicyIntervention,
    horizon_quarters: int = 40,
    num_envs: int = 512,
    finetune_updates: int = 30,
    base_seed: int = 7000,
    init_state_pool: MacroState | None = None,
    n_archetypes: int | None = None,
) -> ActorCriticParams:
    n_pop = jax.tree.leaves(base_population)[0].shape[0]
    n_arch = n_pop if n_archetypes is None else int(n_archetypes)
    adapted_list = []
    for s_idx in range(n_pop):
        init_tp = jax.tree.map(lambda arr: arr[s_idx], base_population)
        tp_adapted, _ = train_single_population_seed(
            posterior_particles=posterior_particles,
            seed=base_seed + s_idx * 73,
            archetype_idx=s_idx % n_arch,
            horizon_quarters=horizon_quarters,
            num_envs=num_envs,
            num_updates=finetune_updates,
            lr=1.2e-4,
            ent_coef_start=0.020,
            ent_coef_end=0.018,
            init_team=init_tp,
            intervention=intervention,
            run_nashconv=False,
            # Fine-tuning starts from trained policies: hold the prior at its end value (no re-anchoring)
            # and skip extra historical episodes, so the matched control and treated arms differ only by
            # the intervention.
            prior_kl_start=BEHAVIOR_PRIOR_KL_END,
            prior_kl_end=BEHAVIOR_PRIOR_KL_END,
            historical_every=0,
            init_state_pool=init_state_pool,
        )
        adapted_list.append(tp_adapted)
    return jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *adapted_list)


def population_archetype_index(n_pop: int, n_archetypes: int) -> List[int]:
    """Archetype index of each population member (layout: member i -> archetype i % n_archetypes)."""
    return [i % max(1, n_archetypes) for i in range(n_pop)]
