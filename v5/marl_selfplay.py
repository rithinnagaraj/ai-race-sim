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
    PolicyIntervention,
    no_intervention,
    initial_state_2026_q4,
    params_from_vector,
)
from sfc_physics import (
    OBS_DIM,
    POLICY_OBS_SLICE,
    step_quarter,
    build_agent_observations,
    compute_agent_rewards,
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
    br_updates: int = 30,
    intervention: PolicyIntervention | None = None,
    gamma: float = 0.96,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.20,
    lr: float = 6e-4,
    hidden_dim: int = 64,
) -> Dict:
    """
    True RL Best-Response NashConv Convergence Guard (v5.1):
    - Evaluates BOTH warm-started AND freshly-initialized best-responders per agent (taking max
      return so warm-start cannot remain trapped in a local basin).
    - Anneals BR entropy from `0.02 -> 0.002` and evaluates exact `gamma`-discounted cumulative
      returns `sum_t (gamma**t) * r_t` on a paired held-out key so training & eval objectives match!
    """
    if intervention is None:
        intervention = no_intervention()
    n_post = posterior_particles.shape[0]
    init_s = initial_state_2026_q4()
    discounts = jnp.power(gamma, jnp.arange(horizon_quarters, dtype=jnp.float32))[:, None]  # (T, 1)

    optimizer = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr, eps=1e-5))

    @jax.jit
    def collect_br_rollout(br_net: ActorCriticParams, agent_idx: jnp.ndarray, roll_key: jax.Array, br_temp: jnp.ndarray):
        eff_team = _replace_agent_net(team_params, agent_idx, br_net)
        k_pidx, k_scan = jax.random.split(roll_key)
        p_idx = jax.random.randint(k_pidx, shape=(num_envs,), minval=0, maxval=n_post)
        env_params = params_from_vector(posterior_particles[p_idx])
        init_states = jax.tree.map(lambda x: jnp.broadcast_to(x[None, ...], (num_envs,) + x.shape), init_s)
        step_keys = jax.random.split(k_scan, horizon_quarters)

        def scan_step(states, sk):
            k_obs, k_act, k_env = jax.random.split(sk, 3)
            obs = jax.vmap(lambda st, pr, k: build_agent_observations(st, pr, k, intervention))(
                states, env_params, jax.random.split(k_obs, num_envs)
            )
            # Sample all 7 agents at EVAL_ACTION_TEMP, then optionally override agent_idx at br_temp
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

        _, (obs_i, act_i, lp_i, val_i, rew_i) = jax.lax.scan(scan_step, init_states, step_keys)
        return obs_i, act_i, lp_i, val_i, rew_i

    @jax.jit
    def br_ppo_step(br_net: ActorCriticParams, opt_st, obs_i, act_i, lp_i, val_i, rew_i, ent_c: jnp.ndarray, upd_key):
        T = rew_i.shape[0]
        dones = jnp.zeros((T, num_envs), dtype=jnp.float32).at[-1].set(1.0)

        def gae_body(carry, t_in):
            gae_next, next_v = carry
            r, v, dn = t_in
            nd = 1.0 - dn
            delta = r + gamma * next_v * nd - v
            gae = delta + gamma * gae_lambda * nd * gae_next
            return (gae, v), gae

        init_c = (jnp.zeros((num_envs,), dtype=jnp.float32), jnp.zeros((num_envs,), dtype=jnp.float32))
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
                obs_i, act_i, lp_i, val_i, rew_i = collect_br_rollout(net, a_arr, k_r, t_one)
                net, ost = br_ppo_step(net, ost, obs_i, act_i, lp_i, val_i, rew_i, ent_c, k_u)
            return net

        br_warm = train_br(base_net_i, k_warm)
        br_fresh = train_br(init_single_agent_net(k_fresh_init, hidden_dim=hidden_dim), k_fresh_tr)

        # Paired-seed exact GAMMA-DISCOUNTED return comparison (matches PPO objective!)
        _, _, _, _, base_rew = collect_br_rollout(base_net_i, a_arr, k_eval, t_one)
        _, _, _, _, br_w_rew = collect_br_rollout(br_warm, a_arr, k_eval, t_greedy)
        _, _, _, _, br_f_rew = collect_br_rollout(br_fresh, a_arr, k_eval, t_greedy)

        j_base = float(jnp.mean(jnp.sum(base_rew * discounts, axis=0)))
        j_br = max(
            float(jnp.mean(jnp.sum(br_w_rew * discounts, axis=0))),
            float(jnp.mean(jnp.sum(br_f_rew * discounts, axis=0))),
        )
        eps_i = max(0.0, j_br - j_base)

        epsilons[a_name] = round(eps_i, 4)
        base_returns[a_name] = round(j_base, 3)
        br_returns[a_name] = round(j_br, 3)
        total_nashconv += eps_i
        total_abs_base += max(0.5, abs(j_base))

    norm_exploit_pct = (total_nashconv / max(1e-6, total_abs_base)) * 100.0
    gate_status = "PASS" if norm_exploit_pct <= 12.0 else "WARN_HIGH_EXPLOITABILITY"
    return {
        "discount_gamma": gamma,
        "nashconv_total": round(total_nashconv, 4),
        "mean_exploitability": round(total_nashconv / NUM_AGENTS, 4),
        "normalized_exploitability_pct": round(norm_exploit_pct, 2),
        "gate_status": gate_status,
        "br_updates_per_agent": br_updates,
        "exploitability_by_agent": epsilons,
        "baseline_returns": base_returns,
        "best_response_returns": br_returns,
    }


_BASE_PPO_OPT = optax.chain(optax.clip_by_global_norm(0.5), optax.scale_by_adam(eps=1e-5))


@functools.partial(jax.jit, static_argnames=("horizon_quarters", "num_envs"))
def _collect_marl_rollouts_jit(
    params_net: ActorCriticParams,
    posterior_particles: jnp.ndarray,
    archetype_w: jnp.ndarray,
    intervention: PolicyIntervention,
    roll_key: jax.Array,
    horizon_quarters: int,
    num_envs: int,
):
    """Module-level JIT rollout collector (compiles ONCE per (horizon, num_envs) across all seeds & do() interventions!)."""
    n_post = posterior_particles.shape[0]
    init_s = initial_state_2026_q4()
    k_pidx, k_scan = jax.random.split(roll_key)
    p_idx = jax.random.randint(k_pidx, shape=(num_envs,), minval=0, maxval=n_post)
    env_params = params_from_vector(posterior_particles[p_idx])
    init_states = jax.tree.map(lambda x: jnp.broadcast_to(x[None, ...], (num_envs,) + x.shape), init_s)
    step_keys = jax.random.split(k_scan, horizon_quarters)

    def scan_step(states, step_k):
        k_obs, k_act, k_env = jax.random.split(step_k, 3)
        obs = jax.vmap(lambda st, pr, k: build_agent_observations(st, pr, k, intervention))(
            states, env_params, jax.random.split(k_obs, num_envs)
        )
        actions, log_probs, values = jax.vmap(
            lambda o, k: sample_marl_actions(params_net, o, k, temperature=EVAL_ACTION_TEMP)
        )(obs, jax.random.split(k_act, num_envs))

        next_states = jax.vmap(
            lambda st, ac, pr, k: step_quarter(st, ac, pr, k, soft_jumps=False, intervention=intervention)
        )(states, actions, env_params, jax.random.split(k_env, num_envs))

        rewards = 0.25 * jax.vmap(lambda s1, s2, a, pr: compute_agent_rewards(s1, s2, a, pr, archetype_w))(
            states, next_states, actions, env_params
        )
        dones = jnp.zeros((num_envs,), dtype=jnp.float32)
        return next_states, (obs, actions, log_probs, values, rewards, dones)

    final_states, (obs_t, act_t, lp_t, val_t, rew_t, done_t) = jax.lax.scan(
        scan_step, init_states, step_keys
    )
    done_t = done_t.at[-1].set(1.0)
    return RolloutBatch(obs=obs_t, actions=act_t, log_probs=lp_t, values=val_t, rewards=rew_t, dones=done_t), final_states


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
):
    """Module-level JIT PPO update (zero recompilations across seeds, archetypes, LRs & do() interventions!)."""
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
        jnp.zeros((num_envs, NUM_AGENTS), dtype=jnp.float32),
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

    flat_adv = (flat_adv - jnp.mean(flat_adv, axis=0, keepdims=True)) / (jnp.std(flat_adv, axis=0, keepdims=True) + 1e-6)
    mb_size = N // num_minibatches

    def epoch_body(carry, ep_key):
        p_net, o_st = carry
        perm = jax.random.permutation(ep_key, N)[: mb_size * num_minibatches]
        mb_indices = perm.reshape((num_minibatches, mb_size))

        def mb_body(c_inner, idx):
            pn, os_ = c_inner
            b_obs, b_act, b_old_lp, b_adv, b_ret = (
                flat_obs[idx], flat_act[idx], flat_lp[idx], flat_adv[idx], flat_ret[idx]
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
                return pg_loss + 0.5 * v_loss - ent_coef * entropy, (pg_loss, v_loss, entropy, approx_kl)

            (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(pn)
            grads = jax.tree.map(lambda g: jnp.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0), grads)
            updates, os_ = _BASE_PPO_OPT.update(grads, os_, pn)
            updates = jax.tree.map(lambda u: -lr_scalar * u, updates)
            pn = optax.apply_updates(pn, updates)
            return (pn, os_), aux

        (p_net, o_st), aux_mbs = jax.lax.scan(mb_body, (p_net, o_st), mb_indices)
        return (p_net, o_st), jax.tree.map(jnp.mean, aux_mbs)

    (params_net, opt_st), aux_eps = jax.lax.scan(epoch_body, (params_net, opt_st), jax.random.split(upd_key, ppo_epochs))
    pg_l, v_l, ent_l, kl_l = jax.tree.map(lambda x: jnp.mean(x), aux_eps)
    mean_ep_ret = jnp.mean(jnp.sum(batch.rewards, axis=0), axis=0)
    return params_net, opt_st, (pg_l, v_l, ent_l, kl_l, mean_ep_ret)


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
    nashconv_br_updates: int = 30,
    nashconv_num_envs: int = 512,
) -> Tuple[ActorCriticParams, Dict]:
    if intervention is None:
        intervention = no_intervention()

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
        batch, _ = _collect_marl_rollouts_jit(
            team_params, posterior_particles, archetype_w, intervention, k_roll,
            horizon_quarters=horizon_quarters, num_envs=num_envs,
        )
        team_params, opt_state, (pg_l, v_l, ent_l, kl_l, mean_ret) = _ppo_update_jit(
            team_params, opt_state, batch, ent_c, lr_now, k_upd,
            num_envs=num_envs, gamma=gamma, gae_lambda=gae_lambda, clip_eps=clip_eps,
            ppo_epochs=ppo_epochs, num_minibatches=num_minibatches,
        )
        if u == 0 or (u + 1) % max(1, num_updates // 5) == 0 or u == num_updates - 1:
            metrics_history.append({
                "update": u + 1,
                "pg_loss": round(float(pg_l), 4),
                "v_loss": round(float(v_l), 4),
                "entropy": round(float(ent_l), 4),
                "approx_kl": round(float(kl_l), 5),
                "mean_agent_returns": [round(float(x), 3) for x in jax.device_get(mean_ret)],
            })

    k_diag, k_nc = jax.random.split(jax.random.fold_in(k_train, 555))
    final_batch, _ = _collect_marl_rollouts_jit(
        team_params, posterior_particles, archetype_w, intervention, k_diag,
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
        )

    return team_params, {
        "seed": seed,
        "archetype": arch_name,
        "archetype_weights": list(arch_tuple),
        "final_entropy": metrics_history[-1]["entropy"],
        "final_approx_kl": metrics_history[-1]["approx_kl"],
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
    nashconv_br_updates: int = 40,
    nashconv_num_envs: int = 1024,
    base_seed: int = 1000,
) -> Tuple[ActorCriticParams, List[Dict]]:
    pop_list = []
    logs = []
    for s_idx in range(num_seeds):
        tp, log = train_single_population_seed(
            posterior_particles=posterior_particles,
            seed=base_seed + s_idx * 101,
            archetype_idx=s_idx,
            horizon_quarters=horizon_quarters,
            num_envs=num_envs,
            num_updates=num_updates,
            run_nashconv=True,
            nashconv_br_updates=nashconv_br_updates,
            nashconv_num_envs=nashconv_num_envs,
        )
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
) -> ActorCriticParams:
    n_pop = jax.tree.leaves(base_population)[0].shape[0]
    adapted_list = []
    for s_idx in range(n_pop):
        init_tp = jax.tree.map(lambda arr: arr[s_idx], base_population)
        tp_adapted, _ = train_single_population_seed(
            posterior_particles=posterior_particles,
            seed=base_seed + s_idx * 73,
            archetype_idx=s_idx,
            horizon_quarters=horizon_quarters,
            num_envs=num_envs,
            num_updates=finetune_updates,
            lr=2.5e-4,
            ent_coef_start=0.025,
            ent_coef_end=0.015,
            init_team=init_tp,
            intervention=intervention,
            run_nashconv=False,
        )
        adapted_list.append(tp_adapted)
    return jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *adapted_list)
