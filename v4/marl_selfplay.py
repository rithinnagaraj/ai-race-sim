"""
Stage 2: Multi-Seed Population Deep MARL Self-Play (Pure-JAX Vectorized PPO).

Trains 7 bounded-rationality strategic actors simultaneously on the quarterly SFC world
with partial/sectoral observability (`OBS_DIM = 24`) across `marl_seeds` diverse population
seeds (each seed also carries mild institutional reward-weight diversity to surface
equilibrium multiplicity — e.g., racing vs. cautious vs. credit-disciplined equilibria).

Key JAX design choices for L4 speed & stability:
- Pure JAX/Optax Actor-Critic MLPs (LayerNorm + Tanh + orthogonal init, 2x64 hidden units)
  batched cleanly over all 7 agents via `jax.vmap` (zero Flax/Haiku version fragility).
- Vectorized rollout (`num_envs = 2048` parallel worlds per GPU batch, sampling structural
  parameters directly from Stage 1's calibrated Bayesian posterior!).
- GAE + Clipped PPO + Value Clipping + Entropy Annealing + Global Grad-Norm Clipping.
- Includes a Best-Response Exploitability Diagnostic Probe to verify equilibrium quality.
"""

from __future__ import annotations
from typing import Dict, List, NamedTuple, Tuple
import jax
import jax.numpy as jnp
import optax

from config import (
    NUM_AGENTS,
    NUM_ACTIONS,
    AGENT_NAMES,
    initial_state_2026_q4,
    params_from_vector,
)
from sfc_physics import (
    OBS_DIM,
    step_quarter,
    build_agent_observations,
    compute_agent_rewards,
)


class ActorCriticParams(NamedTuple):
    """Parameters for ONE agent's MLP actor-critic (shared trunk + separate heads)."""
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
    init_fn = jax.nn.initializers.orthogonal(scale=scale)
    return init_fn(key, shape, dtype=jnp.float32)


def init_single_agent_net(key: jax.Array, hidden_dim: int = 64) -> ActorCriticParams:
    k1, k2, k3, k4 = jax.random.split(key, 4)
    return ActorCriticParams(
        w1=_ortho_init(k1, (OBS_DIM, hidden_dim), scale=jnp.sqrt(2.0)),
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
    """Returns stacked ActorCriticParams with leading axis (NUM_AGENTS, ...)."""
    keys = jax.random.split(key, NUM_AGENTS)
    return jax.vmap(lambda k: init_single_agent_net(k, hidden_dim))(keys)


def _layer_norm(x: jnp.ndarray, g: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    mu = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.var(x, axis=-1, keepdims=True)
    return g * (x - mu) / jnp.sqrt(var + 1e-5) + b


def forward_single_agent(net: ActorCriticParams, obs: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """obs: (..., OBS_DIM) -> logits: (..., NUM_ACTIONS), value: (...,)"""
    h = jnp.tanh(_layer_norm(obs @ net.w1 + net.b1, net.ln1_g, net.ln1_b))
    h = jnp.tanh(_layer_norm(h @ net.w2 + net.b2, net.ln2_g, net.ln2_b))
    logits = h @ net.w_pi + net.b_pi
    value = jnp.squeeze(h @ net.w_v + net.b_v, axis=-1)
    return logits, value


def forward_all_agents(team_params: ActorCriticParams, obs_all: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    obs_all: (..., NUM_AGENTS, OBS_DIM)
    Returns logits (..., NUM_AGENTS, NUM_ACTIONS) and values (..., NUM_AGENTS).
    """
    # Move agent axis to 0 for clean vmap over NUM_AGENTS
    obs_a_first = jnp.moveaxis(obs_all, -2, 0)
    logits_a, values_a = jax.vmap(forward_single_agent)(team_params, obs_a_first)
    return jnp.moveaxis(logits_a, 0, -2), jnp.moveaxis(values_a, 0, -1)


def sample_marl_actions(
    team_params: ActorCriticParams,
    obs_all: jnp.ndarray,  # (NUM_AGENTS, OBS_DIM)
    key: jax.Array,
    temperature: float = 1.0,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Sample discrete actions (7,), log_probs (7,), and values (7,) for a single world."""
    logits, values = forward_all_agents(team_params, obs_all)
    scaled_logits = logits / jnp.maximum(0.1, temperature)
    log_probs_all = jax.nn.log_softmax(scaled_logits, axis=-1)
    keys = jax.random.split(key, NUM_AGENTS)
    actions = jax.vmap(jax.random.categorical)(keys, scaled_logits).astype(jnp.int32)
    chosen_lp = log_probs_all[jnp.arange(NUM_AGENTS), actions]
    return actions, chosen_lp, values


class RolloutBatch(NamedTuple):
    obs: jnp.ndarray       # (T, B, 7, OBS_DIM)
    actions: jnp.ndarray   # (T, B, 7)
    log_probs: jnp.ndarray # (T, B, 7)
    values: jnp.ndarray    # (T, B, 7)
    rewards: jnp.ndarray   # (T, B, 7)
    dones: jnp.ndarray     # (T, B)


# 5 genuinely distinct institutional trade-off archetypes [race_w, safety_w, fomo_w, hawk_w, populist_w]
# Replaces mathematically invariant scalar reward multipliers so MARL spans real equilibrium multiplicity!
POPULATION_ARCHETYPES: Tuple[Tuple[str, Tuple[float, float, float, float, float]], ...] = (
    ("empirical_balanced",      (1.00, 1.00, 1.00, 1.00, 1.00)),
    ("hubristic_fomo_race",     (1.50, 0.55, 1.55, 1.15, 0.65)),
    ("precautionary_safety",    (0.65, 1.75, 0.70, 0.80, 1.45)),
    ("geopolitical_hardline",   (1.30, 0.85, 1.10, 1.70, 1.10)),
    ("frugal_roi_disciplined",  (0.80, 1.10, 0.45, 0.85, 1.25)),
)


def train_single_population_seed(
    posterior_particles: jnp.ndarray,  # (N_post, 12)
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
) -> Tuple[ActorCriticParams, Dict]:
    """
    Train one complete 7-agent MARL population member via vectorized IPPO on GPU
    under a distinct institutional trade-off archetype to span real equilibrium multiplicity.
    """
    key = jax.random.PRNGKey(seed)
    k_net, k_train = jax.random.split(key, 2)

    arch_name, arch_tuple = POPULATION_ARCHETYPES[archetype_idx % len(POPULATION_ARCHETYPES)]
    archetype_w = jnp.asarray(arch_tuple, dtype=jnp.float32)

    team_params = init_team_params(k_net, hidden_dim=hidden_dim)

    schedule = optax.linear_schedule(init_value=lr, end_value=lr * 0.25, transition_steps=num_updates * ppo_epochs * num_minibatches)
    optimizer = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(schedule, eps=1e-5))
    opt_state = optimizer.init(team_params)

    n_post = posterior_particles.shape[0]
    init_s = initial_state_2026_q4()

    @jax.jit
    def collect_rollouts(params_net: ActorCriticParams, roll_key: jax.Array):
        k_pidx, k_scan = jax.random.split(roll_key)
        p_idx = jax.random.randint(k_pidx, shape=(num_envs,), minval=0, maxval=n_post)
        env_thetas = posterior_particles[p_idx]  # (B, 10)
        env_params = params_from_vector(env_thetas)
        init_states = jax.tree.map(lambda x: jnp.broadcast_to(x[None, ...], (num_envs,) + x.shape), init_s)

        step_keys = jax.random.split(k_scan, horizon_quarters)

        def scan_step(states, step_k):
            k_obs, k_act, k_env = jax.random.split(step_k, 3)
            obs_keys = jax.random.split(k_obs, num_envs)
            act_keys = jax.random.split(k_act, num_envs)
            env_keys = jax.random.split(k_env, num_envs)

            obs = jax.vmap(build_agent_observations)(states, env_params, obs_keys)  # (B, 7, 24)
            actions, log_probs, values = jax.vmap(
                lambda o, k: sample_marl_actions(params_net, o, k, temperature=1.0)
            )(obs, act_keys)

            next_states = jax.vmap(
                lambda st, ac, pr, k: step_quarter(st, ac, pr, k, soft_jumps=False)
            )(states, actions, env_params, env_keys)

            rewards = jax.vmap(lambda s1, s2, a, pr: compute_agent_rewards(s1, s2, a, pr, archetype_w))(
                states, next_states, actions, env_params
            )
            # Scale quarterly rewards by 0.25 so discounted episode returns stay cleanly in [-4, +8] for critic stability
            rewards = 0.25 * rewards
            dones = jnp.zeros((num_envs,), dtype=jnp.float32)

            return next_states, (obs, actions, log_probs, values, rewards, dones)

        final_states, (obs_t, act_t, lp_t, val_t, rew_t, done_t) = jax.lax.scan(
            scan_step, init_states, step_keys
        )
        # Terminal episode boundary: mark last step done=1.0 so GAE terminates cleanly at horizon
        done_t = done_t.at[-1].set(1.0)
        batch = RolloutBatch(obs=obs_t, actions=act_t, log_probs=lp_t, values=val_t, rewards=rew_t, dones=done_t)
        return batch, final_states

    @jax.jit
    def ppo_update(
        params_net: ActorCriticParams,
        opt_st,
        batch: RolloutBatch,
        ent_coef: jnp.ndarray,
        upd_key: jax.Array,
    ):
        # Compute GAE backwards over T steps (vectorized over B and 7 agents)
        T = batch.rewards.shape[0]

        def gae_body(carry, t_inputs):
            gae_next, next_val = carry
            rew, val, done = t_inputs
            not_done = (1.0 - done)[:, None]  # (B, 1)
            delta = rew + gamma * next_val * not_done - val
            gae = delta + gamma * gae_lambda * not_done * gae_next
            return (gae, val), gae

        init_carry = (jnp.zeros((num_envs, NUM_AGENTS), dtype=jnp.float32), jnp.zeros((num_envs, NUM_AGENTS), dtype=jnp.float32))
        _, adv_rev = jax.lax.scan(
            gae_body,
            init_carry,
            (batch.rewards[::-1], batch.values[::-1], batch.dones[::-1]),
        )
        advantages = adv_rev[::-1]  # (T, B, 7)
        returns = advantages + batch.values

        # Flatten (T, B) -> (N_samples,) while preserving agent axis 7
        N = T * num_envs
        flat_obs = batch.obs.reshape((N, NUM_AGENTS, OBS_DIM))
        flat_act = batch.actions.reshape((N, NUM_AGENTS))
        flat_lp = batch.log_probs.reshape((N, NUM_AGENTS))
        flat_val = batch.values.reshape((N, NUM_AGENTS))
        flat_adv = advantages.reshape((N, NUM_AGENTS))
        flat_ret = returns.reshape((N, NUM_AGENTS))

        # Per-agent advantage normalization
        adv_mean = jnp.mean(flat_adv, axis=0, keepdims=True)
        adv_std = jnp.std(flat_adv, axis=0, keepdims=True) + 1e-6
        flat_adv = (flat_adv - adv_mean) / adv_std

        mb_size = N // num_minibatches

        def epoch_body(carry, ep_key):
            p_net, o_st = carry
            perm = jax.random.permutation(ep_key, N)[: mb_size * num_minibatches]
            mb_indices = perm.reshape((num_minibatches, mb_size))

            def mb_body(c_inner, idx):
                pn, os = c_inner
                b_obs = flat_obs[idx]
                b_act = flat_act[idx]
                b_old_lp = flat_lp[idx]
                b_old_v = flat_val[idx]
                b_adv = flat_adv[idx]
                b_ret = flat_ret[idx]

                def loss_fn(net):
                    logits, vals = forward_all_agents(net, b_obs)  # (M, 7, 4), (M, 7)
                    log_probs_all = jax.nn.log_softmax(logits, axis=-1)
                    probs_all = jnp.exp(log_probs_all)
                    new_lp = jnp.take_along_axis(log_probs_all, b_act[..., None], axis=-1).squeeze(-1)

                    log_ratio = jnp.clip(new_lp - b_old_lp, -10.0, 10.0)
                    ratio = jnp.exp(log_ratio)
                    pg1 = -b_adv * ratio
                    pg2 = -b_adv * jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                    pg_loss = jnp.mean(jnp.maximum(pg1, pg2))

                    # Smooth Huber value loss (avoids tight +/-0.20 clipping starving early critic convergence!)
                    v_loss = jnp.mean(optax.huber_loss(vals, b_ret, delta=2.0))

                    entropy = -jnp.mean(jnp.sum(probs_all * log_probs_all, axis=-1))
                    approx_kl = jnp.mean((ratio - 1.0) - log_ratio)
                    total_loss = pg_loss + 0.5 * v_loss - ent_coef * entropy
                    return total_loss, (pg_loss, v_loss, entropy, approx_kl)

                (loss_val, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(pn)
                grads = jax.tree.map(lambda g: jnp.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0), grads)
                updates, os = optimizer.update(grads, os, pn)
                pn = optax.apply_updates(pn, updates)
                return (pn, os), aux

            (p_net, o_st), aux_mbs = jax.lax.scan(mb_body, (p_net, o_st), mb_indices)
            return (p_net, o_st), jax.tree.map(jnp.mean, aux_mbs)

        ep_keys = jax.random.split(upd_key, ppo_epochs)
        (params_net, opt_st), aux_eps = jax.lax.scan(epoch_body, (params_net, opt_st), ep_keys)
        pg_l, v_l, ent_l, kl_l = jax.tree.map(lambda x: jnp.mean(x), aux_eps)
        mean_ep_ret = jnp.mean(jnp.sum(batch.rewards, axis=0), axis=0)  # (7,)
        return params_net, opt_st, (pg_l, v_l, ent_l, kl_l, mean_ep_ret)

    metrics_history = []
    for u in range(num_updates):
        k_roll, k_upd, k_train = jax.random.split(k_train, 3)
        frac = u / max(1, num_updates - 1)
        ent_c = jnp.asarray(ent_coef_start + frac * (ent_coef_end - ent_coef_start), dtype=jnp.float32)

        batch, _ = collect_rollouts(team_params, k_roll)
        team_params, opt_state, (pg_l, v_l, ent_l, kl_l, mean_ret) = ppo_update(
            team_params, opt_state, batch, ent_c, k_upd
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

    # Compute final policy action distribution & unilateral best-response exploitability probe
    k_diag, k_exp = jax.random.split(jax.random.fold_in(k_train, 555))
    final_batch, _ = collect_rollouts(team_params, k_diag)
    act_np = jax.device_get(final_batch.actions)  # (T, B, 7)
    base_ep_returns = jax.device_get(jnp.mean(jnp.sum(final_batch.rewards, axis=0), axis=0))  # (7,)

    action_mix = {}
    for a_idx, a_name in enumerate(AGENT_NAMES):
        counts = [float((act_np[:, :, a_idx] == k).mean()) for k in range(NUM_ACTIONS)]
        action_mix[a_name] = [round(c, 3) for c in counts]

    # Exploitability proxy: max gain any single agent gets by unilaterally forcing a constant pure strategy
    @jax.jit
    def eval_unilateral_deviation(agent_idx: int, forced_act: int, dev_key: jax.Array) -> jnp.ndarray:
        n_dev = min(256, num_envs)
        k_p, k_s = jax.random.split(dev_key)
        p_idx = jax.random.randint(k_p, (n_dev,), 0, n_post)
        e_params = params_from_vector(posterior_particles[p_idx])
        init_st = jax.tree.map(lambda x: jnp.broadcast_to(x[None, ...], (n_dev,) + x.shape), init_s)
        s_keys = jax.random.split(k_s, horizon_quarters)

        def body(st, sk):
            ko, ka, ke = jax.random.split(sk, 3)
            obs = jax.vmap(build_agent_observations)(st, e_params, jax.random.split(ko, n_dev))
            acts, _, _ = jax.vmap(lambda o, k: sample_marl_actions(team_params, o, k, 1.0))(
                obs, jax.random.split(ka, n_dev)
            )
            acts = acts.at[:, agent_idx].set(forced_act)
            nst = jax.vmap(lambda s_, a_, pr_, k_: step_quarter(s_, a_, pr_, k_, soft_jumps=False))(
                st, acts, e_params, jax.random.split(ke, n_dev)
            )
            rews = 0.25 * jax.vmap(lambda s1, s2, a, pr: compute_agent_rewards(s1, s2, a, pr, archetype_w))(
                st, nst, acts, e_params
            )
            return nst, rews[:, agent_idx]

        _, agent_rews = jax.lax.scan(body, init_st, s_keys)
        return jnp.mean(jnp.sum(agent_rews, axis=0))

    max_dev_gains = {}
    for a_idx, a_name in enumerate(AGENT_NAMES):
        best_gain = 0.0
        for act_k in range(NUM_ACTIONS):
            dk = jax.random.fold_in(k_exp, a_idx * 10 + act_k)
            dev_ret = float(eval_unilateral_deviation(a_idx, act_k, dk))
            best_gain = max(best_gain, dev_ret - float(base_ep_returns[a_idx]))
        max_dev_gains[a_name] = round(best_gain, 4)

    return team_params, {
        "seed": seed,
        "archetype": arch_name,
        "archetype_weights": list(arch_tuple),
        "final_entropy": metrics_history[-1]["entropy"],
        "final_approx_kl": metrics_history[-1]["approx_kl"],
        "mean_exploitability_gap": round(sum(max_dev_gains.values()) / NUM_AGENTS, 4),
        "exploitability_by_agent": max_dev_gains,
        "action_mix": action_mix,
        "training_curve": metrics_history,
    }


def train_marl_population(
    posterior_particles: jnp.ndarray,
    num_seeds: int = 5,
    horizon_quarters: int = 40,
    num_envs: int = 2048,
    num_updates: int = 220,
    base_seed: int = 1000,
) -> Tuple[ActorCriticParams, List[Dict]]:
    """
    Train `num_seeds` diverse 7-agent MARL populations across distinct institutional archetypes
    and stack them into a single PyTree with leading axis `(num_seeds, NUM_AGENTS, ...)`.
    """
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
        )
        pop_list.append(tp)
        logs.append(log)

    stacked_population = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *pop_list)
    return stacked_population, logs
