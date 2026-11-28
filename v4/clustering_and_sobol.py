"""
Stage 3C: Zero-Prior Unsupervised Emergent Trajectory Clustering + GPU Saltelli/Sobol Sensitivity.

1. Unsupervised Emergent Clustering (NO pre-baked scenario buckets!):
   - Extracts a 22-D macro+micro feature vector per trajectory (5 jagged capabilities, gaps, GW,
     revenue, ROI, capex drawdown, credit spread, inference share, alignment, governance, treaty,
     backlash, Taiwan rupture, espionage leaks, micro neocloud default rate, micro K-shaped Gini,
     junior unemployment, enterprise distress).
   - Runs GPU-accelerated multi-start K-Means++ across K in [6, 10] and selects optimal K via
     Silhouette score on a stratified GPU subsample.
   - Extracts the exact Medoid trajectory for every emergent cluster and constructs a strictly
     a-posteriori data-driven physical descriptor from centroid z-scores.

2. GPU-Vectorized Saltelli / Sobol Global Sensitivity Analysis (S_1, S_T):
   - Evaluates Halton quasi-random parameter matrices A, B, and A_B^(j) across all 10 structural
     uncertainties using Common Random Numbers (CRN) and the converged MARL population!
"""

from __future__ import annotations
import functools
from typing import Dict, List, Tuple
import numpy as np
import jax
import jax.numpy as jnp

from config import (
    PARAM_NAMES,
    CAP_CODE_MATH,
    CAP_AGENCY,
    CAP_AI_RD,
    CAP_CYBER_BIO,
    CAP_PHYS_WETLAB,
    MacroState,
    Params,
    initial_state_2026_q4,
    params_from_vector,
    prior_bounds_arrays,
)
from sfc_physics import (
    step_quarter,
    build_agent_observations,
    compute_diagnostics,
)
from marl_selfplay import ActorCriticParams, sample_marl_actions

EVAL_FEATURE_NAMES: Tuple[str, ...] = (
    "us_code_math",
    "us_long_horizon_agency",
    "us_ai_rd",
    "us_cyber_bio",
    "us_physical_wetlab",
    "us_vs_open_gap",
    "us_vs_china_gap",
    "gw_energized",
    "ai_revenue_usd_b",
    "roi_coverage",
    "max_capex_drawdown",
    "credit_spread_bps",
    "inference_share",
    "alignment_assurance",
    "governance_bindingness",
    "treaty_strength",
    "public_backlash",
    "taiwan_ruptured",
    "espionage_leaks",
    "micro_default_rate",
    "micro_gini_labor_stress",
    "gdp_ai_lift_pct",
    "enterprise_adoption",
    "token_price_index",
)


def extract_eval_features(s: MacroState, p: Params) -> jnp.ndarray:
    """Extract 24-D macro+micro trajectory signature for unsupervised clustering."""
    d = compute_diagnostics(s, p)
    return jnp.asarray([
        s.cap_us_closed[CAP_CODE_MATH],
        s.cap_us_closed[CAP_AGENCY],
        s.cap_us_closed[CAP_AI_RD],
        s.cap_us_closed[CAP_CYBER_BIO],
        s.cap_us_closed[CAP_PHYS_WETLAB],
        d["us_open_gap"],
        d["us_china_gap"],
        s.gw_energized,
        s.ai_revenue_annual,
        d["roi_coverage"],
        s.max_capex_drawdown,
        s.credit_spread_bps,
        s.inference_share,
        s.alignment_assurance,
        s.governance_bindingness,
        s.treaty_strength,
        s.public_backlash,
        s.taiwan_ruptured,
        s.espionage_leaks,
        s.micro_default_rate,
        s.micro_gini_labor_stress,
        s.gdp_ai_lift_pct,
        s.enterprise_adoption,
        s.token_price_index,
    ], dtype=jnp.float32)


@functools.partial(jax.jit, static_argnums=(2, 3))
def _lloyd_scan_gpu(
    Z: jnp.ndarray,
    init_C: jnp.ndarray,
    k: int,
    max_iter: int = 35,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Module-level static-k JIT Lloyd K-Means scan (compiled once per k, zero closure recompilations!)."""
    z_norm = jnp.sum(Z * Z, axis=-1, keepdims=True)

    def body(curr_C, _):
        c_norm = jnp.sum(curr_C * curr_C, axis=-1)[None, :]
        d2_mat = jnp.maximum(0.0, z_norm + c_norm - 2.0 * (Z @ curr_C.T))
        labels = jnp.argmin(d2_mat, axis=-1)
        oh = jax.nn.one_hot(labels, k, dtype=jnp.float32)
        counts = jnp.sum(oh, axis=0)
        sums = oh.T @ Z
        new_C = jnp.where(counts[:, None] > 0.5, sums / jnp.maximum(1.0, counts[:, None]), curr_C)
        return new_C, None

    final_C, _ = jax.lax.scan(body, init_C, None, length=max_iter)
    c_norm = jnp.sum(final_C * final_C, axis=-1)[None, :]
    d2_final = jnp.maximum(0.0, z_norm + c_norm - 2.0 * (Z @ final_C.T))
    final_labels = jnp.argmin(d2_final, axis=-1)
    final_inertia = jnp.sum(jnp.min(d2_final, axis=-1))
    return final_C, final_labels, final_inertia


def _gpu_kmeans_pp(Z: jnp.ndarray, k: int, key: jax.Array, max_iter: int = 35) -> Tuple[jnp.ndarray, jnp.ndarray, float]:
    """Pure-JAX GPU K-Means++ seeding + module-level compiled Lloyd scan."""
    n = Z.shape[0]
    k_init, _ = jax.random.split(key)

    first_idx = int(jax.random.randint(k_init, (), 0, n))
    centroids = [Z[first_idx]]
    min_d2 = jnp.full((n,), jnp.inf, dtype=jnp.float32)

    for c in range(1, k):
        kc = jax.random.fold_in(k_init, c)
        diff = Z - centroids[-1][None, :]
        d2 = jnp.sum(diff * diff, axis=-1)
        min_d2 = jnp.minimum(min_d2, d2)
        probs = min_d2 / jnp.maximum(1e-12, jnp.sum(min_d2))
        chosen = int(jax.random.categorical(kc, jnp.log(jnp.maximum(1e-12, probs))))
        centroids.append(Z[chosen])

    init_C = jnp.stack(centroids, axis=0)
    C, labels, inertia = _lloyd_scan_gpu(Z, init_C, k, max_iter)
    return C, labels, float(inertia)


@functools.partial(jax.jit, static_argnums=(2,))
def _gpu_silhouette(Z_sub: jnp.ndarray, labels_sub: jnp.ndarray, k: int) -> jnp.ndarray:
    """Exact pairwise Silhouette score on GPU subsample (static k prevents ConcretizationTypeError!)."""
    S = Z_sub.shape[0]
    diff = Z_sub[:, None, :] - Z_sub[None, :, :]
    D = jnp.sqrt(jnp.maximum(1e-12, jnp.sum(diff * diff, axis=-1)))  # (S, S)
    oh = jax.nn.one_hot(labels_sub, k, dtype=jnp.float32)           # (S, k)

    # Sum of distances from point i to all points in cluster c: (S, k)
    dist_sums = D @ oh
    counts = jnp.sum(oh, axis=0)[None, :]  # (1, k)

    own_mask = oh > 0.5
    # Intra-cluster mean distance a(i) excluding self (subtract 1 from own cluster count)
    a_i = jnp.sum(jnp.where(own_mask, dist_sums / jnp.maximum(1.0, counts - 1.0), 0.0), axis=-1)
    # Nearest-other-cluster mean distance b(i)
    other_means = jnp.where(own_mask | (counts < 0.5), jnp.inf, dist_sums / jnp.maximum(1.0, counts))
    b_i = jnp.min(other_means, axis=-1)

    sil = (b_i - a_i) / jnp.maximum(1e-8, jnp.maximum(a_i, b_i))
    return jnp.mean(jnp.where(jnp.isfinite(sil), sil, 0.0))


def _describe_emergent_cluster(raw: Dict[str, float], z: Dict[str, float], horizon_key: str = "5yr") -> str:
    """
    Horizon-aware, strictly a-posteriori descriptive label derived from TRUE physical regime markers
    AND strongest z-score differentiators (never stamps generic bust/wall labels onto baseline clusters!).
    """
    tags: List[str] = []

    # 1. Singular physical/macro regime markers
    if raw["taiwan_ruptured"] >= 0.45:
        tags.append("Taiwan Silicon Rupture & Stagflation")

    if raw["micro_default_rate"] >= 0.12 or (z["max_capex_drawdown"] >= 0.55 and z["ai_revenue_usd_b"] <= -0.45):
        tags.append("Severe Capex Bust & Credit Contagion")
    elif z["ai_revenue_usd_b"] >= 0.50 and raw["micro_default_rate"] < 0.05 and raw["taiwan_ruptured"] < 0.25:
        tags.append("High-ROI Post-Normalization Expansion")

    # Capability regime relative to horizon distribution + absolute AL5 RSI threshold (>= 4.4)
    if raw["us_ai_rd"] >= 4.40:
        tags.append("AL5 RSI / Frontier Breakout")
    elif z["us_ai_rd"] <= -0.55:
        tags.append("Architectural Scaling Plateau (Normal Tech)")
    elif z["us_ai_rd"] >= 0.55:
        tags.append("Accelerated Frontier Scaling")

    # 2. Fill remaining slots (up to 3 tags) from strongest distinctive z-score axes
    axis_candidates = [
        (z["us_vs_china_gap"], "US Frontier Lead", "Bipolar US–China Parity"),
        (-z["us_vs_open_gap"], "Open-Weight Commoditization", "Closed-Weight Oligopoly Moat"),
        (z["public_backlash"], "Populist Backlash & Regulatory Drag", "Low-Friction Enterprise Diffusion"),
        (z["treaty_strength"], "Multilateral Compute Governance", "Unregulated Racing Regime"),
        (z["micro_gini_labor_stress"], "K-Shaped Labor Polarization", "Broadly Absorbed Labor Transition"),
        (z["inference_share"], "Inference-Saturated Fleet", "Training-Heavy Compute Allocation"),
        (-z["alignment_assurance"], "Eroded Alignment Margin", "High Alignment Assurance"),
    ]
    ranked_z = sorted(axis_candidates, key=lambda item: abs(item[0]), reverse=True)
    for z_val, pos_lbl, neg_lbl in ranked_z:
        if len(tags) >= 3:
            break
        if abs(z_val) >= 0.35:
            lbl = pos_lbl if z_val > 0 else neg_lbl
            if lbl not in tags:
                tags.append(lbl)

    if not tags:
        tags.append("Post-Reset Grinding Oligopoly")
    return " + ".join(tags[:3])


def discover_emergent_trajectories_gpu(
    all_features: np.ndarray,           # (N, 24) float32 on host/device
    sample_medoid_meta: List[Dict],     # metadata for first M trajectories (aligned with all_features[:M])
    horizon_key: str = "5yr",
    k_min: int = 6,
    k_max: int = 10,
    seed: int = 2026,
) -> Dict:
    """
    Zero-prior unsupervised emergent trajectory clustering on GPU.
    Fits K-Means++ across K in [k_min, k_max], selects K by Silhouette score,
    assigns all N trajectories, and extracts exact medoid causal paths.
    """
    X = jnp.asarray(all_features, dtype=jnp.float32)
    N, D = X.shape
    means = jnp.mean(X, axis=0)
    stds = jnp.maximum(1e-6, jnp.std(X, axis=0))
    Z = (X - means[None, :]) / stds[None, :]

    # Fit on stratified subsample (up to 16,384) for speed, then assign ALL N points
    fit_n = min(N, 16384)
    stride = max(1, N // fit_n)
    Z_fit = Z[::stride][:fit_n]

    sil_n = min(fit_n, 1536)
    sil_stride = max(1, fit_n // sil_n)
    Z_sil = Z_fit[::sil_stride][:sil_n]

    key = jax.random.PRNGKey(seed)
    best_k = k_min
    best_sil = -2.0
    best_C = None
    k_diagnostics = []

    for k in range(k_min, k_max + 1):
        best_inertia = float("inf")
        best_run_C = None
        best_run_labels = None
        for r in range(3):
            kr = jax.random.fold_in(key, k * 31 + r)
            C_r, lbl_r, inert_r = _gpu_kmeans_pp(Z_fit, k, kr, max_iter=35)
            if inert_r < best_inertia:
                best_inertia = inert_r
                best_run_C = C_r
                best_run_labels = lbl_r
        lbl_sil = best_run_labels[::sil_stride][:sil_n]
        sil = float(_gpu_silhouette(Z_sil, lbl_sil, k))
        k_diagnostics.append({"k": k, "silhouette": round(sil, 4), "inertia": round(best_inertia, 1)})
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_C = best_run_C

    # Assign ALL N trajectories to best_C
    z_norm = jnp.sum(Z * Z, axis=-1, keepdims=True)
    c_norm = jnp.sum(best_C * best_C, axis=-1)[None, :]
    d2_all = jnp.maximum(0.0, z_norm + c_norm - 2.0 * (Z @ best_C.T))
    labels_all = np.asarray(jax.device_get(jnp.argmin(d2_all, axis=-1)))
    d2_meta = np.asarray(jax.device_get(d2_all[: len(sample_medoid_meta)]))
    X_np = np.asarray(all_features)
    C_np = np.asarray(jax.device_get(best_C))

    clusters = []
    for c in range(best_k):
        mask = labels_all == c
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        raw_mean = X_np[mask].mean(axis=0)
        raw_dict = {EVAL_FEATURE_NAMES[j]: round(float(raw_mean[j]), 3) for j in range(D)}
        z_dict = {EVAL_FEATURE_NAMES[j]: round(float(C_np[c, j]), 2) for j in range(D)}

        # Find nearest medoid inside sample_medoid_meta belonging to cluster c
        meta_mask = labels_all[: len(sample_medoid_meta)] == c
        if meta_mask.any():
            cand_indices = np.where(meta_mask)[0]
            best_m = cand_indices[int(np.argmin(d2_meta[cand_indices, c]))]
            medoid = sample_medoid_meta[int(best_m)]
        else:
            medoid = None

        clusters.append({
            "cluster_id": f"E_{c + 1}",
            "emergent_descriptor": _describe_emergent_cluster(raw_dict, z_dict, horizon_key=horizon_key),
            "probability": round(cnt / N, 4),
            "probability_pct": round((cnt / N) * 100.0, 2),
            "rollout_count": cnt,
            "centroid_physical": raw_dict,
            "centroid_z_scores": z_dict,
            "medoid_trajectory": medoid,
        })

    clusters.sort(key=lambda item: item["probability"], reverse=True)
    for idx, cl in enumerate(clusters):
        cl["rank"] = idx + 1

    return {
        "selected_k": best_k,
        "silhouette_score": round(best_sil, 4),
        "k_selection_diagnostics": k_diagnostics,
        "total_rollouts_assigned": int(N),
        "ranked_emergent_clusters": clusters,
    }


# =============================================================================
# GPU-VECTORIZED SALTELLI / SOBOL GLOBAL SENSITIVITY ANALYSIS (S_1 & S_T)
# =============================================================================

_PRIMES = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
    53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113,
]


def _halton_matrix(n: int, dim: int, offset: int = 20) -> np.ndarray:
    out = np.zeros((n, dim), dtype=np.float32)
    for j in range(dim):
        b = _PRIMES[j]
        for i in range(n):
            f = 1.0
            r = 0.0
            idx = i + offset
            while idx > 0:
                f /= b
                r += f * (idx % b)
                idx //= b
            out[i, j] = r
    return out


def run_gpu_sobol_sensitivity(
    horizon_quarters: int,
    marl_population: ActorCriticParams,
    posterior_particles: jnp.ndarray | None = None,
    n_base: int = 256,
    replicates: int = 8,
    seed: int = 4242,
) -> Dict:
    """
    GPU-vectorized Saltelli (S_1) & Jansen (S_T) Global Sensitivity Analysis over all 10
    structural parameters using Common Random Numbers (CRN) and the trained MARL population.
    When `posterior_particles` is provided, decomposes variance over the Stage-1 calibrated
    posterior [P02, P98] hypercube (falling back to prior bounds if omitted).
    """
    D = len(PARAM_NAMES)
    prior_lows, prior_highs, _, _ = prior_bounds_arrays()
    if posterior_particles is not None:
        post_np = np.asarray(jax.device_get(posterior_particles))
        lows = jnp.asarray(np.percentile(post_np, 2, axis=0), dtype=jnp.float32)
        highs = jnp.asarray(np.percentile(post_np, 98, axis=0), dtype=jnp.float32)
        # Guard against zero-width dimensions
        highs = jnp.maximum(highs, lows + 1e-4)
        bounds_mode = "calibrated_posterior_p02_p98"
    else:
        lows, highs = prior_lows, prior_highs
        bounds_mode = "prior_bounds"
    n_pop = jax.tree.leaves(marl_population)[0].shape[0]
    init_s = initial_state_2026_q4()

    # Quasi-random Halton base matrices A and B in [0, 1]^D
    H = _halton_matrix(n_base, 2 * D, offset=20)
    U_A = jnp.asarray(H[:, :D], dtype=jnp.float32)
    U_B = jnp.asarray(H[:, D:], dtype=jnp.float32)

    A = lows[None, :] + U_A * (highs - lows)[None, :]
    B = lows[None, :] + U_B * (highs - lows)[None, :]

    output_names = (
        "us_ai_rd",
        "ai_revenue_usd_b",
        "us_china_gap",
        "max_capex_drawdown",
        "alignment_assurance",
        "taiwan_rupture_prob",
    )

    @jax.jit
    def eval_param_batch(theta_mat: jnp.ndarray, crn_keys: jnp.ndarray) -> jnp.ndarray:
        """theta_mat: (N, 10), crn_keys: (N, replicates, 2) -> (N, 6)."""
        def eval_one_param(theta_vec, rep_keys):
            p = params_from_vector(theta_vec)

            def eval_rep(rk):
                k_m, k_scan = jax.random.split(rk)
                mi = jax.random.randint(k_m, (), 0, n_pop)
                net = jax.tree.map(lambda arr: arr[mi], marl_population)
                step_ks = jax.random.split(k_scan, horizon_quarters)

                def body(s, k):
                    k_obs, k_act, k_env = jax.random.split(k, 3)
                    obs = build_agent_observations(s, p, k_obs)
                    acts, _, _ = sample_marl_actions(net, obs, k_act, temperature=1.0)
                    ns = step_quarter(s, acts, p, k_env, soft_jumps=False)
                    return ns, None

                fs, _ = jax.lax.scan(body, init_s, step_ks)
                d = compute_diagnostics(fs, p)
                return jnp.asarray([
                    fs.cap_us_closed[CAP_AI_RD],
                    fs.ai_revenue_annual,
                    d["us_china_gap"],
                    fs.max_capex_drawdown,
                    fs.alignment_assurance,
                    fs.taiwan_ruptured,
                ], dtype=jnp.float32)

            reps = jax.vmap(eval_rep)(rep_keys)  # (R, 6)
            return jnp.mean(reps, axis=0)

        return jax.vmap(eval_one_param)(theta_mat, crn_keys)

    base_key = jax.random.PRNGKey(seed)
    crn_keys = jax.random.split(base_key, n_base * replicates).reshape((n_base, replicates, 2))

    yA = np.asarray(jax.device_get(eval_param_batch(A, crn_keys)))  # (N, 6)
    yB = np.asarray(jax.device_get(eval_param_batch(B, crn_keys)))  # (N, 6)

    yAB = np.zeros((D, n_base, len(output_names)), dtype=np.float32)
    for j in range(D):
        AB_j = A.at[:, j].set(B[:, j])
        yAB[j] = np.asarray(jax.device_get(eval_param_batch(AB_j, crn_keys)))

    sensitivity_by_output = {}
    for o_idx, o_name in enumerate(output_names):
        all_y = np.concatenate([yA[:, o_idx], yB[:, o_idx]])
        mean_y = float(all_y.mean())
        var_y = max(1e-12, float(all_y.var(ddof=1)))

        drivers = []
        for j, p_name in enumerate(PARAM_NAMES):
            ya = yA[:, o_idx]
            yb = yB[:, o_idx]
            yab = yAB[j, :, o_idx]
            s1 = float(np.clip(np.mean(yb * (yab - ya)) / var_y, 0.0, 1.0))
            st = float(np.clip(0.5 * np.mean((ya - yab) ** 2) / var_y, 0.0, 1.0))
            drivers.append({
                "parameter": p_name,
                "first_order_S1": round(s1, 4),
                "total_effect_ST": round(st, 4),
                "interaction_share": round(max(0.0, st - s1), 4),
            })
        drivers.sort(key=lambda x: x["total_effect_ST"], reverse=True)
        sensitivity_by_output[o_name] = {
            "mean": round(mean_y, 4),
            "std": round(float(np.sqrt(var_y)), 4),
            "top_drivers": drivers,
        }

    return {
        "bounds_mode": bounds_mode,
        "n_base": n_base,
        "replicates": replicates,
        "total_simulations": int(n_base * (D + 2) * replicates),
        "sensitivity_by_output": sensitivity_by_output,
    }
