"""
v5.1 Master GPU Orchestrator (Post-Red-Team Audited, Target: NVIDIA L4 24 GB VRAM).

Red-Team Fixes Applied:
- Per-worldview output directories (`v5/results/<worldview>/`) so runs never overwrite each other.
- Loads saved `posterior_particles_14d.npy` on `--stage marl/eval` instead of re-sampling external
  particles with a mismatched seed.
- Unified `EVAL_ACTION_TEMP = 1.0` across every stage.
- Computes all milestone rates strictly from `[:total_rollouts]` arrays (zero denominator mismatch).
- Runs a compact dedicated Defensive-Mixture Worldview batch (`min(8192, eval_rollouts)`) alongside
  the pure unweighted `args.worldview` sweep so `Worldview-Invariance Matrix` and `explorer_bundle.json`
  achieve `ESS >= 15–30%` across ALL 5 worldviews without contaminating primary clustering or ledger!
"""

from __future__ import annotations
import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import jax
import jax.numpy as jnp

from config import (
    ENGINE_VERSION,
    HORIZONS_V5,
    RUN_PRESETS,
    WORLDVIEW_NAMES,
    EVAL_ACTION_TEMP,
    MODEL_SWITCHES,
    MacroState,
    initial_state_2026_q4,
    params_from_vector,
)
from sfc_physics import (
    step_quarter,
    build_agent_observations,
    compute_diagnostics,
    qre_heuristic_policy,
)
from calibration import (
    run_tempered_smc_calibration,
    run_blind_temporal_backtest,
    assemble_worldview_particles,
    assemble_defensive_worldview_mixture,
    sample_q16_initial_states,
    evaluate_marl_historical_continuity,
)
from marl_selfplay import (
    ActorCriticParams,
    train_marl_population,
    sample_marl_actions,
)
from contagion_network import (
    StaticMicroGraph,
    build_static_micro_graph,
    init_micro_state,
    step_micro_contagion,
)
from mcts_and_tails import (
    run_batched_neural_mcts,
    run_all_gpu_subset_simulations,
)
from counterfactuals import run_equilibrium_do_counterfactuals
from clustering_and_sobol import (
    EVAL_FEATURE_NAMES,
    extract_eval_features,
    discover_emergent_regimes_gmm,
    run_prim_and_cart_discovery,
    run_gpu_sobol_sensitivity,
    compute_worldview_invariance_matrix,
)
from ledger_and_explorer import (
    build_prediction_ledger,
    export_prediction_ledger,
    export_explorer_bundle,
)

BASE_RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _save_marl_population(pop: ActorCriticParams, path: Path) -> None:
    np.savez(path, **{field: np.asarray(jax.device_get(getattr(pop, field))) for field in pop._fields})


def _load_marl_population(path: Path) -> ActorCriticParams:
    data = np.load(path)
    return ActorCriticParams(*[jnp.asarray(data[field], dtype=jnp.float32) for field in ActorCriticParams._fields])


def _log_device_info() -> Dict:
    devs = jax.devices()
    info = {
        "backend": jax.default_backend(),
        "devices": [str(d) for d in devs],
    }
    print(f"[{ENGINE_VERSION}] JAX backend: {info['backend']} | devices: {info['devices']}")
    return info


def run_coupled_micro_eval_sweep(
    horizon_quarters: int,
    posterior_particles: jnp.ndarray,
    marl_population: ActorCriticParams,
    micro_graph: StaticMicroGraph,
    total_rollouts: int,
    batch_size: int,
    keep_medoid_meta: int = 2048,
    record_8q_ledger: bool = False,
    seed: int = 10000,
    init_state_pool: MacroState | None = None,
    use_heuristic_agents: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[Dict], Dict, np.ndarray | None]:
    """
    Main forecast sweep. v5.4: `use_heuristic_agents=True` replaces the trained MARL policies with the
    Stage-1 QRE heuristic (ablation: does the learned strategic layer change the headline results?).
    """
    if init_state_pool is None:
        init_state_pool = jax.tree.map(lambda x: x[None, ...], initial_state_2026_q4())
    n_post = posterior_particles.shape[0]
    n_init = int(init_state_pool.quarter.shape[0])
    n_pop = jax.tree.leaves(marl_population)[0].shape[0]
    init_micro = init_micro_state(micro_graph)

    @jax.jit
    def run_chunk(chunk_key: jax.Array):
        k_p, k_s, k_m, k_r = jax.random.split(chunk_key, 4)
        p_idx = jax.random.randint(k_p, (batch_size,), 0, n_post)
        s_idx = jax.random.randint(k_s, (batch_size,), 0, n_init)
        m_idx = jax.random.randint(k_m, (batch_size,), 0, n_pop)
        thetas = posterior_particles[p_idx]
        init_macros = jax.tree.map(lambda a: a[s_idx], init_state_pool)
        r_keys = jax.random.split(k_r, batch_size)

        def sim_one(theta_vec, init_macro, mi, r_key):
            p = params_from_vector(theta_vec)
            net = jax.tree.map(lambda arr: arr[mi], marl_population)
            step_keys = jax.random.split(r_key, horizon_quarters)

            def body(carry, k):
                mac, mic = carry
                k_obs, k_act, k_mic, k_mac = jax.random.split(k, 4)
                if use_heuristic_agents:
                    actions = qre_heuristic_policy(mac, p, k_act)
                else:
                    obs = build_agent_observations(mac, p, k_obs)
                    actions, _, _ = sample_marl_actions(net, obs, k_act, temperature=EVAL_ACTION_TEMP)
                next_mic, micro_fb = step_micro_contagion(mic, micro_graph, mac, p, k_mic)
                next_mac = step_quarter(mac, actions, p, k_mac, soft_jumps=False, micro_feedback=micro_fb)
                d_n = compute_diagnostics(next_mac, p)
                snap = jnp.asarray([
                    next_mac.year,
                    d_n["us_mean"],
                    next_mac.cap_us_closed[2],
                    next_mac.gw_energized,
                    next_mac.capex_annual,
                    next_mac.ai_revenue_annual,
                    next_mac.credit_spread_bps,
                    next_mac.micro_default_rate,
                    actions[0].astype(jnp.float32),
                    actions[1].astype(jnp.float32),
                    actions[3].astype(jnp.float32),
                ], dtype=jnp.float32)
                ledger_row = jnp.asarray([
                    next_mac.capex_annual,
                    next_mac.ai_revenue_annual,
                    next_mac.gw_energized,
                    d_n["us_open_gap"],
                    next_mac.hbm_adequacy,
                    next_mac.credit_spread_bps,
                ], dtype=jnp.float32)
                return (next_mac, next_mic), (snap, ledger_row)

            (final_mac, _), (snaps, ledger_rows) = jax.lax.scan(body, (init_macro, init_micro), step_keys)
            feat = extract_eval_features(final_mac, p)
            annual_snaps = snaps[3::4]
            d_f = compute_diagnostics(final_mac, p)
            flags = jnp.asarray([
                (final_mac.rsi_activated > 0.5).astype(jnp.float32),
                (final_mac.broad_agi_activated > 0.5).astype(jnp.float32),
                (d_f["cognitive_agi_score"] >= 4.65).astype(jnp.float32),
                (final_mac.capex_bust_count > 0.5).astype(jnp.float32),
                (final_mac.catastrophic_failure > 0.5).astype(jnp.float32),
                (final_mac.max_refinancing_cliff >= 0.50).astype(jnp.float32),
                d_f["cognitive_agi_score"],
                final_mac.org_embodiment_readiness,
            ], dtype=jnp.float32)
            return theta_vec, feat, annual_snaps, ledger_rows[:8], flags

        return jax.vmap(sim_one)(thetas, init_macros, m_idx, r_keys)

    num_chunks = max(1, (total_rollouts + batch_size - 1) // batch_size)
    all_params_list = []
    all_feats_list = []
    all_flags_list = []
    ledger_8q_list = []
    medoid_meta: List[Dict] = []

    base_key = jax.random.PRNGKey(seed)
    for c_idx in range(num_chunks):
        ck = jax.random.fold_in(base_key, c_idx)
        th_c, feats_c, snaps_c, led_c, flags_c = run_chunk(ck)
        all_params_list.append(np.asarray(jax.device_get(th_c)))
        all_feats_list.append(np.asarray(jax.device_get(feats_c)))
        all_flags_list.append(np.asarray(jax.device_get(flags_c)))
        if record_8q_ledger:
            ledger_8q_list.append(np.asarray(jax.device_get(led_c)))

        if len(medoid_meta) < keep_medoid_meta:
            snaps_np = np.asarray(jax.device_get(snaps_c))
            take = min(snaps_np.shape[0], keep_medoid_meta - len(medoid_meta))
            for i in range(take):
                rows = []
                for row in snaps_np[i]:
                    rows.append({
                        "year": int(row[0]),
                        "us_mean_cap": round(float(row[1]), 2),
                        "us_ai_rd": round(float(row[2]), 2),
                        "gw_energized": round(float(row[3]), 1),
                        "capex_usd_b": round(float(row[4]), 0),
                        "revenue_usd_b": round(float(row[5]), 0),
                        "spread_bps": round(float(row[6]), 0),
                        "micro_default_pct": round(float(row[7]) * 100.0, 2),
                        "actions_us_fin_cn": [int(row[8]), int(row[9]), int(row[10])],
                    })
                medoid_meta.append({"annual_path": rows})

    # Truncate ALL arrays identically to `[:total_rollouts]` -> zero denominator mismatch!
    all_params = np.concatenate(all_params_list, axis=0)[:total_rollouts]
    all_features = np.concatenate(all_feats_list, axis=0)[:total_rollouts]
    all_flags = np.concatenate(all_flags_list, axis=0)[:total_rollouts]
    ledger_8q = np.concatenate(ledger_8q_list, axis=0)[:total_rollouts] if record_8q_ledger else None

    idx = {name: i for i, name in enumerate(EVAL_FEATURE_NAMES)}
    gw_col = all_features[:, idx["gw_energized"]]
    gini_col = all_features[:, idx["micro_gini_labor_stress"]]
    rd_col = all_features[:, idx["us_ai_rd"]]
    cog_col = all_flags[:, 6]
    ready_col = all_flags[:, 7]
    rsi_rate = float(all_flags[:, 0].mean()) * 100.0
    agi_rate = float(all_flags[:, 1].mean()) * 100.0
    cog_rate = float(all_flags[:, 2].mean()) * 100.0

    # C1 Threshold-Sensitivity Bands (+/-15% around model-scale milestone cutoffs!)
    thresh_sens = {
        "rsi_cutoff_4p4_pm15pct": [
            round(float((rd_col >= 4.4 * 1.15).mean()) * 100.0, 2),
            round(float((rd_col >= 4.4).mean()) * 100.0, 2),
            round(float((rd_col >= 4.4 * 0.85).mean()) * 100.0, 2),
        ],
        "broad_agi_cutoff_pm15pct": [
            round(float(((cog_col >= 4.65 * 1.15) & (ready_col >= 0.48 * 1.15)).mean()) * 100.0, 2),
            round(float(((cog_col >= 4.65) & (ready_col >= 0.48)).mean()) * 100.0, 2),
            round(float(((cog_col >= 4.65 * 0.85) & (ready_col >= 0.48 * 0.85)).mean()) * 100.0, 2),
        ],
    }

    summary = {
        "total_rollouts": int(all_features.shape[0]),
        "rsi_activated_pct": round(rsi_rate, 2),
        "cognitive_agi_pct": round(cog_rate, 2),
        "broad_agi_deployed_pct": round(agi_rate, 2),
        "agi_deployment_lag_gap_pct": round(max(0.0, cog_rate - agi_rate), 2),
        "threshold_sensitivity_bands_pct": thresh_sens,
        "capex_bust_any_pct": round(float(all_flags[:, 3].mean()) * 100.0, 2),
        "severe_drawdown_35pct": round(float((all_features[:, idx["max_capex_drawdown"]] >= 0.35).mean()) * 100.0, 2),
        "refinancing_cliff_ever_active_pct": round(float(all_flags[:, 5].mean()) * 100.0, 2),
        "taiwan_ruptured_pct": round(float((all_features[:, idx["taiwan_ruptured"]] >= 0.5).mean()) * 100.0, 2),
        "treaty_meaningful_pct": round(float((all_features[:, idx["treaty_strength"]] >= 0.45).mean()) * 100.0, 2),
        "gw_p10_p50_p90": [round(float(np.percentile(gw_col, q)), 1) for q in (10, 50, 90)],
        "gw_p90_minus_p10": round(float(np.percentile(gw_col, 90) - np.percentile(gw_col, 10)), 1),
        "k_gini_p10_p50_p90": [round(float(np.percentile(gini_col, q)), 3) for q in (10, 50, 90)],
        "catastrophic_direct_pct": round(float(all_flags[:, 4].mean()) * 100.0, 3),
        "mean_micro_default_pct": round(float(all_features[:, idx["micro_default_rate"]].mean()) * 100.0, 2),
        "mean_micro_gini_stress": round(float(gini_col.mean()), 3),
    }
    return all_params, all_features, medoid_meta, summary, ledger_8q


def _rare_event_crosscheck(tails_res: Dict, eval_ms: Dict, n_direct: int) -> Dict:
    """
    v5.4: compare subset-simulation tail estimates with the direct Monte Carlo rate from the main sweep
    for events both measure. Caveat: the main sweep couples the 20k micro-contagion network and starts
    from the sampled Q4-2026 state pool, while subset simulation uses the fixed anchor state without
    micro coupling, so small systematic gaps are expected; large ones point to estimator problems.
    """
    pairs = {
        "catastrophic_alignment_or_bio": "catastrophic_direct_pct",
        "taiwan_kinetic_rupture": "taiwan_ruptured_pct",
    }
    out = {}
    for tail_name, ms_key in pairs.items():
        if tail_name not in tails_res or ms_key not in eval_ms:
            continue
        p_dir = float(eval_ms[ms_key]) / 100.0
        se_dir = float(np.sqrt(max(p_dir * (1.0 - p_dir), 1.0 / n_direct) / n_direct))
        p_sus = float(tails_res[tail_name]["probability"])
        lo, hi = (x / 100.0 for x in tails_res[tail_name]["ci95_pct"])
        se_sus = max(1e-12, (hi - lo) / (2.0 * 1.96))
        z = (p_sus - p_dir) / float(np.sqrt(se_dir ** 2 + se_sus ** 2))
        out[tail_name] = {
            "subset_sim_pct": round(p_sus * 100.0, 4),
            "direct_mc_pct": round(p_dir * 100.0, 4),
            "direct_ci95_pct": [round(max(0.0, p_dir - 1.96 * se_dir) * 100.0, 4), round(min(1.0, p_dir + 1.96 * se_dir) * 100.0, 4)],
            "z": round(z, 2),
            "status": "AGREE" if abs(z) <= 2.0 else "DISAGREE",
        }
    return out


def write_v5_markdown_report(report: Dict, out_path: Path) -> None:
    md = [
        f"# AI Race `{report['model_version']}` GPU Sweep — Prior-Conditioned Scenario & Policy Report\n",
        f"**Preset:** `{report['preset']}` | **Worldview:** `{report['worldview']}` | "
        f"**Backend:** `{report['device_info']['backend']}` | **Wall Time:** `{report['elapsed_seconds']}s`\n\n",
        "> **Epistemic Scope Disclosure:** Six historical parameters are fitted via quarterly SMC against "
        "`v5/data/historical_2022_2026.csv`; the remaining eight long-horizon parameters (`paradigm_ceiling`, "
        "`rlvr_to_rd_generalization`, `taiwan_base_hazard`, etc.) are **unfitted external priors**. "
        "Accordingly, 10-year RSI, Broad AGI, and Catastrophe rates are **prior-conditioned scenario projections** "
        "(with `+/-15%` cutoff sensitivity bands reported below), Stage 1B is an **in-model parameter sensitivity check** "
        "(not untouched out-of-sample), Stage 2 checks **approximate IPPO best-response stability** (not guaranteed Nash equilibrium), "
        "and Stage 3B is a **2-Stage Paired-CRN Strategic Fork Tree** (not Monte Carlo Tree Search).\n",
    ]
    abl = report.get("ablation") or {}
    if abl.get("disabled_switches") or abl.get("heuristic_agents"):
        md.append(
            f"\n> **Ablation run:** disabled switches = `{abl.get('disabled_switches') or []}`, "
            f"heuristic agents = `{abl.get('heuristic_agents', False)}`, policies = `{abl.get('policy_source', 'n/a')}`. "
            "Compare against the full-model run with `scripts/compare_ablations.py`.\n"
        )

    cal = report["stage1_calibration"]
    md.append("\n---\n\n## Stage 1A: Quarterly Time-Series Bayesian Calibration (Multi-Chain SMC)\n")
    md.append(
        f"- **Particles:** {cal['n_particles_total']} ({cal['n_chains']} chains) | **Max Split-R_hat:** `{cal['max_split_rhat']}` | "
        f"**PPC 90% CI:** `{cal['ppc_targets_within_90pct']}` | **Shrunk Historical Params (<0.85):** `{cal['shrunk_smc_params_lt_085']}`\n"
    )
    md.append("| Parameter | Group | Prior Mean | Post Mean | Eff WV Mean | Std Shrink | KL (nats) | Split-Rhat | 90% CI |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n")
    for pname, ps in cal["posterior_summary"].items():
        rh = ps["split_rhat"] if ps["split_rhat"] is not None else "—"
        md.append(
            f"| `{pname}` | {ps['group']} | {ps['prior_mean']} | **{ps['post_mean']}** | {ps['effective_worldview_mean']} | "
            f"{ps['std_shrinkage_ratio']} | {ps['kl_divergence_nats']} | {rh} | [{ps['ci90'][0]}, {ps['ci90'][1]}] |\n"
        )

    bt = report.get("stage1_blind_backtest")
    if bt:
        md.append("\n## Stage 1B: In-Model Parameter Sensitivity Check (Train 2022–2024 → Score 2025–2026)\n")
        md.append(
            f"- **90% Coverage:** `{bt['overall_holdout_90pct_coverage'] * 100:.1f}%` | "
            f"**Mean CRPS Skill vs OLS Drift:** `{bt['mean_crps_skill_vs_naive_drift']:+.3f}` | "
            f"**Series Beating OLS:** `{bt['beats_naive_on_crps_series_count']}`\n"
        )
        md.append("| Series | Q4 2026 Actual | Holdout Median | Holdout 90% CI | Cov | CRPS Skill |\n|---|---:|---:|---:|---:|---:|\n")
        for sk, sv in bt["series_backtest_scores"].items():
            md.append(
                f"| `{sk}` | {sv['q16_actual']} | {sv['q16_blind_median']} | "
                f"[{sv['q16_blind_ci90'][0]}, {sv['q16_blind_ci90'][1]}] | {sv['holdout_90pct_coverage']*100:.0f}% | {sv['crps_skill_vs_naive']:+.3f} |\n"
            )

    md.append("\n---\n\n## Stage 2: 7-Agent IPPO Self-Play & Approximate Best-Response Stability Check\n")
    for log in report["stage2_marl_logs"]:
        nc = log.get("nashconv_guard") or {}
        md.append(
            f"- Seed `{log['seed']}` (`{log['archetype']}`): entropy=`{log['final_entropy']}`, "
            f"KL=`{log['final_approx_kl']}`, BR-Gain=`{nc.get('nashconv_total', 'N/A')}` "
            f"(`{nc.get('mean_std_normalized_exploitability', 'N/A')}σ` shift-invariant / "
            f"`{nc.get('normalized_exploitability_pct', 'N/A')}%` norm, gate=`{nc.get('gate_status', 'N/A')}`)\n"
        )
    hc = report.get("stage2_marl_historical_continuity")
    if hc:
        md.append(
            f"- **Stage 1→2 Policy Continuity Diagnostic (MARL rolled on 2022–2026):** "
            f"`{hc['targets_within_marl_90pct']}` Q4 2026 targets inside MARL 90% band "
            f"(capex P50=`${hc['series']['q16_capex']['marl_q16_median']}B`, rev P50=`${hc['series']['q16_rev']['marl_q16_median']}B`, "
            f"GW P50=`{hc['series']['q16_gw']['marl_q16_median']}`)\n"
        )
        gate = hc.get("gate")
        if gate:
            md.append(
                f"- **Continuity gate:** `{gate['status']}` (needs >= {gate['min_targets_in_band']}/7 targets in band and "
                f"|log(median/target)| <= {gate['max_abs_log_ratio_capex_rev']} for capex & revenue; "
                f"observed log-ratios: `{hc.get('median_log_ratios')}`). "
                "If INCONSISTENT, forecasts reflect agent behaviour that does not reproduce 2023-2026.\n"
            )

    for hkey in ("3yr", "5yr", "10yr"):
        h = report["horizons"].get(hkey)
        if not h:
            continue
        md.append(f"\n---\n\n## {h['config']['label']}\n")
        ms = h["eval_milestones"]
        ts = ms.get("threshold_sensitivity_bands_pct", {})
        md.append(
            f"- **Rollouts (20k Micro-Coupled):** {ms['total_rollouts']:,} | **RSI:** {ms['rsi_activated_pct']}% "
            f"(±15% cutoff band: `{ts.get('rsi_cutoff_4p4_pm15pct', 'N/A')}%`) | "
            f"**Cognitive AGI:** {ms['cognitive_agi_pct']}% | **Broad AGI Deployed:** {ms['broad_agi_deployed_pct']}% "
            f"(±15% band: `{ts.get('broad_agi_cutoff_pm15pct', 'N/A')}%`, Lag Gap: {ms['agi_deployment_lag_gap_pct']}%) | "
            f"**Taiwan Rupture:** {ms['taiwan_ruptured_pct']}%\n"
        )
        md.append(
            f"- **Energized GW (P10/P50/P90):** `{ms['gw_p10_p50_p90']}` (Spread: `{ms['gw_p90_minus_p10']} GW`) | "
            f"**K-Gini (P10/P50/P90):** `{ms['k_gini_p10_p50_p90']}` | **Rollover Cliff Ever Active:** `{ms['refinancing_cliff_ever_active_pct']}%` | "
            f"**Catastrophic Direct:** `{ms['catastrophic_direct_pct']}%`\n"
        )

        cl = h["emergent_clustering"]
        md.append(
            f"\n### BIC-GMM Regime Discovery (K={cl['selected_k']}, BIC={cl['best_bic']} | "
            f"Discrete Attractors: {cl['discrete_attractor_share_pct']}% vs Continuous Bulk: {cl['continuous_bulk_share_pct']}%)\n"
        )
        md.append("| Rank | Manifold | Emergent Descriptor | Prob (%) | AI R&D | Rev ($B) | GW | Max DD% | Def% | K-Gini | US-CN Gap |\n|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for c in cl["ranked_emergent_clusters"]:
            p = c["centroid_physical"]
            md.append(
                f"| {c['rank']} | `{c['manifold_type']}` | **{c['emergent_descriptor']}** (`{c['cluster_id']}`) | **{c['probability_pct']:.2f}%** | "
                f"{p['us_ai_rd']} | ${p['ai_revenue_usd_b']}B | {p['gw_energized']} | "
                f"{p['max_capex_drawdown']*100:.1f}% | {p['micro_default_rate']*100:.1f}% | {p['micro_gini_labor_stress']} | {p['us_vs_china_gap']} |\n"
            )

        md.append("\n### PRIM & CART Actionable Scenario Boxes (Absolute Structural Definitions)\n")
        for rname, rbox in h["prim_cart_rules"].items():
            pb = rbox["prim_box"]
            md.append(f"- **`{rname}`** (base={pb['base_rate_pct']}%): {pb['rule_summary']}\n")

        cf = h.get("do_counterfactuals")
        if cf:
            md.append("\n### Matched-Control `do()` Policy Counterfactuals (Seed-Clustered 90% CIs & Placebo Flag)\n")
            md.append("| Intervention | US-CN Gap ATE [90% CI] | Taiwan ATE | RSI ATE | Alignment ATE | Catastrophe ATE | Revenue ($B) ATE |\n|---|---:|---:|---:|---:|---:|---:|\n")
            for _, idata in cf["interventions"].items():
                am = idata["ate_by_metric"]
                g, tw, rs, al, ct, rv = (
                    am["us_china_gap"], am["taiwan_ruptured"], am["rsi_activated"],
                    am["alignment_assurance"], am["catastrophic_failure"], am["ai_revenue_usd_b"]
                )
                al_tag = "" if al.get("exceeds_placebo_drift", True) else " (noise)"
                ct_tag = "" if ct.get("exceeds_placebo_drift", True) else " (noise)"
                md.append(
                    f"| **{idata['label']}** | {g['equilibrium_ate']:+.3f} [{g['ci90'][0]:+.3f}, {g['ci90'][1]:+.3f}] | "
                    f"{tw['equilibrium_ate']*100:+.2f}% | {rs['equilibrium_ate']*100:+.2f}% | "
                    f"{al['equilibrium_ate']:+.3f}{al_tag} | {ct['equilibrium_ate']*100:+.2f}%{ct_tag} | ${rv['equilibrium_ate']:+.1f}B |\n"
                )

        wv = h.get("worldview_invariance")
        if wv:
            inv_metrics = [k for k, v in wv["invariance_classification"].items() if v["status"] == "worldview_invariant"]
            sens_metrics = [k for k, v in wv["invariance_classification"].items() if v["status"] == "prior_sensitive"]
            ess_str = ", ".join(f"`{k}`={v['ess_ratio_pct']}%" for k, v in wv["worldviews"].items())
            md.append("\n### Worldview-Invariance Summary (Exact External-Prior Defensive-Mixture IS, Fixed Policies)\n")
            md.append(f"- **ESS Ratio by Worldview:** {ess_str}\n")
            md.append(f"- **Worldview-Invariant (rel spread <= 0.25):** {', '.join(f'`{m}`' for m in inv_metrics) or 'None'}\n")
            md.append(f"- **Prior-Sensitive (rel spread > 0.25):** {', '.join(f'`{m}`' for m in sens_metrics) or 'None'}\n")

        md.append("\n### Au & Beck Rare-Event Tails (Log-Normal 95% CIs)\n")
        md.append("| Tail Event | Prob (%) | 95% CI (%) | Levels |\n|---|---:|---:|---:|\n")
        for tname, tres in h["rare_event_tails"].items():
            md.append(f"| `{tname}` | **{tres['probability_pct']:.3f}%** | [{tres['ci95_pct'][0]:.3f}, {tres['ci95_pct'][1]:.3f}] | {tres['levels_used']} |\n")
        xc = h.get("rare_event_crosscheck")
        if xc:
            md.append("\n**Subset simulation vs direct Monte Carlo cross-check** (direct = main sweep, which includes micro-contagion coupling; subset simulation does not):\n\n")
            md.append("| Event | Subset sim (%) | Direct MC (%) [95% CI] | z | Status |\n|---|---:|---:|---:|---|\n")
            for ename, e in xc.items():
                md.append(
                    f"| `{ename}` | {e['subset_sim_pct']:.3f} | {e['direct_mc_pct']:.3f} [{e['direct_ci95_pct'][0]:.3f}, {e['direct_ci95_pct'][1]:.3f}] | "
                    f"{e['z']} | {e['status']} |\n"
                )

        md.append("\n### Sobol Global Sensitivity (Total Effect S_T with Bootstrap 95% CIs & Parameter Variance Share)\n")
        for oname, sdata in h["sobol_sensitivity"]["sensitivity_by_output"].items():
            p_share = sdata.get("param_variance_share_pct", "N/A")
            if sdata.get("near_zero_variance") or not sdata.get("top_drivers"):
                md.append(f"- **{oname}** (mean={sdata['mean']}, std={sdata['std']}, param_var_share={p_share}%): N/A (near-zero variance)\n")
            else:
                top3 = ", ".join(
                    f"`{d['parameter']}` (S_T={d['total_effect_ST']} [{d['st_ci95'][0]}, {d['st_ci95'][1]}])"
                    for d in sdata["top_drivers"][:3]
                )
                md.append(f"- **{oname}** (mean={sdata['mean']}, std={sdata['std']}, param_var_share={p_share}%): {top3}\n")

    out_path.write_text("".join(md), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=f"AI Race {ENGINE_VERSION} GPU scenario simulation engine")
    parser.add_argument("--preset", choices=("smoke", "fast", "full"), default="full")
    parser.add_argument("--worldview", choices=WORLDVIEW_NAMES, default="empirical_baseline")
    parser.add_argument("--stage", choices=("all", "calibrate", "backtest", "marl", "eval"), default="all")
    parser.add_argument("--skip-backtest", action="store_true")
    parser.add_argument("--skip-counterfactuals", action="store_true")
    parser.add_argument("--seed", type=int, default=202611)
    parser.add_argument(
        "--ablate", default="",
        help=f"Comma-separated MODEL_SWITCHES to disable for an ablation run: {sorted(MODEL_SWITCHES)}",
    )
    parser.add_argument(
        "--heuristic-agents", action="store_true",
        help="Ablation: replace trained MARL policies with the Stage-1 QRE heuristic in the main forecast sweep.",
    )
    args = parser.parse_args()

    # v5.4 ablation switches must be applied BEFORE any jitted function is traced.
    disabled = [x.strip() for x in args.ablate.split(",") if x.strip()]
    for name in disabled:
        if name not in MODEL_SWITCHES:
            raise SystemExit(f"Unknown --ablate switch '{name}'. Valid: {sorted(MODEL_SWITCHES)}")
        MODEL_SWITCHES[name] = False
    is_ablation = bool(disabled) or args.heuristic_agents

    cfg = RUN_PRESETS[args.preset]
    # Per-worldview namespaced results directory prevents runs from overwriting each other.
    # Ablation runs get their own directory and reuse the base run's cached Stage 1/2 outputs.
    base_results_dir = BASE_RESULTS_DIR / args.worldview
    suffix = ""
    if is_ablation:
        tags = [f"no-{d}" for d in sorted(disabled)] + (["heuristic-agents"] if args.heuristic_agents else [])
        suffix = "__ablate_" + "_".join(tags)
    results_dir = BASE_RESULTS_DIR / f"{args.worldview}{suffix}"
    results_dir.mkdir(parents=True, exist_ok=True)
    BASE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    dev_info = _log_device_info()

    backtest_path = BASE_RESULTS_DIR / "backtest_diagnostics.json"
    backtest_diag = None
    if args.stage == "backtest":
        tb = time.time()
        print("\n[Stage 1B] Running Parameter-Only Temporal Holdout (Train 2022–2024 -> Score 2025–2026)...")
        backtest_diag = run_blind_temporal_backtest(
            key=jax.random.PRNGKey(args.seed + 77),
            n_particles=max(512, cfg["smc_particles"] // 2),
            max_smc_steps=cfg["smc_max_steps"],
        )
        backtest_path.write_text(json.dumps(backtest_diag, indent=2), encoding="utf-8")
        print(
            f"[Stage 1B] Done in {time.time() - tb:.1f}s | Holdout 90% cov: "
            f"{backtest_diag['overall_holdout_90pct_coverage']*100:.1f}% | CRPS skill: {backtest_diag['mean_crps_skill_vs_naive_drift']:+.3f}"
        )
        return

    smc6_path = BASE_RESULTS_DIR / "smc_particles_6d.npy"
    post14_path = results_dir / "posterior_particles_14d.npy"
    cal_diag_path = results_dir / "calibration_diagnostics.json"

    if args.stage in ("all", "calibrate"):
        t1 = time.time()
        print(
            f"\n[Stage 1A] Running Quarterly Time-Series SMC ({cfg['smc_particles']} particles x "
            f"{cfg['smc_chains']} chains, 6 identifiable params, worldview={args.worldview})..."
        )
        cal_res = run_tempered_smc_calibration(
            key=jax.random.PRNGKey(args.seed),
            n_particles=cfg["smc_particles"],
            n_chains=cfg["smc_chains"],
            max_smc_steps=cfg["smc_max_steps"],
            map_steps=cfg["map_steps"],
            worldview=args.worldview,
        )
        smc_particles_6d = cal_res["smc_particles_6d"]
        posterior_particles = cal_res["posterior_particles"]
        cal_diag = cal_res["diagnostics"]
        np.save(smc6_path, np.asarray(jax.device_get(smc_particles_6d)))
        np.save(post14_path, np.asarray(jax.device_get(posterior_particles)))
        cal_diag_path.write_text(json.dumps(cal_diag, indent=2), encoding="utf-8")
        print(
            f"[Stage 1A] Done in {time.time() - t1:.1f}s | PPC 90%: {cal_diag['ppc_targets_within_90pct']} | "
            f"Max R_hat: {cal_diag['max_split_rhat']} | Shrunk: {cal_diag['shrunk_smc_params_lt_085']}"
        )

        if not args.skip_backtest:
            tb = time.time()
            print("[Stage 1B] Running Parameter-Only Temporal Holdout (2022–2024 -> 2025–2026)...")
            backtest_diag = run_blind_temporal_backtest(
                key=jax.random.PRNGKey(args.seed + 77),
                n_particles=max(512, cfg["smc_particles"] // 2),
                max_smc_steps=cfg["smc_max_steps"],
            )
            backtest_path.write_text(json.dumps(backtest_diag, indent=2), encoding="utf-8")
            print(
                f"[Stage 1B] Done in {time.time() - tb:.1f}s | Holdout 90% cov: "
                f"{backtest_diag['overall_holdout_90pct_coverage']*100:.1f}% | CRPS skill: {backtest_diag['mean_crps_skill_vs_naive_drift']:+.3f}"
            )
        if args.stage == "calibrate":
            return
    else:
        if is_ablation:
            # Reuse the base (full-model) run's Stage 1 outputs; the ablation switches only act post-2026.
            # v5.7 fix: ALWAYS overwrite from the current base run. Copying only when missing let stale
            # files from an older model version (different parameter count) be silently reused.
            for fname in ("posterior_particles_14d.npy", "calibration_diagnostics.json"):
                src = base_results_dir / fname
                if not src.exists():
                    raise SystemExit(f"Ablation needs the base run's {fname} in {base_results_dir}; run the full model first.")
                (results_dir / fname).write_bytes(src.read_bytes())
        smc_particles_6d = jnp.asarray(np.load(smc6_path), dtype=jnp.float32)
        if post14_path.exists():
            posterior_particles = jnp.asarray(np.load(post14_path), dtype=jnp.float32)
        else:
            posterior_particles = assemble_worldview_particles(
                smc_particles_6d, worldview=args.worldview, key=jax.random.PRNGKey(args.seed + 19)
            )
            np.save(post14_path, np.asarray(jax.device_get(posterior_particles)))
        cal_diag = json.loads(cal_diag_path.read_text(encoding="utf-8"))
        if backtest_path.exists():
            backtest_diag = json.loads(backtest_path.read_text(encoding="utf-8"))
        print(f"[Stage 1] Loaded cached particles for worldview '{args.worldview}' from {results_dir}")

    smc6_np = np.asarray(jax.device_get(smc_particles_6d), dtype=np.float64)
    smc_mu_np = np.mean(smc6_np, axis=0)
    smc_sd_np = np.maximum(1e-4, np.std(smc6_np, axis=0))

    # H1: Propagate Stage-1 calibrated Q4 2026 state dispersion into Stage 2 & Stage 3!
    q16_init_states = sample_q16_initial_states(
        smc_particles_6d, key=jax.random.PRNGKey(args.seed + 313), n_states=512
    )

    marl_path = results_dir / "marl_population.npz"
    marl_logs_path = results_dir / "marl_logs.json"
    if args.stage in ("all", "marl"):
        t2 = time.time()
        print(
            f"\n[Stage 2] Training {cfg['marl_seeds']} IPPO seeds "
            f"({cfg['marl_num_envs']} envs x {cfg['marl_updates']} updates) + Best-Response Stability Check..."
        )
        marl_pop, marl_logs = train_marl_population(
            posterior_particles=posterior_particles,
            num_seeds=cfg["marl_seeds"],
            horizon_quarters=40,
            num_envs=cfg["marl_num_envs"],
            num_updates=cfg["marl_updates"],
            nashconv_br_updates=cfg["nashconv_br_updates"],
            nashconv_num_envs=cfg["nashconv_num_envs"],
            base_seed=args.seed + 1000,
            init_state_pool=q16_init_states,
            seeds_per_archetype=cfg.get("marl_seeds_per_archetype", 1),
        )
        _save_marl_population(marl_pop, marl_path)
        marl_logs_path.write_text(json.dumps(marl_logs, indent=2), encoding="utf-8")
        print(f"[Stage 2] Done in {time.time() - t2:.1f}s | Saved checkpoint to {marl_path}")
        if args.stage == "marl":
            return
    else:
        policy_src = marl_path
        if is_ablation:  # v5.7 fix: always use the current full-model policies, never a stale local copy
            # Fixed-policy ablation: reuse policies trained on the full model (documented in the report).
            policy_src = base_results_dir / "marl_population.npz"
            marl_logs_path = base_results_dir / "marl_logs.json"
        marl_pop = _load_marl_population(policy_src)
        marl_logs = json.loads(marl_logs_path.read_text(encoding="utf-8"))
        print(f"[Stage 2] Loaded cached MARL population from {policy_src}")

    # H1 Diagnostic: Check MARL policy continuity on 2022–2026 historical window
    marl_hist_cont = evaluate_marl_historical_continuity(
        marl_pop, posterior_particles, key=jax.random.PRNGKey(args.seed + 414), n_rollouts=512
    )
    print(
        f"[Stage 2B] MARL 2022–2026 policy continuity: {marl_hist_cont['targets_within_marl_90pct']} Q4 2026 targets in 90% band | "
        f"gate={marl_hist_cont['gate']['status']} | log-ratios={marl_hist_cont['median_log_ratios']}"
    )

    print(f"\n[Stage 3] Building {cfg['contagion_nodes']:,}-node heterogeneous micro-contagion graph on GPU...")
    micro_graph = build_static_micro_graph(jax.random.PRNGKey(args.seed + 555), total_nodes=cfg["contagion_nodes"])

    # Dedicated Defensive-Mixture particle pool for unbiased high-ESS Worldview Invariance & Browser Explorer!
    mix_particles_14d, mix_weights = assemble_defensive_worldview_mixture(
        smc_particles_6d, base_worldview=args.worldview, key=jax.random.PRNGKey(args.seed + 888), base_weight=0.60
    )
    mix_eval_n = min(8192, cfg["eval_rollouts"])

    full_report: Dict = {
        "model_version": ENGINE_VERSION,
        "preset": args.preset,
        "worldview": args.worldview,
        "preset_config": cfg,
        "device_info": dev_info,
        "stage1_calibration": cal_diag,
        "stage1_blind_backtest": backtest_diag,
        "stage2_marl_logs": marl_logs,
        "stage2_marl_historical_continuity": marl_hist_cont,
        "ablation": {
            "disabled_switches": disabled,
            "heuristic_agents": bool(args.heuristic_agents),
            "model_switches": dict(MODEL_SWITCHES),
            "policy_source": (
                "trained in this run" if args.stage in ("all", "marl")
                else ("full-model policies (fixed-policy ablation)" if is_ablation and not marl_path.exists() else "cached")
            ),
        },
        "horizons": {},
    }

    horizon_mix_samples_for_explorer: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    ledger_8q_data = None

    for h_idx, h_key in enumerate(("3yr", "5yr", "10yr")):
        h_cfg = HORIZONS_V5[h_key]
        th = time.time()
        print(f"\n--- Evaluating {h_cfg['label']} ({h_cfg['quarters']} quarters) ---")

        # 3A-1: Pure unweighted rollout sweep from active `args.worldview` (with Stage-1 Q4 2026 initial-state pool!)
        all_params, all_feats, medoid_meta, eval_ms, led_8q = run_coupled_micro_eval_sweep(
            horizon_quarters=h_cfg["quarters"],
            posterior_particles=posterior_particles,
            marl_population=marl_pop,
            micro_graph=micro_graph,
            total_rollouts=cfg["eval_rollouts"],
            batch_size=cfg["eval_batch_size"],
            keep_medoid_meta=min(2048, cfg["eval_rollouts"]),
            record_8q_ledger=(h_key == "3yr"),
            seed=args.seed + 20000 + h_idx * 1000,
            init_state_pool=q16_init_states,
            use_heuristic_agents=args.heuristic_agents,
        )
        if led_8q is not None:
            ledger_8q_data = led_8q

        # 3A-2: Dedicated Defensive-Mixture rollout batch for exact high-ESS Worldview Invariance & Browser Explorer!
        mix_params, mix_feats, _, _, _ = run_coupled_micro_eval_sweep(
            horizon_quarters=h_cfg["quarters"],
            posterior_particles=mix_particles_14d,
            marl_population=marl_pop,
            micro_graph=micro_graph,
            total_rollouts=mix_eval_n,
            batch_size=cfg["eval_batch_size"],
            keep_medoid_meta=0,
            record_8q_ledger=False,
            seed=args.seed + 25000 + h_idx * 1000,
            init_state_pool=q16_init_states,
        )
        horizon_mix_samples_for_explorer[h_key] = (mix_params, mix_feats)

        clustering = discover_emergent_regimes_gmm(
            all_features=all_feats,
            sample_medoid_meta=medoid_meta,
            k_min=3,
            k_max=9,
            seed=args.seed + 30000 + h_idx,
        )
        prim_cart = run_prim_and_cart_discovery(
            all_params=all_params, all_features=all_feats, horizon_quarters=h_cfg["quarters"]
        )
        wv_inv = compute_worldview_invariance_matrix(
            mixture_params=mix_params,
            mixture_features=mix_feats,
            smc_posterior_mu=smc_mu_np,
            smc_posterior_sd=smc_sd_np,
            mixture_weights=mix_weights,
            base_worldview=args.worldview,
        )

        fork_tree_res = run_batched_neural_mcts(
            horizon_quarters=h_cfg["quarters"],
            posterior_particles=posterior_particles,
            marl_population=marl_pop,
            rollouts_per_fork=cfg["mcts_rollouts_per_fork"],
            key=jax.random.PRNGKey(args.seed + 40000 + h_idx),
            init_state_pool=q16_init_states,
        )

        tails_res = run_all_gpu_subset_simulations(
            horizon_quarters=h_cfg["quarters"],
            posterior_particles=posterior_particles,
            marl_population=marl_pop,
            n_per_level=cfg["subset_n_per_level"],
            base_key=jax.random.PRNGKey(args.seed + 50000 + h_idx * 100),
            init_state_pool=q16_init_states,
        )
        rare_xcheck = _rare_event_crosscheck(tails_res, eval_ms, cfg["eval_rollouts"])

        sobol_res = run_gpu_sobol_sensitivity(
            horizon_quarters=h_cfg["quarters"],
            marl_population=marl_pop,
            posterior_particles=posterior_particles,
            n_base=cfg["sobol_n_base"],
            replicates=cfg["sobol_replicates"],
            n_bootstraps=cfg["sobol_bootstraps"],
            seed=args.seed + 60000 + h_idx,
            init_state_pool=q16_init_states,
        )

        cf_res = None
        if not args.skip_counterfactuals:
            cf_res = run_equilibrium_do_counterfactuals(
                horizon_quarters=h_cfg["quarters"],
                posterior_particles=posterior_particles,
                base_population=marl_pop,
                finetune_updates=cfg["cf_finetune_updates"],
                finetune_num_envs=min(512, cfg["marl_num_envs"]),
                eval_rollouts=cfg["cf_eval_rollouts"],
                seed=args.seed + 70000 + h_idx * 100,
                init_state_pool=q16_init_states,
                n_archetypes=cfg["marl_seeds"],
            )

        full_report["horizons"][h_key] = {
            "config": h_cfg,
            "eval_milestones": eval_ms,
            "emergent_clustering": clustering,
            "prim_cart_rules": prim_cart,
            "worldview_invariance": wv_inv,
            "strategic_fork_tree": fork_tree_res,
            "rare_event_tails": tails_res,
            "rare_event_crosscheck": rare_xcheck,
            "sobol_sensitivity": sobol_res,
            "do_counterfactuals": cf_res,
        }

        csv_lines = [
            "rank,cluster_id,manifold_type,emergent_descriptor,probability_pct,rollout_count,us_ai_rd,ai_revenue_usd_b,gw_energized,max_capex_drawdown,micro_default_rate,micro_gini_labor_stress,us_vs_china_gap,taiwan_ruptured,broad_agi_activated"
        ]
        for c in clustering["ranked_emergent_clusters"]:
            p = c["centroid_physical"]
            csv_lines.append(
                f"{c['rank']},{c['cluster_id']},{c['manifold_type']},\"{c['emergent_descriptor']}\",{c['probability_pct']},"
                f"{c['rollout_count']},{p['us_ai_rd']},{p['ai_revenue_usd_b']},{p['gw_energized']},"
                f"{p['max_capex_drawdown']},{p['micro_default_rate']},{p['micro_gini_labor_stress']},"
                f"{p['us_vs_china_gap']},{p['taiwan_ruptured']},{p['broad_agi_activated']}"
            )
        (results_dir / f"emergent_regimes_{h_key}.csv").write_text("\n".join(csv_lines), encoding="utf-8")
        print(
            f"  Completed {h_key} in {time.time() - th:.1f}s | GW P10-P90 spread={eval_ms['gw_p90_minus_p10']} GW | "
            f"RSI={eval_ms['rsi_activated_pct']}% | BroadAGI={eval_ms['broad_agi_deployed_pct']}%"
        )

    if ledger_8q_data is not None:
        ledger = build_prediction_ledger(ledger_8q_data, model_version=ENGINE_VERSION, worldview=args.worldview)
        lj, lm = export_prediction_ledger(ledger, results_dir)
        full_report["prediction_ledger_files"] = {"json": str(lj.name), "markdown": str(lm.name)}

    full_report["elapsed_seconds"] = round(time.time() - t_start, 2)
    (results_dir / "v5_full_results.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    write_v5_markdown_report(full_report, results_dir / "v5_emergent_report.md")
    exp_path = export_explorer_bundle(
        horizon_mixture_samples=horizon_mix_samples_for_explorer,
        smc_posterior_mu=smc_mu_np,
        smc_posterior_sd=smc_sd_np,
        mixture_weights=mix_weights,
        full_report=full_report,
        results_dir=results_dir,
    )
    print(
        f"\n[{ENGINE_VERSION}] Complete in {full_report['elapsed_seconds']}s!\n"
        f"       Report:   {results_dir / 'v5_emergent_report.md'}\n"
        f"       Explorer: {exp_path}"
    )


if __name__ == "__main__":
    main()
