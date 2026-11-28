"""
v4 "Lean+" Master GPU Orchestrator (Target: NVIDIA L4 24 GB VRAM, ~25-30 min full sweep).

Executes the full 3-stage pipeline end-to-end:
  Stage 1: 2022–2026 Historical Bayesian Calibration (Differentiable MAP + Adaptive Tempered SMC)
  Stage 2: Multi-Seed Population Deep MARL Self-Play (7 bounded-rationality actors x 5 seeds)
  Stage 3: Eval-Only 20,000-Node Heterogeneous Micro-Contagion Sweep + Batched GPU Neural/PUCT
           Strategic MCTS + Au & Beck Rare-Event Subset Simulation + Unsupervised Emergent
           Trajectory Clustering + Saltelli/Sobol Global Sensitivity Analysis (for 3, 5, 10 yrs).

Usage (on L4 CUDA VM):
  python run_v4.py --preset smoke     # ~30s sanity check
  python run_v4.py --preset fast      # ~6-8 min fast L4 sweep
  python run_v4.py --preset full      # ~25-30 min full L4 "Lean+" production sweep
  python run_v4.py --stage calibrate  # Run only Stage 1 calibration
"""

from __future__ import annotations
import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

# Guard L4 24 GB VRAM fragmentation before importing JAX
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import jax
import jax.numpy as jnp

from config import (
    HORIZONS_V4,
    RUN_PRESETS,
    initial_state_2026_q4,
    params_from_vector,
)
from sfc_physics import (
    step_quarter,
    build_agent_observations,
    compute_diagnostics,
    mean_cap,
)
from calibration import run_tempered_smc_calibration
from marl_selfplay import ActorCriticParams, train_marl_population, sample_marl_actions
from contagion_network import (
    StaticMicroGraph,
    build_static_micro_graph,
    init_micro_state,
    step_micro_contagion,
)
from mcts_and_tails import (
    TAIL_NAMES,
    run_batched_neural_mcts,
    run_all_gpu_subset_simulations,
)
from clustering_and_sobol import (
    EVAL_FEATURE_NAMES,
    extract_eval_features,
    discover_emergent_trajectories_gpu,
    run_gpu_sobol_sensitivity,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"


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
    print(f"[v4] JAX backend: {info['backend']} | devices: {info['devices']}")
    return info


def run_coupled_micro_eval_sweep(
    horizon_quarters: int,
    posterior_particles: jnp.ndarray,
    marl_population: ActorCriticParams,
    micro_graph: StaticMicroGraph,
    total_rollouts: int,
    batch_size: int,
    keep_medoid_meta: int = 2048,
    seed: int = 10000,
) -> Tuple[np.ndarray, List[Dict], Dict]:
    """
    Stage 3A: Coupled Macro + 20,000-Node Heterogeneous Micro-Contagion GPU Eval Sweep.
    Streams in chunks of `batch_size` (<= 2048) to keep L4 peak VRAM comfortably under ~6 GB!
    """
    n_post = posterior_particles.shape[0]
    n_pop = jax.tree.leaves(marl_population)[0].shape[0]
    init_macro = initial_state_2026_q4()
    init_micro = init_micro_state(micro_graph)

    @jax.jit
    def run_chunk(chunk_key: jax.Array):
        k_p, k_m, k_r = jax.random.split(chunk_key, 3)
        p_idx = jax.random.randint(k_p, (batch_size,), 0, n_post)
        m_idx = jax.random.randint(k_m, (batch_size,), 0, n_pop)
        thetas = posterior_particles[p_idx]
        r_keys = jax.random.split(k_r, batch_size)

        def sim_one(theta_vec, mi, r_key):
            p = params_from_vector(theta_vec)
            net = jax.tree.map(lambda arr: arr[mi], marl_population)
            step_keys = jax.random.split(r_key, horizon_quarters)

            def body(carry, k):
                mac, mic = carry
                k_obs, k_act, k_mic, k_mac = jax.random.split(k, 4)
                obs = build_agent_observations(mac, p, k_obs)
                actions, _, _ = sample_marl_actions(net, obs, k_act, temperature=1.20)
                next_mic, micro_fb = step_micro_contagion(mic, micro_graph, mac, p, k_mic)
                next_mac = step_quarter(mac, actions, p, k_mac, soft_jumps=False, micro_feedback=micro_fb)
                # Store lightweight annual snapshot signals: (us_mean, capex, rev, spread, micro_def, act_us, act_fin, act_cn)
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
                return (next_mac, next_mic), snap

            (final_mac, _), snaps = jax.lax.scan(body, (init_macro, init_micro), step_keys)
            feat = extract_eval_features(final_mac, p)
            # Keep every 4th quarter (annual snapshots) for compact medoid path tracing
            annual_snaps = snaps[3::4]
            return feat, annual_snaps, final_mac.rsi_activated, final_mac.capex_bust_count, final_mac.catastrophic_failure

        return jax.vmap(sim_one)(thetas, m_idx, r_keys)

    num_chunks = max(1, (total_rollouts + batch_size - 1) // batch_size)
    all_feats_list = []
    medoid_meta: List[Dict] = []

    rsi_sum = 0.0
    bust_any_sum = 0.0
    cat_sum = 0.0
    actual_n = 0
    base_key = jax.random.PRNGKey(seed)

    for c_idx in range(num_chunks):
        ck = jax.random.fold_in(base_key, c_idx)
        feats_c, snaps_c, rsi_c, bust_c, cat_c = run_chunk(ck)
        feats_np = np.asarray(jax.device_get(feats_c))
        all_feats_list.append(feats_np)
        actual_n += feats_np.shape[0]
        rsi_sum += float(jnp.sum(rsi_c > 0.5))
        bust_any_sum += float(jnp.sum(bust_c > 0.5))
        cat_sum += float(jnp.sum(cat_c > 0.5))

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

    all_features = np.concatenate(all_feats_list, axis=0)[:total_rollouts]
    # Summary milestones directly from all_features + accumulators
    idx = {name: i for i, name in enumerate(EVAL_FEATURE_NAMES)}
    us_mean_approx = (
        0.22 * all_features[:, idx["us_code_math"]]
        + 0.24 * all_features[:, idx["us_long_horizon_agency"]]
        + 0.24 * all_features[:, idx["us_ai_rd"]]
        + 0.12 * all_features[:, idx["us_cyber_bio"]]
        + 0.18 * all_features[:, idx["us_physical_wetlab"]]
    )
    summary = {
        "total_rollouts": int(all_features.shape[0]),
        "rsi_activated_pct": round((rsi_sum / actual_n) * 100.0, 2),
        "capex_bust_any_pct": round((bust_any_sum / actual_n) * 100.0, 2),
        "severe_drawdown_35pct": round(float((all_features[:, idx["max_capex_drawdown"]] >= 0.35).mean()) * 100.0, 2),
        "taiwan_ruptured_pct": round(float((all_features[:, idx["taiwan_ruptured"]] >= 0.5).mean()) * 100.0, 2),
        "treaty_meaningful_pct": round(float((all_features[:, idx["treaty_strength"]] >= 0.45).mean()) * 100.0, 2),
        "inference_saturated_80pct": round(float((all_features[:, idx["inference_share"]] >= 0.80).mean()) * 100.0, 2),
        "broad_agi_ge_6_5_pct": round(float((us_mean_approx >= 6.5).mean()) * 100.0, 2),
        "asi_ge_8_5_pct": round(float((us_mean_approx >= 8.5).mean()) * 100.0, 2),
        "catastrophic_direct_pct": round((cat_sum / actual_n) * 100.0, 3),
        "mean_micro_default_pct": round(float(all_features[:, idx["micro_default_rate"]].mean()) * 100.0, 2),
        "mean_micro_gini_stress": round(float(all_features[:, idx["micro_gini_labor_stress"]].mean()), 3),
    }
    return all_features, medoid_meta, summary


def write_v4_markdown_report(report: Dict, out_path: Path) -> None:
    md = [
        "# AI Race v4 \"Lean+\" GPU Sweep — Emergent Trajectory Report\n",
        f"**Preset:** `{report['preset']}` | **Backend:** `{report['device_info']['backend']}` | **Wall Time:** `{report['elapsed_seconds']}s`\n",
        "Architecture: Quarterly Stock-Flow Physics (JAX) → 2022–2026 Tempered SMC Bayesian Calibration → 7-Agent Multi-Seed Deep MARL Self-Play → Eval-Only 20k Heterogeneous Micro-Contagion Graph + Batched Neural/PUCT MCTS + Au & Beck Subset Simulation + Zero-Prior Unsupervised Clustering + Saltelli/Sobol Sensitivity.\n",
    ]

    # Stage 1 Calibration Summary
    cal = report["stage1_calibration"]
    md.append("\n---\n\n## Stage 1: 2022–2026 Bayesian Calibration (Tempered SMC)\n")
    md.append(f"- **Particles:** {cal['n_particles']} | **Final Beta:** {cal['final_beta']} | **PPC Targets in 90% CI:** `{cal['ppc_targets_within_90pct']}` | **Q4 2026 Neg-FCF Rate:** {cal['ppc_negative_fcf_rate_pct']}%\n")
    md.append("| Parameter | Prior Mean | MAP | Posterior Mean | Posterior 90% CI |\n|---|---:|---:|---:|---:|\n")
    for pname, ps in cal["posterior_summary"].items():
        md.append(f"| `{pname}` | {ps['prior_mean']} | {ps['map_estimate']} | **{ps['post_mean']}** | [{ps['ci90'][0]}, {ps['ci90'][1]}] |\n")

    # Stage 2 MARL Summary
    md.append("\n---\n\n## Stage 2: Multi-Seed Deep MARL Population Self-Play\n")
    md.append(f"- **Population Seeds Trained:** {len(report['stage2_marl_logs'])} (7 bounded-rationality agents, partial sectoral observability)\n")
    for log in report["stage2_marl_logs"]:
        md.append(f"  - Seed `{log['seed']}`: final entropy=`{log['final_entropy']}`, final KL=`{log['final_approx_kl']}`\n")

    # Stage 3 Per-Horizon Results
    for hkey in ("3yr", "5yr", "10yr"):
        h = report["horizons"].get(hkey)
        if not h:
            continue
        md.append(f"\n---\n\n## {h['config']['label']}\n")
        ms = h["eval_milestones"]
        md.append(
            f"- **Rollouts (20k-Node Coupled):** {ms['total_rollouts']:,} | **RSI:** {ms['rsi_activated_pct']}% | "
            f"**Capex Bust:** {ms['capex_bust_any_pct']}% | **Taiwan Rupture:** {ms['taiwan_ruptured_pct']}% | "
            f"**Broad AGI:** {ms['broad_agi_ge_6_5_pct']}% | **Mean Neocloud/Credit Default:** {ms['mean_micro_default_pct']}%\n"
        )

        cl = h["emergent_clustering"]
        md.append(f"\n### Unsupervised Emergent Trajectories (Silhouette-Selected K={cl['selected_k']}, Sil={cl['silhouette_score']})\n")
        md.append("| Rank | Emergent Descriptor | Prob (%) | US AI R&D | Revenue ($B) | Energized GW | Max DD% | Micro Def% | K-Gini | US–China Gap |\n|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for c in cl["ranked_emergent_clusters"]:
            p = c["centroid_physical"]
            md.append(
                f"| {c['rank']} | **{c['emergent_descriptor']}** (`{c['cluster_id']}`) | **{c['probability_pct']:.2f}%** | "
                f"{p['us_ai_rd']} | ${p['ai_revenue_usd_b']}B | {p['gw_energized']} | "
                f"{p['max_capex_drawdown']*100:.1f}% | {p['micro_default_rate']*100:.1f}% | {p['micro_gini_labor_stress']} | {p['us_vs_china_gap']} |\n"
            )

        md.append("\n### Batched Neural/PUCT Strategic MCTS — Top Year-1 Strategic Forks\n")
        md.append("| Strategic Fork | Leverage | US Cap | Revenue ($B) | Max DD% | RSI% | Taiwan% |\n|---|---:|---:|---:|---:|---:|---:|\n")
        for fk in h["strategic_mcts"]["year1_strategic_forks"]:
            o = fk["outcomes"]
            md.append(f"| **{fk['label']}** | {fk['strategic_leverage']} | {o['us_mean_cap']} | ${o['revenue_usd_b']}B | {o['max_drawdown_pct']}% | {o['rsi_pct']}% | {o['taiwan_pct']}% |\n")

        md.append("\n### Rare-Event Multilevel Subset Simulation (Au & Beck Splitting)\n")
        md.append("| Tail Event | Probability (%) | Levels |\n|---|---:|---:|\n")
        for tname, tres in h["rare_event_tails"].items():
            md.append(f"| `{tname}` | **{tres['probability_pct']:.3f}%** | {tres['levels_used']} |\n")

        md.append("\n### Sobol Global Sensitivity — Top Structural Drivers (Total Effect S_T)\n")
        for oname, sdata in h["sobol_sensitivity"]["sensitivity_by_output"].items():
            top3 = ", ".join(f"`{d['parameter']}` (S_T={d['total_effect_ST']})" for d in sdata["top_drivers"][:3])
            md.append(f"- **{oname}** (mean={sdata['mean']}, std={sdata['std']}): {top3}\n")

    out_path.write_text("".join(md), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Race v4 Lean+ GPU-Accelerated Simulation Engine")
    parser.add_argument("--preset", choices=("smoke", "fast", "full"), default="full")
    parser.add_argument("--stage", choices=("all", "calibrate", "marl", "eval"), default="all")
    parser.add_argument("--seed", type=int, default=202611)
    args = parser.parse_args()

    cfg = RUN_PRESETS[args.preset]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    dev_info = _log_device_info()

    # =========================================================================
    # STAGE 1: 2022-2026 HISTORICAL BAYESIAN CALIBRATION (TEMPERED SMC)
    # =========================================================================
    post_path = RESULTS_DIR / "posterior_particles.npy"
    cal_diag_path = RESULTS_DIR / "calibration_diagnostics.json"
    if args.stage in ("all", "calibrate"):
        t1 = time.time()
        print(f"\n[Stage 1] Running 2022–2026 Bayesian SMC Calibration ({cfg['smc_particles']} particles)...")
        cal_res = run_tempered_smc_calibration(
            key=jax.random.PRNGKey(args.seed),
            n_particles=cfg["smc_particles"],
            max_smc_steps=cfg["smc_max_steps"],
            map_steps=cfg["map_steps"],
        )
        posterior_particles = cal_res["posterior_particles"]
        cal_diag = cal_res["diagnostics"]
        np.save(post_path, np.asarray(jax.device_get(posterior_particles)))
        cal_diag_path.write_text(json.dumps(cal_diag, indent=2), encoding="utf-8")
        print(
            f"[Stage 1] Done in {time.time() - t1:.1f}s | PPC 90% coverage: {cal_diag['ppc_targets_within_90pct']}"
        )
        if args.stage == "calibrate":
            return
    else:
        posterior_particles = jnp.asarray(np.load(post_path), dtype=jnp.float32)
        cal_diag = json.loads(cal_diag_path.read_text(encoding="utf-8"))
        print(f"[Stage 1] Loaded cached posterior particles {posterior_particles.shape} from {post_path}")

    # =========================================================================
    # STAGE 2: MULTI-SEED POPULATION DEEP MARL SELF-PLAY
    # =========================================================================
    marl_path = RESULTS_DIR / "marl_population.npz"
    marl_logs_path = RESULTS_DIR / "marl_logs.json"
    if args.stage in ("all", "marl"):
        t2 = time.time()
        print(
            f"\n[Stage 2] Training {cfg['marl_seeds']} MARL population seeds "
            f"({cfg['marl_num_envs']} envs x {cfg['marl_updates']} PPO updates, 7 actors)..."
        )
        marl_pop, marl_logs = train_marl_population(
            posterior_particles=posterior_particles,
            num_seeds=cfg["marl_seeds"],
            horizon_quarters=40,
            num_envs=cfg["marl_num_envs"],
            num_updates=cfg["marl_updates"],
            base_seed=args.seed + 1000,
        )
        _save_marl_population(marl_pop, marl_path)
        marl_logs_path.write_text(json.dumps(marl_logs, indent=2), encoding="utf-8")
        print(f"[Stage 2] Done in {time.time() - t2:.1f}s | Saved checkpoint to {marl_path}")
        if args.stage == "marl":
            return
    else:
        marl_pop = _load_marl_population(marl_path)
        marl_logs = json.loads(marl_logs_path.read_text(encoding="utf-8"))
        print(f"[Stage 2] Loaded cached MARL population from {marl_path}")

    # =========================================================================
    # STAGE 3: EVAL-ONLY 20K CONTAGION + MCTS + SUBSET TAILS + CLUSTERING + SOBOL
    # =========================================================================
    print(f"\n[Stage 3] Building {cfg['contagion_nodes']:,}-node heterogeneous micro-contagion graph on GPU...")
    micro_graph = build_static_micro_graph(jax.random.PRNGKey(args.seed + 555), total_nodes=cfg["contagion_nodes"])

    full_report: Dict = {
        "preset": args.preset,
        "preset_config": cfg,
        "device_info": dev_info,
        "stage1_calibration": cal_diag,
        "stage2_marl_logs": marl_logs,
        "horizons": {},
    }

    for h_idx, h_key in enumerate(("3yr", "5yr", "10yr")):
        h_cfg = HORIZONS_V4[h_key]
        th = time.time()
        print(f"\n--- Evaluating {h_cfg['label']} ({h_cfg['quarters']} quarters) ---")

        all_feats, medoid_meta, eval_ms = run_coupled_micro_eval_sweep(
            horizon_quarters=h_cfg["quarters"],
            posterior_particles=posterior_particles,
            marl_population=marl_pop,
            micro_graph=micro_graph,
            total_rollouts=cfg["eval_rollouts"],
            batch_size=cfg["eval_batch_size"],
            keep_medoid_meta=min(2048, cfg["eval_rollouts"]),
            seed=args.seed + 20000 + h_idx * 1000,
        )

        clustering = discover_emergent_trajectories_gpu(
            all_features=all_feats,
            sample_medoid_meta=medoid_meta,
            horizon_key=h_key,
            k_min=6,
            k_max=10,
            seed=args.seed + 30000 + h_idx,
        )
        print(f"  Emergent Clusters (K={clustering['selected_k']}, Sil={clustering['silhouette_score']}):")
        for c in clustering["ranked_emergent_clusters"][:3]:
            print(f"    #{c['rank']} | {c['probability_pct']:5.2f}% | {c['emergent_descriptor']}")

        mcts_res = run_batched_neural_mcts(
            horizon_quarters=h_cfg["quarters"],
            posterior_particles=posterior_particles,
            marl_population=marl_pop,
            rollouts_per_fork=cfg["mcts_rollouts_per_fork"],
            key=jax.random.PRNGKey(args.seed + 40000 + h_idx),
        )

        tails_res = run_all_gpu_subset_simulations(
            horizon_quarters=h_cfg["quarters"],
            posterior_particles=posterior_particles,
            marl_population=marl_pop,
            n_per_level=cfg["subset_n_per_level"],
            base_key=jax.random.PRNGKey(args.seed + 50000 + h_idx * 100),
        )

        sobol_res = run_gpu_sobol_sensitivity(
            horizon_quarters=h_cfg["quarters"],
            marl_population=marl_pop,
            posterior_particles=posterior_particles,
            n_base=cfg["sobol_n_base"],
            replicates=cfg["sobol_replicates"],
            seed=args.seed + 60000 + h_idx,
        )

        full_report["horizons"][h_key] = {
            "config": h_cfg,
            "eval_milestones": eval_ms,
            "emergent_clustering": clustering,
            "strategic_mcts": mcts_res,
            "rare_event_tails": tails_res,
            "sobol_sensitivity": sobol_res,
        }

        # Export per-horizon CSV
        csv_lines = [
            "rank,cluster_id,emergent_descriptor,probability_pct,rollout_count,us_ai_rd,ai_revenue_usd_b,gw_energized,max_capex_drawdown,micro_default_rate,micro_gini_labor_stress,us_vs_china_gap,taiwan_ruptured"
        ]
        for c in clustering["ranked_emergent_clusters"]:
            p = c["centroid_physical"]
            csv_lines.append(
                f"{c['rank']},{c['cluster_id']},\"{c['emergent_descriptor']}\",{c['probability_pct']},"
                f"{c['rollout_count']},{p['us_ai_rd']},{p['ai_revenue_usd_b']},{p['gw_energized']},"
                f"{p['max_capex_drawdown']},{p['micro_default_rate']},{p['micro_gini_labor_stress']},"
                f"{p['us_vs_china_gap']},{p['taiwan_ruptured']}"
            )
        (RESULTS_DIR / f"emergent_clusters_{h_key}.csv").write_text("\n".join(csv_lines), encoding="utf-8")
        print(f"  Completed {h_key} in {time.time() - th:.1f}s.")

    full_report["elapsed_seconds"] = round(time.time() - t_start, 2)
    (RESULTS_DIR / "v4_full_results.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    write_v4_markdown_report(full_report, RESULTS_DIR / "v4_emergent_report.md")
    print(f"\n[v4] Complete in {full_report['elapsed_seconds']}s! Report: {RESULTS_DIR / 'v4_emergent_report.md'}")


if __name__ == "__main__":
    main()
