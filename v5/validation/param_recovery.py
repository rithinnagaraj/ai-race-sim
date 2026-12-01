#!/usr/bin/env python3
"""
Parameter-recovery test for the Stage 1 SMC calibration (v5.4).

Question answered: if the model were exactly true, could 16 quarters of the 8 calibration series
recover the 6 "SMC-identifiable" parameters? (Platt 2020, JEDC: even perfectly specified ABMs often
recover only some parameters; this must be checked before trusting a posterior.)

Procedure, repeated for --trials independent ground truths:
  1. Draw theta_true (6-D) from the calibration prior. External parameters are fixed at prior means,
     exactly as in calibration.
  2. Simulate one 2022-Q4 -> 2026-Q4 trajectory with the Stage-1 heuristic policy (historical_mode),
     including the model's own process noise, and add Gaussian observation noise at
     --obs-noise-frac x the likelihood sigma for each series.
  3. Run one SMC chain against these synthetic observations.
  4. Record, per parameter: whether theta_true is inside the 90% posterior interval, the bias
     (posterior mean - truth) in prior-SD units, and the posterior/prior SD ratio (shrinkage).

A parameter is flagged NOT_IDENTIFIED if 90% coverage < 0.70 (posterior is miscalibrated/biased) or
mean SD ratio > 0.90 (the data barely move the prior). Flagged parameters should be moved to the
judgement/external group in config.py rather than reported as "calibrated".

Usage (from v5/):
    python -u validation/param_recovery.py --trials 20 --particles 1024 --smc-steps 10
    python -u validation/param_recovery.py --smoke        # tiny CPU check (results not meaningful)

Writes results/validation/param_recovery.json and .md.
"""

from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

V5_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(V5_DIR))

from config import (  # noqa: E402
    SMC_PARAM_NAMES, NUM_SMC_PARAMS, HISTORICAL_PPC_TARGETS, ENGINE_VERSION, LOG_SCALE_SERIES, HISTORICAL_QUARTERLY_SERIES,
)
from calibration import (  # noqa: E402
    _OBS_SERIES_KEYS,
    _OBS_SIGMAS,
    _embed_smc_with_fixed_external,
    _run_single_smc_chain,
    sample_truncated_gaussian,
    simulate_historical_series,
)
from config import smc_prior_bounds_arrays  # noqa: E402


def make_synthetic_targets(theta6: jnp.ndarray, key: jax.Array, obs_noise_frac: float) -> dict:
    k_sim, k_noise = jax.random.split(key)
    traj = simulate_historical_series(_embed_smc_with_fixed_external(theta6), k_sim, n_quarters=16, soft_jumps=False)
    targets = {}
    noise_keys = jax.random.split(k_noise, len(_OBS_SERIES_KEYS))
    for nk, k in zip(noise_keys, _OBS_SERIES_KEYS):
        eps = jax.random.normal(nk, shape=(16,), dtype=jnp.float32) * (obs_noise_frac * _OBS_SIGMAS[k])
        clean = jnp.asarray(traj[k][:16], dtype=jnp.float32)
        # v5.7: log-scale series get multiplicative noise; quarters unobserved in the real data stay NaN
        noisy = clean * jnp.exp(eps) if k in LOG_SCALE_SERIES else clean + eps
        real = jnp.asarray(HISTORICAL_QUARTERLY_SERIES[k]["values"], dtype=jnp.float32)
        targets[k] = jnp.where(jnp.isfinite(real), noisy, jnp.nan)
    targets["q16_shortfall"] = float(traj["power_shortfall"][15])
    return targets


def run(trials: int, particles: int, smc_steps: int, obs_noise_frac: float, seed: int) -> dict:
    lows, highs, means, stds = smc_prior_bounds_arrays()
    stds_np = np.asarray(stds, dtype=np.float64)
    key = jax.random.PRNGKey(seed)
    per_trial = []
    t0 = time.time()
    for t in range(trials):
        key, k_true, k_data, k_smc = jax.random.split(key, 4)
        theta_true = sample_truncated_gaussian(k_true, (NUM_SMC_PARAMS,), lows, highs, means, stds)
        targets = make_synthetic_targets(theta_true, k_data, obs_noise_frac)
        post, diag = _run_single_smc_chain(
            k_smc,
            n_particles=particles,
            n_quarters=16,
            max_smc_steps=smc_steps,
            ess_target_ratio=0.60,
            mh_rejuv_steps=3,
            obs_targets=targets,
        )
        post_np = np.asarray(jax.device_get(post), dtype=np.float64)
        true_np = np.asarray(jax.device_get(theta_true), dtype=np.float64)
        lo, hi = np.percentile(post_np, 5, axis=0), np.percentile(post_np, 95, axis=0)
        per_trial.append({
            "theta_true": true_np.tolist(),
            "post_mean": post_np.mean(axis=0).tolist(),
            "post_sd": post_np.std(axis=0).tolist(),
            "covered_90": ((true_np >= lo) & (true_np <= hi)).astype(int).tolist(),
            "final_beta": diag["final_beta"],
        })
        print(f"[param_recovery] trial {t + 1}/{trials} done ({time.time() - t0:.0f}s elapsed)", flush=True)

    cov = np.asarray([tr["covered_90"] for tr in per_trial], dtype=np.float64)
    bias = (np.asarray([tr["post_mean"] for tr in per_trial]) - np.asarray([tr["theta_true"] for tr in per_trial])) / stds_np
    shrink = np.asarray([tr["post_sd"] for tr in per_trial]) / stds_np

    summary = {}
    for j, name in enumerate(SMC_PARAM_NAMES):
        coverage = float(cov[:, j].mean())
        mean_shrink = float(shrink[:, j].mean())
        identified = (coverage >= 0.70) and (mean_shrink <= 0.90)
        summary[name] = {
            "coverage_90": round(coverage, 3),
            "mean_bias_prior_sd": round(float(bias[:, j].mean()), 3),
            "rmse_prior_sd": round(float(np.sqrt(np.mean(bias[:, j] ** 2))), 3),
            "mean_sd_ratio": round(mean_shrink, 3),
            "status": "IDENTIFIED" if identified else "NOT_IDENTIFIED",
        }
    return {
        "engine_version": ENGINE_VERSION,
        "trials": trials,
        "particles": particles,
        "smc_steps": smc_steps,
        "obs_noise_frac": obs_noise_frac,
        "q16_shortfall_sigma": HISTORICAL_PPC_TARGETS["q16_shortfall"][1],
        "criteria": {"min_coverage_90": 0.70, "max_mean_sd_ratio": 0.90},
        "per_parameter": summary,
        "per_trial": per_trial,
        "elapsed_seconds": round(time.time() - t0, 1),
    }


def to_markdown(res: dict) -> str:
    lines = [
        f"# Parameter Recovery ({res['engine_version']})\n",
        f"{res['trials']} synthetic ground truths, {res['particles']} particles, {res['smc_steps']} max SMC steps, "
        f"observation noise = {res['obs_noise_frac']} x sigma.\n",
        "Criteria: IDENTIFIED if 90% coverage >= 0.70 and mean posterior/prior SD ratio <= 0.90.\n",
        "| Parameter | 90% coverage | Mean bias (prior SD) | RMSE (prior SD) | Posterior/prior SD | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, s in res["per_parameter"].items():
        lines.append(
            f"| `{name}` | {s['coverage_90']} | {s['mean_bias_prior_sd']:+} | {s['rmse_prior_sd']} | {s['mean_sd_ratio']} | {s['status']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--particles", type=int, default=1024)
    ap.add_argument("--smc-steps", type=int, default=10)
    ap.add_argument("--obs-noise-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=31337)
    ap.add_argument("--smoke", action="store_true", help="2 trials x 128 particles (CPU sanity check only)")
    args = ap.parse_args()
    if args.smoke:
        args.trials, args.particles, args.smc_steps = 2, 128, 3

    res = run(args.trials, args.particles, args.smc_steps, args.obs_noise_frac, args.seed)
    out_dir = V5_DIR / "results" / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "param_recovery.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out_dir / "param_recovery.md").write_text(to_markdown(res), encoding="utf-8")
    print(to_markdown(res))


if __name__ == "__main__":
    main()
