#!/usr/bin/env python3
"""
Behaviour-prior tuning sweep (v5.5).

For each candidate (KL start, KL end, historical-episode frequency), train the full MARL population
(no exploitability check, to save time) and run the Stage 2B history-continuity diagnostic. Reports
the capex / revenue / GW log-ratios against Q4-2026 targets and the gate status, so the prior strength
is chosen by a documented, reproducible search rather than by hand.

Requires a completed Stage 1 run for the worldview (results/<worldview>/posterior_particles_14d.npy and
results/smc_particles_6d.npy).

Usage (from v5/):
    python -u validation/tune_behavior_prior.py --preset full \
        --configs 0.30:0.15:2 0.30:0.25:2 0.40:0.40:1
Each config is START:END:HIST_EVERY. Writes results/validation/behavior_prior_sweep.{json,md}.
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

from config import RUN_PRESETS, ENGINE_VERSION  # noqa: E402
from calibration import sample_q16_initial_states, evaluate_marl_historical_continuity  # noqa: E402
from marl_selfplay import train_single_population_seed  # noqa: E402


def train_population(post, pool, cfg, kl_start, kl_end, hist_every, base_seed):
    n_arch = cfg["marl_seeds"]
    reps = cfg.get("marl_seeds_per_archetype", 1)
    members, mixes = [], []
    for s_idx in range(n_arch * reps):
        tp, log = train_single_population_seed(
            posterior_particles=post,
            seed=base_seed + s_idx * 101,
            archetype_idx=s_idx % n_arch,
            horizon_quarters=40,
            num_envs=cfg["marl_num_envs"],
            num_updates=cfg["marl_updates"],
            run_nashconv=False,
            init_state_pool=pool,
            prior_kl_start=kl_start,
            prior_kl_end=kl_end,
            historical_every=hist_every,
        )
        members.append(tp)
        mixes.append(log["action_mix"]["hyperscaler_finance"])
    pop = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *members)
    return pop, np.mean(np.asarray(mixes), axis=0).round(3).tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="full", choices=sorted(RUN_PRESETS))
    ap.add_argument("--worldview", default="empirical_baseline")
    ap.add_argument("--configs", nargs="+", required=True, help="START:END:HIST_EVERY")
    ap.add_argument("--seed", type=int, default=202611)
    args = ap.parse_args()

    cfg = RUN_PRESETS[args.preset]
    res_dir = V5_DIR / "results"
    post = jnp.asarray(np.load(res_dir / args.worldview / "posterior_particles_14d.npy"), dtype=jnp.float32)
    smc6 = jnp.asarray(np.load(res_dir / "smc_particles_6d.npy"), dtype=jnp.float32)
    pool = sample_q16_initial_states(smc6, key=jax.random.PRNGKey(args.seed + 313), n_states=512)

    rows = []
    for c in args.configs:
        ks, ke, he = c.split(":")
        t0 = time.time()
        pop, fin_mix = train_population(post, pool, cfg, float(ks), float(ke), int(he), args.seed + 1000)
        cont = evaluate_marl_historical_continuity(pop, post, key=jax.random.PRNGKey(args.seed + 414), n_rollouts=512)
        row = {
            "kl_start": float(ks), "kl_end": float(ke), "historical_every": int(he),
            "gate": cont["gate"]["status"],
            "targets_in_band": cont["targets_within_marl_90pct"],
            "log_ratios": cont["median_log_ratios"],
            "capex_median": cont["series"]["q16_capex"]["marl_q16_median"],
            "revenue_median": cont["series"]["q16_rev"]["marl_q16_median"],
            "finance_action_mix": fin_mix,
            "seconds": round(time.time() - t0, 1),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    out_dir = res_dir / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "behavior_prior_sweep.json").write_text(
        json.dumps({"engine_version": ENGINE_VERSION, "preset": args.preset, "rows": rows}, indent=2), encoding="utf-8"
    )
    md = [
        f"# Behaviour-prior sweep ({ENGINE_VERSION}, preset `{args.preset}`)\n",
        "| KL start | KL end | Hist every | Gate | In band | log(capex) | log(rev) | log(GW) | Capex P50 | Finance mix |",
        "|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lr = r["log_ratios"]
        md.append(
            f"| {r['kl_start']} | {r['kl_end']} | {r['historical_every']} | {r['gate']} | {r['targets_in_band']} | "
            f"{lr['q16_capex']} | {lr['q16_rev']} | {lr['q16_gw']} | {r['capex_median']:.0f} | {r['finance_action_mix']} |"
        )
    (out_dir / "behavior_prior_sweep.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
