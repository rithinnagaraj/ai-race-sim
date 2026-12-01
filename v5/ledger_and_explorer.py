"""
Stage 3E: Falsifiable 12- & 24-Month Prediction Ledger + Interactive Prior Explorer Exporter (v5.1).

Red-Team Fixes Applied:
- Exports ALL 9 worldview-overridden parameters (not just 5!) plus full `(target_mean, target_std)`
  and exact defensive-mixture proposal metadata so `v5/explorer/index.html` reproduces exact
  worldview preset reweighting (both mean AND std!) cleanly even for non-baseline bundles!
"""

from __future__ import annotations
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from config import (
    ENGINE_VERSION,
    PARAM_NAMES,
    NUM_SMC_PARAMS,
    WORLDVIEW_NAMES,
    WORLDVIEW_PRESETS,
    PARAM_PRIOR_SPEC,
)
from clustering_and_sobol import EVAL_FEATURE_NAMES

# (key, label, unit, threshold, direction, observability_class)
LEDGER_SERIES_SPEC: Tuple[Tuple[str, str, str, float, str, str], ...] = (
    ("capex_annual",      "Big-5 AI Capex",              "$B/yr",  1000.0, ">=", "market_observable"),
    ("ai_revenue_annual", "Frontier-Lab AI Revenue Run-Rate (OpenAI+Anthropic concept)", "$B/yr",   450.0, ">=", "market_observable"),
    ("gw_energized",      "Global Energized DC Power",   "GW",      160.0, ">=", "market_observable"),
    ("credit_spread_bps", "AI / Neocloud Credit Spread", "bps",     260.0, ">=", "market_observable"),
    ("us_open_gap",       "US-Closed vs Open-Weight Gap","index",     0.35, "<=", "model_proxy_index"),
    ("hbm_adequacy",      "HBM Memory Adequacy",         "index",     0.85, ">=", "model_proxy_index"),
)

# All 8 external worldview-modulated parameters (SMC params stay fixed at fitted posterior!)
EXPLORER_PARAMS: Tuple[str, ...] = (
    "paradigm_ceiling",
    "taiwan_base_hazard",
    "rlvr_to_rd_generalization",
    "paradigm_jump_hazard",
    "credit_crunch_sensitivity",
    "safety_defense_scaling",
    "cyber_offense_asymmetry",
    "espionage_leak_rate",
)


def _resolve_git_sha() -> str:
    """
    Commit the run was made from. v5.4: honour the GIT_SHA environment variable first, because VM runs
    from a copied (non-git) directory previously recorded "unknown". Set it before running, e.g.
    `export GIT_SHA=$(git -C <repo> rev-parse --short HEAD)`.
    """
    env_sha = os.environ.get("GIT_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def build_prediction_ledger(
    q_snapshots_8q: np.ndarray,
    model_version: str = ENGINE_VERSION,
    worldview: str = "empirical_baseline",
    git_sha: str | None = None,
) -> Dict:
    n_samples = int(q_snapshots_8q.shape[0])
    created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    resolved_sha = git_sha if git_sha is not None else _resolve_git_sha()

    # Column mapping in `q_snapshots_8q`:
    # [0: capex_annual, 1: ai_revenue_annual, 2: gw_energized, 3: us_open_gap, 4: hbm_adequacy, 5: credit_spread_bps]
    snap_col_by_key = {
        "capex_annual": 0,
        "ai_revenue_annual": 1,
        "gw_energized": 2,
        "us_open_gap": 3,
        "hbm_adequacy": 4,
        "credit_spread_bps": 5,
    }

    horizons_out = {}
    for label, q_idx, target_quarter in (("12m", 3, "2027-Q4"), ("24m", 7, "2028-Q4")):
        series_map = {}
        binary_events = []
        for key, name, unit, thresh, direction, obs_cls in LEDGER_SERIES_SPEC:
            s_idx = snap_col_by_key[key]
            vals = np.asarray(q_snapshots_8q[:, q_idx, s_idx], dtype=np.float64)
            p10, p25, p50, p75, p90 = [float(np.percentile(vals, q)) for q in (10, 25, 50, 75, 90)]
            if direction == ">=":
                prob_event = float(np.mean(vals >= thresh))
                event_desc = f"{name} >= {thresh} {unit} by {target_quarter}"
            else:
                prob_event = float(np.mean(vals <= thresh))
                event_desc = f"{name} <= {thresh} {unit} by {target_quarter}"

            q_grid = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 99]
            quantiles = [round(float(np.percentile(vals, q)), 4) for q in q_grid]

            series_map[key] = {
                "label": name,
                "unit": unit,
                "observability_class": obs_cls,
                "target_quarter": target_quarter,
                "mean": round(float(vals.mean()), 3),
                "std": round(float(vals.std()), 3),
                "p10": round(p10, 3),
                "p25": round(p25, 3),
                "p50": round(p50, 3),
                "p75": round(p75, 3),
                "p90": round(p90, 3),
                "quantile_levels": q_grid,
                "quantile_values": quantiles,
            }
            binary_events.append({
                "event_id": f"{label}_{key}",
                "series_key": key,
                "observability_class": obs_cls,
                "target_quarter": target_quarter,
                "description": event_desc,
                "threshold": thresh,
                "direction": direction,
                "predicted_prob": round(prob_event, 4),
            })

        horizons_out[label] = {
            "target_quarter": target_quarter,
            "continuous_series": series_map,
            "binary_threshold_events": binary_events,
        }

    return {
        "schema_version": "1.2",
        "model_version": model_version,
        "worldview": worldview,
        "git_sha": resolved_sha,
        "created_utc": created_utc,
        "n_ensemble_rollouts": n_samples,
        "horizons": horizons_out,
    }


def export_prediction_ledger(ledger: Dict, results_dir: Path) -> Tuple[Path, Path]:
    json_path = results_dir / "prediction_ledger.json"
    md_path = results_dir / "prediction_ledger.md"
    json_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    lines = [
        f"# AI Race `{ledger['model_version']}` Falsifiable 12- & 24-Month Prediction Ledger\n\n",
        f"- **Model:** `{ledger['model_version']}` | **Worldview:** `{ledger['worldview']}` | "
        f"**Git SHA:** `{ledger['git_sha']}` | **Ensemble N:** `{ledger['n_ensemble_rollouts']:,}` | "
        f"**Created (UTC):** `{ledger['created_utc']}`\n",
        "- **Scoring:** `python scripts/score_ledger.py --ledger <path>/prediction_ledger.json --actuals actuals.json`\n",
        "- **Observability Note:** Four series (`capex_annual`, `ai_revenue_annual`, `gw_energized`, `credit_spread_bps`) are directly market-observable; two (`us_open_gap`, `hbm_adequacy`) are internal model proxy indices and should be scored separately.\n\n",
    ]
    for h_key, h_title in (("12m", "12-Month Horizon (Q4 2027)"), ("24m", "24-Month Horizon (Q4 2028)")):
        h = ledger["horizons"][h_key]
        lines.append(f"## {h_title}\n\n")
        lines.append("### Continuous Forecasts\n")
        lines.append("| Observable | Type | Unit | P10 | Median (P50) | P90 | Mean |\n|---|---|---|---:|---:|---:|---:|\n")
        for s_key, s_data in h["continuous_series"].items():
            lines.append(
                f"| **{s_data['label']}** (`{s_key}`) | `{s_data['observability_class']}` | {s_data['unit']} | {s_data['p10']} | "
                f"**{s_data['p50']}** | {s_data['p90']} | {s_data['mean']} |\n"
            )
        lines.append("\n### Binary Threshold Events (Brier-Scorable)\n")
        lines.append("| Event ID | Type | Statement | Predicted Prob |\n|---|---|---|---:|\n")
        for ev in h["binary_threshold_events"]:
            lines.append(
                f"| `{ev['event_id']}` | `{ev['observability_class']}` | {ev['description']} | **{ev['predicted_prob'] * 100:.1f}%** |\n"
            )
        lines.append("\n")

    md_path.write_text("".join(lines), encoding="utf-8")
    return json_path, md_path


def export_explorer_bundle(
    horizon_mixture_samples: Dict[str, Tuple[np.ndarray, np.ndarray]],
    smc_posterior_mu: np.ndarray,
    smc_posterior_sd: np.ndarray,
    mixture_weights: Dict[str, float],
    full_report: Dict,
    results_dir: Path,
    max_samples_per_horizon: int = 3072,
) -> Path:
    """
    Export compact JSON bundle for `v5/explorer/index.html` using the defensive-mixture
    rollout pool and ALL 11 worldview-relevant parameters with exact `(mean, std)` targets!
    """
    idx = {name: i for i, name in enumerate(EVAL_FEATURE_NAMES)}
    param_indices = [PARAM_NAMES.index(p) for p in EXPLORER_PARAMS]

    outcome_cols = [
        "us_ai_rd",
        "ai_revenue_usd_b",
        "gw_energized",
        "us_vs_china_gap",
        "max_capex_drawdown",
        "alignment_assurance",
        "taiwan_ruptured",
        "rsi_activated",
        "broad_agi_activated",
        "micro_default_rate",
        "micro_gini_labor_stress",
        "refinancing_cliff_stress",
        "gdp_ai_lift_pct",
    ]
    outcome_indices = [idx[c] for c in outcome_cols]

    # Full target (mean, std) per worldview across all EXPLORER_PARAMS (works even for non-baseline runs!)
    worldview_targets = {}
    for wv in WORLDVIEW_NAMES:
        ov = WORLDVIEW_PRESETS[wv]["overrides"]
        tmap = {}
        for pname, pidx in zip(EXPLORER_PARAMS, param_indices):
            lo, hi, base_mu, base_sd = PARAM_PRIOR_SPEC[pname]
            ov_mu, ov_sd = ov.get(pname, (base_mu, base_sd))
            if pidx < NUM_SMC_PARAMS:
                mu = float(smc_posterior_mu[pidx] + (ov_mu - base_mu))
                sd = float(max(1e-4, smc_posterior_sd[pidx]))
            else:
                mu = float(ov_mu)
                sd = float(ov_sd)
            tmap[pname] = [round(mu, 4), round(sd, 4)]
        worldview_targets[wv] = {
            "label": WORLDVIEW_PRESETS[wv]["label"],
            "targets": tmap,
        }

    param_bounds = {
        pname: {
            "low": PARAM_PRIOR_SPEC[pname][0],
            "high": PARAM_PRIOR_SPEC[pname][1],
            "is_smc_calibrated": pidx < NUM_SMC_PARAMS,
        }
        for pname, pidx in zip(EXPLORER_PARAMS, param_indices)
    }

    horizons_bundle = {}
    for h_key, (p_arr, f_arr) in horizon_mixture_samples.items():
        n = p_arr.shape[0]
        stride = max(1, n // max_samples_per_horizon)
        p_sub = np.asarray(p_arr[::stride][:max_samples_per_horizon], dtype=np.float32)
        f_sub = np.asarray(f_arr[::stride][:max_samples_per_horizon], dtype=np.float32)

        h_rep = full_report["horizons"].get(h_key, {})
        horizons_bundle[h_key] = {
            "n_samples": int(p_sub.shape[0]),
            "params_matrix": np.round(p_sub[:, param_indices], 4).tolist(),
            "outcomes_matrix": np.round(f_sub[:, outcome_indices], 4).tolist(),
            "prim_rules": h_rep.get("prim_cart_rules", {}),
            "sobol_top": {
                k: v["top_drivers"][:4]
                for k, v in h_rep.get("sobol_sensitivity", {}).get("sensitivity_by_output", {}).items()
            },
            "do_counterfactuals": h_rep.get("do_counterfactuals", {}),
            "worldview_invariance": h_rep.get("worldview_invariance", {}),
        }

    bundle = {
        "model_version": ENGINE_VERSION,
        "preset": full_report.get("preset", "unknown"),
        "base_worldview": full_report.get("worldview", "empirical_baseline"),
        "mixture_weights": mixture_weights,
        "explorer_params": list(EXPLORER_PARAMS),
        "primary_sliders": list(EXPLORER_PARAMS[:5]),
        "param_bounds": param_bounds,
        "outcome_cols": outcome_cols,
        "worldview_presets": worldview_targets,
        "horizons": horizons_bundle,
    }

    out_path = results_dir / "explorer_bundle.json"
    out_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    return out_path
