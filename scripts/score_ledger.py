#!/usr/bin/env python3
"""
Live Brier & CRPS Scorer for the v5.1 Pre-Registered Prediction Ledger (Post-Red-Team Audited).

Red-Team Fixes Applied:
- Integrates pinball loss cleanly over the full [0, 1] probability domain (extending [0, tau_0]
  and [tau_end, 1] without dividing by 0.98 — eliminates the +2.04% interior CRPS inflation bug!).
- Returns `None` for `horizon_mean_brier` when `event_scores` is empty (instead of silent 0.0!).
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List


def piecewise_quantile_crps(quantile_levels: List[float], quantile_values: List[float], y_obs: float) -> float:
    """
    Exact closed-domain [0, 1] Continuous Ranked Probability Score (CRPS) from stored quantile
    levels (0..100) via pinball-loss integral:
      CRPS(F, y) = 2 * integral_0^1 rho_tau(y - Q(tau)) d_tau
    Extends boundary intervals [0, tau_0] with Q(0) = Q(tau_0) and [tau_end, 1] with Q(1) = Q(tau_end).
    """
    taus = [q / 100.0 for q in quantile_levels]
    qvals = list(quantile_values)

    # Pinball loss rho_tau(u) = u * (tau - 1[u < 0])
    def rho(tau: float, q_val: float) -> float:
        err = y_obs - q_val
        return err * (tau - (1.0 if err < 0.0 else 0.0))

    # Build full [0, 1] integration knots including exact endpoints tau=0 and tau=1
    knots_t = [0.0] + taus + [1.0]
    knots_r = [rho(0.0, qvals[0])] + [rho(t, q) for t, q in zip(taus, qvals)] + [rho(1.0, qvals[-1])]

    area = 0.0
    for i in range(len(knots_t) - 1):
        dt = knots_t[i + 1] - knots_t[i]
        area += 0.5 * (knots_r[i] + knots_r[i + 1]) * dt
    return max(0.0, 2.0 * area)


def score_ledger(ledger: Dict, actuals: Dict) -> Dict:
    results = {"model_version": ledger.get("model_version"), "worldview": ledger.get("worldview"), "horizons": {}}

    all_briers: List[float] = []
    all_in80: List[int] = []

    for h_key in ("12m", "24m"):
        if h_key not in actuals or h_key not in ledger.get("horizons", {}):
            continue
        h_led = ledger["horizons"][h_key]
        h_act = actuals[h_key]
        cont_scores = {}
        event_scores = []

        for s_key, s_pred in h_led["continuous_series"].items():
            if s_key not in h_act:
                continue
            y_obs = float(h_act[s_key])
            crps = piecewise_quantile_crps(s_pred["quantile_levels"], s_pred["quantile_values"], y_obs)
            in_80 = (y_obs >= s_pred["p10"]) and (y_obs <= s_pred["p90"])
            all_in80.append(int(in_80))
            cont_scores[s_key] = {
                "actual": y_obs,
                "predicted_p50": s_pred["p50"],
                "predicted_p10_p90": [s_pred["p10"], s_pred["p90"]],
                "within_80pct_interval": in_80,
                "crps": round(crps, 4),
                "normalized_crps_pct_of_p50": round((crps / max(1e-6, abs(s_pred["p50"]))) * 100.0, 2),
            }

        for ev in h_led["binary_threshold_events"]:
            s_key = ev["series_key"]
            if s_key not in h_act:
                continue
            y_obs = float(h_act[s_key])
            realized = 1.0 if (
                (ev["direction"] == ">=" and y_obs >= ev["threshold"])
                or (ev["direction"] == "<=" and y_obs <= ev["threshold"])
            ) else 0.0
            brier = (ev["predicted_prob"] - realized) ** 2
            all_briers.append(brier)
            event_scores.append({
                "event_id": ev["event_id"],
                "description": ev["description"],
                "predicted_prob": ev["predicted_prob"],
                "realized": int(realized),
                "brier_score": round(brier, 4),
            })

        results["horizons"][h_key] = {
            "continuous_scores": cont_scores,
            "binary_event_scores": event_scores,
            "horizon_mean_brier": (
                round(sum(e["brier_score"] for e in event_scores) / len(event_scores), 4)
                if event_scores
                else None
            ),
        }

    results["overall_mean_brier"] = round(sum(all_briers) / len(all_briers), 4) if all_briers else None
    results["overall_80pct_interval_coverage"] = (
        round(sum(all_in80) / len(all_in80), 3) if all_in80 else None
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Score v5.1 Prediction Ledger with exact Brier & CRPS metrics.")
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--actuals", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    ledger = json.loads(args.ledger.read_text(encoding="utf-8"))
    actuals = json.loads(args.actuals.read_text(encoding="utf-8"))
    scored = score_ledger(ledger, actuals)

    output_str = json.dumps(scored, indent=2)
    if args.out is not None:
        args.out.write_text(output_str, encoding="utf-8")
        print(f"Wrote ledger score report to {args.out}")
    else:
        print(output_str)


if __name__ == "__main__":
    main()
