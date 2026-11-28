/**
 * v3 Historical Hindcast Validator (Q4 2022 → Q4 2026).
 *
 * Initializes the EXACT same SFC physics + 6-agent QRE engine at Q4 2022 (ChatGPT launch)
 * and rolls forward 16 quarters to Q4 2026 without hardcoding 2026 outcomes.
 * Scores simulated Q4 2026 distributions against 8 empirical November 2026 ground-truth targets
 * using z-scores, empirical percentile rank, 80% prediction-interval coverage, and CRPS.
 */

import {
  BASELINE_PARAMS,
  createInitialState2022Q4,
  HINDCAST_TARGETS_2026Q4,
} from "./config.mjs";
import { createRng, stepQuarter, computeDiagnostics } from "./sfc_physics.mjs";
import { sampleJointActions } from "./agents.mjs";

function extractHindcastMetrics(s, params) {
  const d = computeDiagnostics(s, params);
  return {
    hyperscaler_capex_annual: s.hyperscaler_capex_annual,
    gw_energized: s.gw_energized,
    power_shortfall_gw: d.powerShortfallGw,
    ai_end_user_revenue_annual: s.ai_end_user_revenue_annual,
    us_closed_code_math: s.cap_us_closed.code_math,
    open_vs_us_gap: d.usOpenGap,
    hbm_adequacy: s.hbm_adequacy,
    white_collar_displacement_rate: s.white_collar_displacement_rate,
  };
}

/**
 * Empirical Continuous Ranked Probability Score (CRPS) for an ensemble forecast against scalar y.
 * Lower is better; normalized by target tolerance for cross-metric comparison.
 */
function computeCRPS(sortedSamples, y) {
  const n = sortedSamples.length;
  let term1 = 0;
  for (let i = 0; i < n; i++) term1 += Math.abs(sortedSamples[i] - y);
  term1 /= n;

  // Efficient O(n) identity for E|X - X'|: (2 / n^2) * sum_i (2*i - n + 1) * x_(i)
  let term2 = 0;
  for (let i = 0; i < n; i++) {
    term2 += (2 * i - n + 1) * sortedSamples[i];
  }
  term2 /= n * n;
  return Math.max(0, term1 - term2);
}

export function runHistoricalHindcast(numRollouts = 15000, params = BASELINE_PARAMS, seed = 202211) {
  const rng = createRng(seed);
  const metricKeys = Object.keys(HINDCAST_TARGETS_2026Q4);
  const series = Object.fromEntries(metricKeys.map((k) => [k, new Float64Array(numRollouts)]));

  let negFcfCount = 0;
  let al5StillZeroCount = 0;

  for (let i = 0; i < numRollouts; i++) {
    let s = createInitialState2022Q4();
    for (let q = 0; q < 16; q++) {
      const { actions } = sampleJointActions(s, params, rng, null);
      s = stepQuarter(s, actions, params, rng);
    }
    const diag = computeDiagnostics(s, params);
    if (diag.hyperscalerNetFcf < 0) negFcfCount++;
    if (!s.rsi_activated) al5StillZeroCount++;

    const m = extractHindcastMetrics(s, params);
    for (const k of metricKeys) series[k][i] = m[k];
  }

  const metricReports = {};
  let passed80Pi = 0;
  let meanAbsZ = 0;

  for (const k of metricKeys) {
    const arr = Array.from(series[k]).sort((a, b) => a - b);
    const { target, tolerance, unit } = HINDCAST_TARGETS_2026Q4[k];
    const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
    const std = Math.sqrt(arr.reduce((a, v) => a + (v - mean) * (v - mean), 0) / (arr.length - 1));
    const p10 = arr[Math.floor(0.10 * arr.length)];
    const p50 = arr[Math.floor(0.50 * arr.length)];
    const p90 = arr[Math.floor(0.90 * arr.length)];

    let below = 0;
    for (let i = 0; i < arr.length; i++) if (arr[i] <= target) below++;
    const empiricalPercentile = (below / arr.length) * 100;
    const zScore = (target - mean) / Math.max(1e-6, std);
    const in80Pi = target >= p10 && target <= p90;
    const crps = computeCRPS(arr, target);
    const normCrps = crps / tolerance;

    if (in80Pi) passed80Pi++;
    meanAbsZ += Math.abs(zScore);

    metricReports[k] = {
      unit,
      empirical2026Target: target,
      simulatedMean: Number(mean.toFixed(3)),
      simulatedMedian: Number(p50.toFixed(3)),
      simulatedP10_P90: [Number(p10.toFixed(3)), Number(p90.toFixed(3))],
      empiricalPercentileInForecast: Number(empiricalPercentile.toFixed(1)),
      zScore: Number(zScore.toFixed(2)),
      normalizedCRPS: Number(normCrps.toFixed(3)),
      within80PctInterval: in80Pi,
    };
  }

  return {
    period: "Q4 2022 → Q4 2026 (16 quarterly ticks)",
    numRollouts,
    summary: {
      targetsWithin80PctCone: `${passed80Pi}/${metricKeys.length}`,
      meanAbsZScore: Number((meanAbsZ / metricKeys.length).toFixed(2)),
      simulatedNegativeFcfRatePct: Number(((negFcfCount / numRollouts) * 100).toFixed(1)),
      simulatedPreRsiRatePct: Number(((al5StillZeroCount / numRollouts) * 100).toFixed(1)),
    },
    metrics: metricReports,
  };
}
