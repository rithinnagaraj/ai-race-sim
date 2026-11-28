/**
 * v3 Multi-Core Worker Thread (node:worker_threads).
 *
 * Executes batched quarterly multi-agent SFC rollouts in parallel across CPU cores,
 * returning compact feature vectors, milestone counts, and sampled trajectory metadata
 * (annual action/state summaries) for unsupervised medoid extraction.
 */

import { parentPort, workerData } from "node:worker_threads";
import { createInitialState2026Q4 } from "./config.mjs";
import { createRng, stepQuarter, computeDiagnostics, meanCapability } from "./sfc_physics.mjs";
import { sampleJointActions } from "./agents.mjs";
import { extractTrajectoryFeatures } from "./clustering_and_sobol.mjs";

const { horizonQuarters, params, numRollouts, seed, keepMetaCount } = workerData;
const rng = createRng(seed);

const featuresFlat = [];
const sampleMetas = [];
const metaStride = Math.max(1, Math.floor(numRollouts / Math.max(1, keepMetaCount)));

const milestones = {
  rsi_activated: 0,
  capex_bust_any: 0,
  severe_bust_drawdown_35pct: 0,
  taiwan_ruptured: 0,
  major_cyber_bio_incident: 0,
  espionage_leak_any: 0,
  treaty_meaningful: 0,
  broad_agi_ge_6_5: 0,
  asi_ge_8_5: 0,
  inference_saturated_80pct: 0,
  catastrophic_failure: 0,
};

let sumUsCap = 0;
let sumOpenCap = 0;
let sumChinaCap = 0;
let sumGw = 0;
let sumRev = 0;
let sumCapex = 0;
let sumRoi = 0;
let sumDrawdown = 0;

for (let i = 0; i < numRollouts; i++) {
  let s = createInitialState2026Q4();
  const keepMeta = sampleMetas.length < keepMetaCount && i % metaStride === 0;
  const annualSnapshots = keepMeta ? [] : null;

  for (let q = 0; q < horizonQuarters; q++) {
    const { actions } = sampleJointActions(s, params, rng, null);
    s = stepQuarter(s, actions, params, rng);
    if (keepMeta && (q + 1) % 4 === 0) {
      const diag = computeDiagnostics(s, params);
      annualSnapshots.push({
        year: Math.floor(s.year),
        usMeanCap: Number(diag.usMean.toFixed(2)),
        usRdCap: Number(s.cap_us_closed.ai_rd.toFixed(2)),
        usChinaGap: Number(diag.usChinaGap.toFixed(2)),
        gwEnergized: Number(s.gw_energized.toFixed(1)),
        capexUsdB: Number(s.hyperscaler_capex_annual.toFixed(0)),
        revUsdB: Number(s.ai_end_user_revenue_annual.toFixed(0)),
        roiCov: Number(diag.roiCoverage.toFixed(2)),
        spreadBps: Number(s.credit_spread_bps.toFixed(0)),
        actions: { ...actions },
      });
    }
  }

  const feat = extractTrajectoryFeatures(s, params);
  featuresFlat.push(feat);

  if (keepMeta) {
    sampleMetas.push({
      features: feat,
      meta: {
        endYear: Math.floor(s.year),
        rsiActivated: s.rsi_activated,
        rsiQuarter: s.rsi_quarter,
        taiwanRuptured: s.taiwan_ruptured,
        capexBustCount: s.capex_bust_count,
        maxCapexDrawdown: Number(s.max_capex_drawdown.toFixed(3)),
        majorIncidents: s.major_cyber_bio_incidents,
        espionageLeaks: s.espionage_leaks,
        catastrophic: s.catastrophic_failure,
        annualSnapshots,
      },
    });
  }

  const diag = computeDiagnostics(s, params);
  const usMean = meanCapability(s.cap_us_closed);

  sumUsCap += usMean;
  sumOpenCap += diag.openMean;
  sumChinaCap += diag.chinaMean;
  sumGw += s.gw_energized;
  sumRev += s.ai_end_user_revenue_annual;
  sumCapex += s.hyperscaler_capex_annual;
  sumRoi += diag.roiCoverage;
  sumDrawdown += s.max_capex_drawdown;

  if (s.rsi_activated) milestones.rsi_activated++;
  if (s.capex_bust_count > 0) milestones.capex_bust_any++;
  if (s.max_capex_drawdown >= 0.35) milestones.severe_bust_drawdown_35pct++;
  if (s.taiwan_ruptured) milestones.taiwan_ruptured++;
  if (s.major_cyber_bio_incidents > 0) milestones.major_cyber_bio_incident++;
  if (s.espionage_leaks > 0) milestones.espionage_leak_any++;
  if (s.treaty_strength >= 0.45) milestones.treaty_meaningful++;
  if (usMean >= 6.5) milestones.broad_agi_ge_6_5++;
  if (usMean >= 8.5) milestones.asi_ge_8_5++;
  if (s.inference_share_of_compute >= 0.80) milestones.inference_saturated_80pct++;
  if (s.catastrophic_failure) milestones.catastrophic_failure++;
}

parentPort.postMessage({
  numRollouts,
  featuresFlat,
  sampleMetas,
  milestones,
  sums: {
    sumUsCap,
    sumOpenCap,
    sumChinaCap,
    sumGw,
    sumRev,
    sumCapex,
    sumRoi,
    sumDrawdown,
  },
});
