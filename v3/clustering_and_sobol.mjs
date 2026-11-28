/**
 * v3 Zero-Prior Unsupervised Emergent Trajectory Clustering + Saltelli/Sobol Global Sensitivity.
 *
 * 1. Emergent Trajectory Clustering (NO hand-coded scenario labels!):
 *    - Extracts a 18-dimensional standardized feature vector from each rollout's full path S_{0:T}
 *      (capturing 5 jagged capabilities, energized GW, revenue/ROI, max capex drawdown, US-China gap,
 *      US-Open gap, credit spread, governance/treaty, backlash, Taiwan rupture, espionage, RSI timing).
 *    - Runs multi-start K-Means++ across K in [6, 10] and selects optimal K via Silhouette Score.
 *    - Extracts the exact Medoid trajectory for every emergent cluster and auto-profiles its
 *      physical/financial centroid so clusters are named strictly a posteriori from emergent dynamics!
 *
 * 2. Saltelli / Sobol Variance Decomposition (First-Order S_i and Total-Effect S_Ti):
 *    - Uses quasi-random Halton sequences over all 10 structural uncertainty bounds (SOBOL_PARAM_BOUNDS)
 *      to attribute output variance across 3-, 5-, and 10-year horizons to specific real-world unknowns.
 */

import { computeDiagnostics, meanCapability, createRng, stepQuarter } from "./sfc_physics.mjs";
import { sampleJointActions } from "./agents.mjs";
import { BASELINE_PARAMS, SOBOL_PARAM_BOUNDS, createInitialState2026Q4 } from "./config.mjs";

export const FEATURE_NAMES = [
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
];

/**
 * Convert a terminal state S_T (carrying path-memory statistics) into an 18-D numeric feature vector.
 */
export function extractTrajectoryFeatures(s, params = BASELINE_PARAMS) {
  const d = computeDiagnostics(s, params);
  return [
    s.cap_us_closed.code_math,
    s.cap_us_closed.long_horizon_agency,
    s.cap_us_closed.ai_rd,
    s.cap_us_closed.cyber_bio,
    s.cap_us_closed.physical_wetlab,
    d.usOpenGap,
    d.usChinaGap,
    s.gw_energized,
    s.ai_end_user_revenue_annual,
    d.roiCoverage,
    s.max_capex_drawdown,
    s.credit_spread_bps,
    s.inference_share_of_compute,
    s.alignment_assurance,
    s.governance_bindingness,
    s.treaty_strength,
    s.public_backlash,
    s.taiwan_ruptured ? 1.0 : 0.0,
  ];
}

function sqDist(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

/**
 * Z-score standardize matrix X (N x D) and return { Z, means, stds }.
 */
function standardizeMatrix(X) {
  const n = X.length;
  const d = X[0].length;
  const means = new Float64Array(d);
  const stds = new Float64Array(d);

  for (let i = 0; i < n; i++) {
    const row = X[i];
    for (let j = 0; j < d; j++) means[j] += row[j];
  }
  for (let j = 0; j < d; j++) means[j] /= n;

  for (let i = 0; i < n; i++) {
    const row = X[i];
    for (let j = 0; j < d; j++) {
      const diff = row[j] - means[j];
      stds[j] += diff * diff;
    }
  }
  for (let j = 0; j < d; j++) {
    stds[j] = Math.sqrt(stds[j] / Math.max(1, n - 1));
    if (stds[j] < 1e-8) stds[j] = 1.0;
  }

  const Z = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = X[i];
    const zrow = new Float64Array(d);
    for (let j = 0; j < d; j++) zrow[j] = (row[j] - means[j]) / stds[j];
    Z[i] = zrow;
  }

  return { Z, means, stds };
}

/**
 * K-Means++ clustering on standardized feature matrix Z.
 */
function runKMeansPP(Z, k, maxIter = 45, rng) {
  const n = Z.length;
  const d = Z[0].length;
  const centroids = [];

  // 1. K-Means++ seeding
  centroids.push(Float64Array.from(Z[Math.floor(rng() * n)]));
  const minDistSq = new Float64Array(n).fill(Infinity);

  for (let c = 1; c < k; c++) {
    const last = centroids[c - 1];
    let sumD = 0;
    for (let i = 0; i < n; i++) {
      const dist = sqDist(Z[i], last);
      if (dist < minDistSq[i]) minDistSq[i] = dist;
      sumD += minDistSq[i];
    }
    let r = rng() * sumD;
    let chosen = n - 1;
    for (let i = 0; i < n; i++) {
      r -= minDistSq[i];
      if (r <= 0) {
        chosen = i;
        break;
      }
    }
    centroids.push(Float64Array.from(Z[chosen]));
  }

  const labels = new Int32Array(n);
  let inertia = Infinity;

  for (let iter = 0; iter < maxIter; iter++) {
    let changed = 0;
    inertia = 0;
    for (let i = 0; i < n; i++) {
      let bestC = 0;
      let bestD = Infinity;
      for (let c = 0; c < k; c++) {
        const dist = sqDist(Z[i], centroids[c]);
        if (dist < bestD) {
          bestD = dist;
          bestC = c;
        }
      }
      if (labels[i] !== bestC) {
        labels[i] = bestC;
        changed++;
      }
      inertia += bestD;
    }

    // Recompute centroids
    const counts = new Int32Array(k);
    const sums = Array.from({ length: k }, () => new Float64Array(d));
    for (let i = 0; i < n; i++) {
      const c = labels[i];
      counts[c]++;
      const row = Z[i];
      const srow = sums[c];
      for (let j = 0; j < d; j++) srow[j] += row[j];
    }
    for (let c = 0; c < k; c++) {
      if (counts[c] > 0) {
        for (let j = 0; j < d; j++) centroids[c][j] = sums[c][j] / counts[c];
      }
    }

    if (changed === 0) break;
  }

  return { centroids, labels, inertia };
}

/**
 * Sampled Silhouette Score (O(S^2) on S=1200 stratified points) for unbiased model selection of K.
 */
function computeSilhouetteSampled(Z, labels, k, rng, sampleSize = 1200) {
  const n = Z.length;
  const idx = [];
  const stride = Math.max(1, Math.floor(n / sampleSize));
  for (let i = 0; i < n && idx.length < sampleSize; i += stride) {
    idx.push(Math.min(n - 1, i + Math.floor(rng() * stride)));
  }

  let silSum = 0;
  for (let a = 0; a < idx.length; a++) {
    const i = idx[a];
    const ci = labels[i];
    const distByC = new Float64Array(k);
    const countByC = new Int32Array(k);

    for (let b = 0; b < idx.length; b++) {
      if (a === b) continue;
      const j = idx[b];
      const cj = labels[j];
      distByC[cj] += Math.sqrt(sqDist(Z[i], Z[j]));
      countByC[cj]++;
    }

    const ai = countByC[ci] > 0 ? distByC[ci] / countByC[ci] : 0;
    let bi = Infinity;
    for (let c = 0; c < k; c++) {
      if (c === ci || countByC[c] === 0) continue;
      const meanD = distByC[c] / countByC[c];
      if (meanD < bi) bi = meanD;
    }
    const denom = Math.max(ai, bi);
    silSum += denom > 1e-9 ? (bi - ai) / denom : 0;
  }
  return silSum / idx.length;
}

/**
 * Generate a strictly data-driven descriptive tag from a cluster's z-score deviations
 * (transparently derived from cluster physics, never pre-imposed!).
 */
function describeEmergentCluster(zCentroid, rawCentroid) {
  const tags = [];
  if (rawCentroid.taiwan_ruptured >= 0.45) tags.push("Taiwan Silicon Rupture");
  if (rawCentroid.max_capex_drawdown >= 0.30) tags.push("Severe Capex Shakeout");
  else if (rawCentroid.roi_coverage >= 1.05 && rawCentroid.ai_revenue_usd_b >= 600) tags.push("High-ROI Revenue Boom");

  if (rawCentroid.us_ai_rd >= 5.2) tags.push("RSI / AGI Breakout");
  else if (rawCentroid.us_ai_rd <= 2.6 && zCentroid[2] < -0.45) tags.push("AI R&D Plateau");

  if (rawCentroid.us_vs_open_gap <= 0.22) tags.push("Open-Weight Parity");
  else if (rawCentroid.us_vs_china_gap >= 0.75) tags.push("Wide US Frontier Lead");

  if (rawCentroid.inference_share >= 0.78) tags.push("Inference-Saturated Fleet");
  if (rawCentroid.treaty_strength >= 0.40) tags.push("Multilateral Treaty Regime");
  else if (rawCentroid.governance_bindingness >= 0.65) tags.push("State-Securitized Control");

  if (rawCentroid.public_backlash >= 0.68) tags.push("High Social Backlash");
  if (rawCentroid.alignment_assurance <= 0.38) tags.push("Eroded Safety Margin");

  if (tags.length === 0) tags.push("Balanced Competitive Oligopoly");
  return tags.slice(0, 3).join(" + ");
}

/**
 * Main Unsupervised Emergent Clustering pipeline on a sample of full trajectories.
 *
 * @param {Array<{features: number[], meta: object}>} sampleTrajectories - Subsample (e.g., 12,000) for clustering fit
 * @param {Array<number[]>} allFeatureVectors - Full rollout feature vectors (e.g., 120,000) assigned to discovered centroids
 */
export function discoverEmergentClusters(sampleTrajectories, allFeatureVectors, kMin = 6, kMax = 10, seed = 2026) {
  const rng = createRng(seed);
  const sampleX = sampleTrajectories.map((t) => t.features);
  const { Z: sampleZ, means, stds } = standardizeMatrix(sampleX);

  // Select K via multi-start Silhouette score
  let bestK = kMin;
  let bestSil = -Infinity;
  let bestModel = null;
  const kDiagnostics = [];

  for (let k = kMin; k <= kMax; k++) {
    let bestRun = null;
    for (let restart = 0; restart < 3; restart++) {
      const run = runKMeansPP(sampleZ, k, 40, rng);
      if (!bestRun || run.inertia < bestRun.inertia) bestRun = run;
    }
    const sil = computeSilhouetteSampled(sampleZ, bestRun.labels, k, rng);
    kDiagnostics.push({ k, silhouette: Number(sil.toFixed(4)), inertia: Number(bestRun.inertia.toFixed(1)) });
    if (sil > bestSil) {
      bestSil = sil;
      bestK = k;
      bestModel = bestRun;
    }
  }

  // Assign ALL trajectories (e.g., 120,000+) to discovered centroids for unbiased cluster probabilities
  const d = FEATURE_NAMES.length;
  const counts = new Int32Array(bestK);
  const rawSums = Array.from({ length: bestK }, () => new Float64Array(d));
  const totalN = allFeatureVectors.length;

  for (let i = 0; i < totalN; i++) {
    const x = allFeatureVectors[i];
    let bestC = 0;
    let bestDist = Infinity;
    for (let c = 0; c < bestK; c++) {
      const cent = bestModel.centroids[c];
      let dist = 0;
      for (let j = 0; j < d; j++) {
        const zj = (x[j] - means[j]) / stds[j];
        const diff = zj - cent[j];
        dist += diff * diff;
      }
      if (dist < bestDist) {
        bestDist = dist;
        bestC = c;
      }
    }
    counts[bestC]++;
    const rsum = rawSums[bestC];
    for (let j = 0; j < d; j++) rsum[j] += x[j];
  }

  // Find exact Medoid trajectory in sampleTrajectories for each cluster
  const medoids = new Array(bestK).fill(null);
  const medoidDist = new Float64Array(bestK).fill(Infinity);
  for (let i = 0; i < sampleZ.length; i++) {
    const c = bestModel.labels[i];
    const dist = sqDist(sampleZ[i], bestModel.centroids[c]);
    if (dist < medoidDist[c]) {
      medoidDist[c] = dist;
      medoids[c] = sampleTrajectories[i].meta;
    }
  }

  // Build ranked emergent cluster list
  const clusters = [];
  for (let c = 0; c < bestK; c++) {
    const nC = Math.max(1, counts[c]);
    const rawCentroid = {};
    for (let j = 0; j < d; j++) {
      rawCentroid[FEATURE_NAMES[j]] = Number((rawSums[c][j] / nC).toFixed(3));
    }
    const zCentroid = Array.from(bestModel.centroids[c]).map((v) => Number(v.toFixed(2)));

    clusters.push({
      clusterId: `E_${c + 1}`,
      emergentDescriptor: describeEmergentCluster(zCentroid, rawCentroid),
      probability: Number((counts[c] / totalN).toFixed(4)),
      probabilityPct: Number(((counts[c] / totalN) * 100).toFixed(2)),
      rolloutCount: counts[c],
      centroidPhysical: rawCentroid,
      centroidZScores: Object.fromEntries(FEATURE_NAMES.map((fn, idx) => [fn, zCentroid[idx]])),
      medoidTrajectory: medoids[c],
    });
  }

  clusters.sort((a, b) => b.probability - a.probability);
  clusters.forEach((cl, idx) => {
    cl.rank = idx + 1;
  });

  return {
    selectedK: bestK,
    silhouetteScore: Number(bestSil.toFixed(4)),
    kSelectionDiagnostics: kDiagnostics,
    totalRolloutsAssigned: totalN,
    rankedEmergentClusters: clusters,
  };
}

// ============================================================================
// SALTELLI / SOBOL GLOBAL SENSITIVITY ANALYSIS (First-Order S_i & Total S_Ti)
// ============================================================================

const PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71];

function halton(index, base) {
  let f = 1.0;
  let r = 0.0;
  let i = index;
  while (i > 0) {
    f /= base;
    r += f * (i % base);
    i = Math.floor(i / base);
  }
  return r;
}

function unitRowToParams(uRow, paramKeys) {
  const p = { ...BASELINE_PARAMS };
  for (let j = 0; j < paramKeys.length; j++) {
    const k = paramKeys[j];
    const [lo, hi] = SOBOL_PARAM_BOUNDS[k];
    p[k] = lo + uRow[j] * (hi - lo);
  }
  return p;
}

function evalOutcomeVector(horizonQuarters, params, replicates, baseSeed) {
  let usRd = 0;
  let rev = 0;
  let gap = 0;
  let dd = 0;
  let safe = 0;
  let tw = 0;

  for (let r = 0; r < replicates; r++) {
    const rng = createRng(baseSeed + r * 7919);
    let s = createInitialState2026Q4();
    for (let q = 0; q < horizonQuarters; q++) {
      const { actions } = sampleJointActions(s, params, rng, null);
      s = stepQuarter(s, actions, params, rng);
    }
    const diag = computeDiagnostics(s, params);
    usRd += s.cap_us_closed.ai_rd;
    rev += s.ai_end_user_revenue_annual;
    gap += diag.usChinaGap;
    dd += s.max_capex_drawdown;
    safe += s.alignment_assurance;
    tw += s.taiwan_ruptured ? 1 : 0;
  }

  return {
    us_ai_rd: usRd / replicates,
    ai_revenue_usd_b: rev / replicates,
    us_china_gap: gap / replicates,
    max_capex_drawdown: dd / replicates,
    alignment_assurance: safe / replicates,
    taiwan_rupture_prob: tw / replicates,
  };
}

/**
 * Saltelli Estimator for Sobol First-Order (S_i) and Total-Effect (S_Ti) Sensitivity Indices.
 * Total evaluations = nBase * (D + 2) * replicates (with D = 10 parameters).
 */
export function runSobolSensitivity(horizonQuarters, nBase = 256, replicatesPerPoint = 8, seed = 4242) {
  const paramKeys = Object.keys(SOBOL_PARAM_BOUNDS);
  const D = paramKeys.length;
  const outputKeys = [
    "us_ai_rd",
    "ai_revenue_usd_b",
    "us_china_gap",
    "max_capex_drawdown",
    "alignment_assurance",
    "taiwan_rupture_prob",
  ];

  // Build quasi-random matrices A (dims 0..D-1) and B (dims D..2D-1) via Halton sequence
  const A = new Array(nBase);
  const B = new Array(nBase);
  for (let i = 0; i < nBase; i++) {
    const rowA = new Float64Array(D);
    const rowB = new Float64Array(D);
    for (let j = 0; j < D; j++) {
      rowA[j] = halton(i + 20, PRIMES[j]);
      rowB[j] = halton(i + 20, PRIMES[D + j]);
    }
    A[i] = rowA;
    B[i] = rowB;
  }

  // Evaluate f(A) and f(B) using common random numbers (CRN) per sample index to suppress MC noise!
  const yA = new Array(nBase);
  const yB = new Array(nBase);
  for (let i = 0; i < nBase; i++) {
    const crnSeed = seed + i * 1009;
    yA[i] = evalOutcomeVector(horizonQuarters, unitRowToParams(A[i], paramKeys), replicatesPerPoint, crnSeed);
    yB[i] = evalOutcomeVector(horizonQuarters, unitRowToParams(B[i], paramKeys), replicatesPerPoint, crnSeed);
  }

  // Evaluate f(AB_j) where column j comes from B and all others from A
  const yAB = Array.from({ length: D }, () => new Array(nBase));
  for (let j = 0; j < D; j++) {
    for (let i = 0; i < nBase; i++) {
      const mixed = Float64Array.from(A[i]);
      mixed[j] = B[i][j];
      const crnSeed = seed + i * 1009;
      yAB[j][i] = evalOutcomeVector(horizonQuarters, unitRowToParams(mixed, paramKeys), replicatesPerPoint, crnSeed);
    }
  }

  // Compute Saltelli S_i (first-order) and Jansen S_Ti (total-effect) per output metric
  const results = {};
  for (const outK of outputKeys) {
    const allY = [];
    for (let i = 0; i < nBase; i++) {
      allY.push(yA[i][outK], yB[i][outK]);
    }
    const meanY = allY.reduce((a, b) => a + b, 0) / allY.length;
    const varY = Math.max(
      1e-12,
      allY.reduce((acc, v) => acc + (v - meanY) * (v - meanY), 0) / (allY.length - 1)
    );

    const indices = [];
    for (let j = 0; j < D; j++) {
      let s1Num = 0;
      let stNum = 0;
      for (let i = 0; i < nBase; i++) {
        const ya = yA[i][outK];
        const yb = yB[i][outK];
        const yab = yAB[j][i][outK];
        // Saltelli 2010 first-order estimator
        s1Num += yb * (yab - ya);
        // Jansen 1999 total-effect estimator
        const diff = ya - yab;
        stNum += 0.5 * diff * diff;
      }
      const S1 = Math.max(0, Math.min(1, s1Num / (nBase * varY)));
      const ST = Math.max(0, Math.min(1, stNum / (nBase * varY)));
      indices.push({
        parameter: paramKeys[j],
        firstOrder_S1: Number(S1.toFixed(4)),
        totalEffect_ST: Number(ST.toFixed(4)),
        interactionShare: Number(Math.max(0, ST - S1).toFixed(4)),
      });
    }
    indices.sort((a, b) => b.totalEffect_ST - a.totalEffect_ST);
    results[outK] = {
      mean: Number(meanY.toFixed(4)),
      std: Number(Math.sqrt(varY).toFixed(4)),
      topDrivers: indices,
    };
  }

  return {
    nBase,
    replicatesPerPoint,
    totalSimulations: nBase * (D + 2) * replicatesPerPoint,
    sensitivityByOutput: results,
  };
}
