/**
 * v3 Multi-Agent Strategic MCTS + Rare-Event Multilevel Subset Simulation (Au & Beck).
 *
 * 1. Strategic MCTS:
 *    Instead of passive random-event branching, MCTS searches over annual strategic regime forks
 *    (joint strategic stances of US Labs, China Stack, Capital Markets, and US Gov) using PUCT,
 *    while quarterly SFC physics & QRE rival responses resolve inside each branch.
 *    Computes counterfactual outcome shifts and ranks the highest-leverage "critical forks".
 *
 * 2. Rare-Event Multilevel Subset Simulation:
 *    Estimates low-probability tails (0.1% - 5%) with low variance via nested conditional levels:
 *      P(G(X) >= L_final) = P(G >= L_1) * prod_{m=2..M} P(G >= L_m | G >= L_{m-1})
 *    using trajectory perturbation / Metropolis-Hastings resampling on underlying innovation seeds.
 */

import {
  createRng,
  cloneState,
  stepQuarter,
  computeDiagnostics,
  meanCapability,
} from "./sfc_physics.mjs";
import { sampleJointActions, computeAgentActionDists } from "./agents.mjs";
import { createInitialState2026Q4 } from "./config.mjs";

/**
 * High-leverage strategic macro-forks searched by MCTS at annual decision epochs.
 * Each fork represents a concrete strategic coalition posture override held for 4 quarters,
 * while non-overridden actors best-respond endogenously via QRE!
 */
export const STRATEGIC_FORKS = [
  {
    id: "us_all_in_rsi",
    label: "US Labs Aggressive RSI + Market Leverage",
    overrides: { us_closed: "aggressive_rsi_scale", capital_markets: "supercycle_leverage" },
  },
  {
    id: "us_secret_overhang",
    label: "US Labs Secret Internal Hoard + NatSec Co-Option",
    overrides: { us_closed: "secret_internal_hoard", us_gov: "national_security_cooption" },
  },
  {
    id: "market_credit_freeze",
    label: "Wall Street Credit Freeze + Inference Monetization Pivot",
    overrides: { capital_markets: "credit_freeze_deleveraging", us_closed: "inference_monetization_pivot" },
  },
  {
    id: "open_weight_blitz",
    label: "Open-Weight Efficiency Dump + China Soft-Power Push",
    overrides: { open_disruptors: "efficiency_open_dump", china_stack: "open_weight_softpower" },
  },
  {
    id: "china_silicon_espionage",
    label: "China Domestic Fab Blitz + Weight Exfiltration Push",
    overrides: { china_stack: "espionage_and_arbitrage", us_gov: "targeted_export_and_cyber_rules" },
  },
  {
    id: "china_taiwan_coercion",
    label: "Beijing Rare-Earth / Taiwan Coercion Escalation",
    overrides: { china_stack: "rare_earth_or_taiwan_coercion", us_gov: "national_security_cooption" },
  },
  {
    id: "safety_treaty_push",
    label: "US Safety-Gated Scaling + Binding Compute Licensing/Treaty",
    overrides: { us_closed: "safety_gated_scale", us_gov: "binding_compute_licensing_and_treaty" },
  },
  {
    id: "gulf_allied_infra_surge",
    label: "Allied Fab Expansion + Gulf Sovereign Capital Bridge",
    overrides: { middle_powers: "gulf_sovereign_capital_bridge", capital_markets: "supercycle_leverage" },
  },
];

/**
 * Compute endogenous prior probability of a strategic fork given QRE actor utilities at state S.
 */
function forkPriorProbability(state, fork, params) {
  const dists = computeAgentActionDists(state, params);
  let p = 1.0;
  for (const [agent, forcedAction] of Object.entries(fork.overrides)) {
    const { utilities, beta } = dists[agent];
    const keys = Object.keys(utilities);
    let maxU = -Infinity;
    for (const k of keys) if (utilities[k] > maxU) maxU = utilities[k];
    let denom = 0;
    for (const k of keys) denom += Math.exp(beta * (utilities[k] - maxU));
    const prob = Math.exp(beta * (utilities[forcedAction] - maxU)) / denom;
    p *= Math.max(1e-4, prob);
  }
  return p;
}

class StrategicMCTSNode {
  constructor(state, depthYears, parent = null, fork = null, prior = 1.0) {
    this.state = state;
    this.depthYears = depthYears;
    this.parent = parent;
    this.fork = fork;
    this.prior = prior;
    this.visits = 0;
    this.valueSum = 0;
    this.outcomeSums = {
      usMeanCap: 0,
      usChinaGap: 0,
      revenue: 0,
      maxDrawdown: 0,
      taiwan: 0,
      catastrophic: 0,
      rsi: 0,
      treaty: 0,
    };
    this.children = new Map();
  }
}

/**
 * Run Multi-Agent Strategic MCTS for a given horizon (in quarters, must be multiple of 4).
 * Returns top strategic forks, counterfactual outcome tables, and deepest explored strategic lines.
 */
export function runStrategicMCTS(horizonQuarters, params, iterations = 12000, seed = 777) {
  const rng = createRng(seed);
  const maxDepthYears = Math.min(4, Math.floor(horizonQuarters / 4)); // Strategic tree depth up to 4 decision years
  const root = new StrategicMCTSNode(createInitialState2026Q4(), 0);

  // Expand root with all strategic forks normalized by QRE prior
  function expandNode(node) {
    let sumP = 0;
    const raw = STRATEGIC_FORKS.map((f) => {
      const p = forkPriorProbability(node.state, f, params);
      sumP += p;
      return { f, p };
    });
    for (const { f, p } of raw) {
      // Representative deterministic-mean transition seed per child expansion (re-sampled on rollouts)
      let st = cloneState(node.state);
      for (let q = 0; q < 4; q++) {
        const { actions } = sampleJointActions(st, params, rng, f.overrides);
        st = stepQuarter(st, actions, params, rng);
      }
      node.children.set(f.id, new StrategicMCTSNode(st, node.depthYears + 1, node, f, p / sumP));
    }
  }

  expandNode(root);
  const cPuct = 1.45;

  for (let it = 0; it < iterations; it++) {
    let node = root;
    const pathNodes = [node];

    // 1. PUCT Selection
    while (node.depthYears < maxDepthYears && node.children.size > 0) {
      const sqrtN = Math.sqrt(node.visits + 1);
      let best = null;
      let bestScore = -Infinity;
      for (const child of node.children.values()) {
        const q = child.visits > 0 ? child.valueSum / child.visits : 0.5;
        const u = cPuct * Math.pow(child.prior, 0.55) * (sqrtN / (1 + child.visits));
        const sc = q + u;
        if (sc > bestScore) {
          bestScore = sc;
          best = child;
        }
      }
      node = best;
      pathNodes.push(node);

      // Expand deeper once node has enough visits
      if (node.depthYears < maxDepthYears && node.children.size === 0 && node.visits >= 25) {
        expandNode(node);
      }
    }

    // 2. Stochastic Rollout from selected strategic path to full horizon
    let sim = cloneState(root.state);
    // Replay chosen strategic overrides stochastically so variance inside strategic branches is true!
    for (let d = 1; d < pathNodes.length; d++) {
      const ov = pathNodes[d].fork.overrides;
      for (let q = 0; q < 4; q++) {
        const { actions } = sampleJointActions(sim, params, rng, ov);
        sim = stepQuarter(sim, actions, params, rng);
      }
    }
    const remainingQuarters = horizonQuarters - (pathNodes.length - 1) * 4;
    for (let q = 0; q < remainingQuarters; q++) {
      const { actions } = sampleJointActions(sim, params, rng, null);
      sim = stepQuarter(sim, actions, params, rng);
    }

    // 3. Evaluate strategic informativeness / leverage reward
    const diag = computeDiagnostics(sim, params);
    // Value combines plausibility + strategic regime divergence (rewards exploring forks with real impact)
    const strategicSignal =
      0.35 +
      0.15 * Math.min(2.0, Math.abs(diag.usChinaGap)) +
      0.15 * sim.max_capex_drawdown +
      0.20 * (sim.rsi_activated ? 1 : 0) +
      0.20 * (sim.taiwan_ruptured ? 1 : 0) +
      0.15 * sim.treaty_strength;

    // 4. Backpropagate both reward and counterfactual terminal statistics
    for (const pn of pathNodes) {
      pn.visits++;
      pn.valueSum += strategicSignal;
      pn.outcomeSums.usMeanCap += diag.usMean;
      pn.outcomeSums.usChinaGap += diag.usChinaGap;
      pn.outcomeSums.revenue += sim.ai_end_user_revenue_annual;
      pn.outcomeSums.maxDrawdown += sim.max_capex_drawdown;
      pn.outcomeSums.taiwan += sim.taiwan_ruptured ? 1 : 0;
      pn.outcomeSums.catastrophic += sim.catastrophic_failure ? 1 : 0;
      pn.outcomeSums.rsi += sim.rsi_activated ? 1 : 0;
      pn.outcomeSums.treaty += sim.treaty_strength >= 0.45 ? 1 : 0;
    }
  }

  // Summarize Year-1 Counterfactual Strategic Fork Impact Table
  const rootBase = {
    usMeanCap: root.outcomeSums.usMeanCap / root.visits,
    usChinaGap: root.outcomeSums.usChinaGap / root.visits,
    revenue: root.outcomeSums.revenue / root.visits,
    maxDrawdown: root.outcomeSums.maxDrawdown / root.visits,
    taiwan: root.outcomeSums.taiwan / root.visits,
    catastrophic: root.outcomeSums.catastrophic / root.visits,
    rsi: root.outcomeSums.rsi / root.visits,
    treaty: root.outcomeSums.treaty / root.visits,
  };

  const forkAnalysis = [...root.children.values()]
    .map((c) => {
      const n = Math.max(1, c.visits);
      const stats = {
        usMeanCap: Number((c.outcomeSums.usMeanCap / n).toFixed(3)),
        usChinaGap: Number((c.outcomeSums.usChinaGap / n).toFixed(3)),
        revenueUsdB: Number((c.outcomeSums.revenue / n).toFixed(1)),
        maxDrawdownPct: Number(((c.outcomeSums.maxDrawdown / n) * 100).toFixed(1)),
        taiwanPct: Number(((c.outcomeSums.taiwan / n) * 100).toFixed(2)),
        catastrophicPct: Number(((c.outcomeSums.catastrophic / n) * 100).toFixed(2)),
        rsiPct: Number(((c.outcomeSums.rsi / n) * 100).toFixed(1)),
        treatyPct: Number(((c.outcomeSums.treaty / n) * 100).toFixed(1)),
      };
      // Leverage score: L2 shift from baseline mean across normalized key outcomes
      const leverage = Math.sqrt(
        Math.pow((stats.usMeanCap - rootBase.usMeanCap) / 0.8, 2) +
          Math.pow((stats.usChinaGap - rootBase.usChinaGap) / 0.4, 2) +
          Math.pow((stats.maxDrawdownPct / 100 - rootBase.maxDrawdown) / 0.15, 2) +
          Math.pow((stats.taiwanPct / 100 - rootBase.taiwan) / 0.10, 2) +
          Math.pow((stats.rsiPct / 100 - rootBase.rsi) / 0.20, 2)
      );
      return {
        forkId: c.fork.id,
        label: c.fork.label,
        qrePriorPct: Number((c.prior * 100).toFixed(2)),
        mctsVisits: c.visits,
        strategicLeverageIndex: Number(leverage.toFixed(3)),
        conditionalOutcomes: stats,
      };
    })
    .sort((a, b) => b.strategicLeverageIndex - a.strategicLeverageIndex);

  return {
    iterations,
    maxDepthYears,
    baselineExpectations: {
      usMeanCap: Number(rootBase.usMeanCap.toFixed(3)),
      usChinaGap: Number(rootBase.usChinaGap.toFixed(3)),
      revenueUsdB: Number(rootBase.revenue.toFixed(1)),
      maxDrawdownPct: Number((rootBase.maxDrawdown * 100).toFixed(1)),
      taiwanPct: Number((rootBase.taiwan * 100).toFixed(2)),
      catastrophicPct: Number((rootBase.catastrophic * 100).toFixed(2)),
      rsiPct: Number((rootBase.rsi * 100).toFixed(1)),
      treatyPct: Number((rootBase.treaty * 100).toFixed(1)),
    },
    criticalStrategicForks: forkAnalysis,
  };
}

// ============================================================================
// RARE-EVENT MULTILEVEL SUBSET SIMULATION (Au & Beck Splitting)
// ============================================================================

/**
 * Deterministic replay of a trajectory driven by a fixed array of per-quarter uniform random draws.
 * Enables Markov-Chain Monte Carlo (Metropolis-Hastings) perturbation of trajectories inside
 * conditional rare-event subsets!
 */
function replayTrajectoryFromNoise(horizonQuarters, params, noiseMatrix) {
  let s = createInitialState2026Q4();
  for (let q = 0; q < horizonQuarters; q++) {
    const row = noiseMatrix[q];
    let idx = 0;
    const stepRng = () => {
      const v = row[idx % row.length];
      idx++;
      return v;
    };
    const { actions } = sampleJointActions(s, params, stepRng, null);
    s = stepQuarter(s, actions, params, stepRng);
  }
  return s;
}

function createNoiseMatrix(horizonQuarters, cols, rng) {
  const m = new Array(horizonQuarters);
  for (let q = 0; q < horizonQuarters; q++) {
    const row = new Float64Array(cols);
    for (let c = 0; c < cols; c++) row[c] = Math.max(1e-9, Math.min(1 - 1e-9, rng()));
    m[q] = row;
  }
  return m;
}

function perturbNoiseMatrix(base, proposalRate, rng) {
  const m = new Array(base.length);
  for (let q = 0; q < base.length; q++) {
    const src = base[q];
    const row = new Float64Array(src.length);
    for (let c = 0; c < src.length; c++) {
      // Independent refresh with probability proposalRate (reversible Metropolis-Hastings kernel!)
      row[c] = rng() < proposalRate ? Math.max(1e-9, Math.min(1 - 1e-9, rng())) : src[c];
    }
    m[q] = row;
  }
  return m;
}

/**
 * Tail Event Performance Functions G(S_T): Event occurs iff G(S_T) >= 1.0.
 * Continuous graded score allows Subset Simulation to climb nested intermediate thresholds!
 */
export const RARE_TAIL_DEFINITIONS = {
  catastrophic_alignment_or_bio: {
    label: "Catastrophic Alignment / Bio-Cyber Loss-of-Control",
    score: (s) => {
      if (s.catastrophic_failure) return 1.25;
      const capScore = Math.max(0, (Math.max(s.cap_us_closed.ai_rd, s.cap_us_closed.cyber_bio) - 2.0) / 4.8);
      const riskScore = Math.max(0, (0.75 - s.alignment_assurance) / 0.55);
      return Math.min(0.99, 0.52 * capScore + 0.48 * riskScore);
    },
  },
  unipolar_asi_escape: {
    label: "Unipolar Superintelligence Breakout (US Cap >= 8.0 & Lead >= 1.2)",
    score: (s) => {
      const us = meanCapability(s.cap_us_closed);
      const ch = meanCapability(s.cap_china_sovereign);
      const lead = us - ch;
      if (us >= 8.0 && lead >= 1.2) return 1.0 + 0.1 * (us - 8.0);
      return Math.min(0.99, 0.65 * (us / 8.0) + 0.35 * Math.max(0, lead / 1.2));
    },
  },
  systemic_credit_collapse: {
    label: "Systemic AI Credit Collapse (Capex Drawdown >= 55% & Spread >= 600bps)",
    score: (s) => {
      if (s.max_capex_drawdown >= 0.55 && s.credit_spread_bps >= 600) return 1.15;
      return Math.min(0.99, 0.58 * (s.max_capex_drawdown / 0.55) + 0.42 * (s.credit_spread_bps / 600));
    },
  },
  taiwan_kinetic_rupture: {
    label: "Acute Taiwan Silicon Supply-Chain Rupture",
    score: (s) => {
      if (s.taiwan_ruptured) return 1.20;
      return Math.min(0.99, 0.60 * (s.geopol_tension / 1.4) + 0.40 * (s.hawkes_geopol / 0.18));
    },
  },
};

/**
 * Run Au & Beck Multilevel Subset Simulation for a rare tail definition.
 *
 * @param {number} horizonQuarters
 * @param {object} params
 * @param {string} tailKey
 * @param {number} nPerLevel - Samples per subset level (e.g., 2000)
 * @param {number} p0        - Conditional quantile per level (default 0.20 => 5x zoom per level)
 * @param {number} maxLevels - Maximum nested levels (default 5 => resolution down to ~3e-4)
 */
export function runSubsetSimulation(
  horizonQuarters,
  params,
  tailKey,
  nPerLevel = 2000,
  p0 = 0.2,
  maxLevels = 5,
  seed = 31415
) {
  const def = RARE_TAIL_DEFINITIONS[tailKey];
  const rng = createRng(seed);
  const noiseCols = 32; // Uniform draws per quarter

  // Level 0: Direct Monte Carlo
  let pool = new Array(nPerLevel);
  for (let i = 0; i < nPerLevel; i++) {
    const noise = createNoiseMatrix(horizonQuarters, noiseCols, rng);
    const st = replayTrajectoryFromNoise(horizonQuarters, params, noise);
    pool[i] = { noise, score: def.score(st) };
  }

  let probEstimate = 1.0;
  let levelsUsed = 0;
  const levelThresholds = [];

  for (let lvl = 0; lvl < maxLevels; lvl++) {
    levelsUsed = lvl + 1;
    pool.sort((a, b) => b.score - a.score);

    // Count exact hits >= 1.0
    let hits = 0;
    for (let i = 0; i < nPerLevel; i++) {
      if (pool[i].score >= 1.0) hits++;
      else break;
    }

    const nKeep = Math.max(10, Math.floor(nPerLevel * p0));
    const threshold = pool[nKeep - 1].score;
    levelThresholds.push(Number(threshold.toFixed(4)));

    if (threshold >= 1.0 || lvl === maxLevels - 1) {
      probEstimate *= hits / nPerLevel;
      break;
    }

    probEstimate *= nKeep / nPerLevel;

    // Resample next level via Metropolis-Hastings chains starting from top nKeep seeds
    const seeds = pool.slice(0, nKeep);
    const chainLen = Math.floor(nPerLevel / nKeep);
    const nextPool = [];

    for (let sIdx = 0; sIdx < nKeep; sIdx++) {
      let current = seeds[sIdx];
      nextPool.push(current);
      for (let step = 1; step < chainLen; step++) {
        const candNoise = perturbNoiseMatrix(current.noise, 0.25, rng);
        const candState = replayTrajectoryFromNoise(horizonQuarters, params, candNoise);
        const candScore = def.score(candState);
        if (candScore >= threshold) {
          current = { noise: candNoise, score: candScore };
        }
        nextPool.push(current);
      }
    }
    while (nextPool.length < nPerLevel) nextPool.push(seeds[nextPool.length % nKeep]);
    pool = nextPool;
  }

  return {
    tailKey,
    label: def.label,
    probability: Number(probEstimate.toFixed(6)),
    probabilityPct: Number((probEstimate * 100).toFixed(3)),
    levelsUsed,
    levelThresholds,
  };
}
