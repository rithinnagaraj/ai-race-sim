/**
 * v3 Multi-Agent Bounded-Rationality Game-Theoretic Layer (Quantal Response Equilibrium).
 *
 * Six distinct strategic actors observe the current physical/financial/geopolitical state S_t
 * and choose quarterly strategic moves via softmax expected-utility maximization (QRE),
 * replacing passive exogenous dice rolls with endogenous strategic counter-moves.
 *
 * Also supports action overrides so Multi-Agent MCTS (mcts_strategic.mjs) can branch explicitly
 * over concrete strategic choices of any actor or coalition.
 */

import { computeDiagnostics } from "./sfc_physics.mjs";

export const AGENT_ACTION_SPACE = {
  us_closed: [
    "aggressive_rsi_scale",
    "safety_gated_scale",
    "inference_monetization_pivot",
    "secret_internal_hoard",
  ],
  open_disruptors: [
    "efficiency_open_dump",
    "hybrid_closed_flagship",
    "edge_local_optimize",
  ],
  china_stack: [
    "domestic_fab_blitz",
    "open_weight_softpower",
    "espionage_and_arbitrage",
    "rare_earth_or_taiwan_coercion",
  ],
  capital_markets: [
    "supercycle_leverage",
    "capex_discipline",
    "credit_freeze_deleveraging",
  ],
  us_gov: [
    "deregulate_accelerate",
    "targeted_export_and_cyber_rules",
    "national_security_cooption",
    "binding_compute_licensing_and_treaty",
  ],
  middle_powers: [
    "allied_supply_expansion",
    "gulf_sovereign_capital_bridge",
    "eu_regulatory_friction",
    "hedge_neutrality",
  ],
};

function softmaxSample(utilities, beta, rng) {
  const keys = Object.keys(utilities);
  let maxU = -Infinity;
  for (const k of keys) if (utilities[k] > maxU) maxU = utilities[k];

  const probs = {};
  let sum = 0;
  for (const k of keys) {
    const w = Math.exp(beta * (utilities[k] - maxU));
    probs[k] = w;
    sum += w;
  }
  for (const k of keys) probs[k] /= sum;

  const r = rng();
  let acc = 0;
  let lastK = keys[keys.length - 1];
  for (const k of keys) {
    acc += probs[k];
    if (r <= acc) return { action: k, prob: probs[k], probs };
  }
  return { action: lastK, prob: probs[lastK], probs };
}

/**
 * Compute Quantal Response Equilibrium (QRE) action distributions for all 6 strategic actors.
 * Each actor's utility reflects its real-world institutional incentives.
 */
export function computeAgentActionDists(s, params) {
  const d = computeDiagnostics(s, params);

  // 1. US CLOSED FRONTIER LABS (Anthropic, OpenAI, Google DeepMind)
  // Incentives: maintain frontier moat vs China/open, justify IPO/capex revenue, avoid catastrophic liability
  const uUsClosed = {
    aggressive_rsi_scale:
      0.55 +
      0.85 * Math.max(0, 0.45 - d.usChinaGap) + // racing pressure if China is close
      0.45 * (d.roiCoverage > 0.75 ? 1 : 0) -
      0.70 * Math.max(0, s.credit_spread_bps - 320) / 250 -
      0.50 * s.governance_bindingness,

    safety_gated_scale:
      0.20 +
      0.90 * Math.max(0, 0.55 - s.alignment_assurance) +
      0.55 * Math.min(2, s.major_cyber_bio_incidents) +
      0.65 * s.governance_bindingness +
      0.35 * s.treaty_strength,

    inference_monetization_pivot:
      0.30 +
      1.15 * Math.max(0, 0.78 - d.roiCoverage) + // Wall Street forces monetization when ROI lags
      0.60 * Math.max(0, s.credit_spread_bps - 260) / 200 +
      0.45 * s.enterprise_adoption_frac,

    secret_internal_hoard:
      -0.10 +
      0.75 * (s.rsi_activated ? 1 : 0) +
      0.65 * Math.max(0, s.cap_us_closed.ai_rd - 2.6) * 0.4 +
      0.55 * Math.max(0, s.geopol_tension - 0.55) -
      0.50 * s.treaty_strength,
  };

  // 2. OPEN-WEIGHT DISRUPTORS (DeepSeek, Moonshot/Kimi, Meta, Mistral, OSS ecosystem)
  // Incentives: commoditize closed API moat, win developer/edge distribution, survive compute scarcity
  const uOpen = {
    efficiency_open_dump:
      0.60 +
      0.80 * Math.max(0, d.usOpenGap) +
      0.55 * Math.max(0, 1.0 - d.powerAdequacy) + // scarcity rewards efficiency
      0.30 * (params.algo_efficiency_rate - 1.8) -
      0.65 * (s.governance_bindingness > 0.72 ? 1 : 0),

    hybrid_closed_flagship:
      0.40 +
      0.75 * (s.cap_open_global.code_math > 2.5 ? 1 : 0) + // monetizing top models (like Qwen4-Max/Muse)
      0.55 * s.governance_bindingness,

    edge_local_optimize:
      0.25 +
      0.70 * Math.max(0, s.electricity_price_index - 1.08) +
      0.60 * s.enterprise_adoption_frac +
      0.50 * (s.taiwan_ruptured ? 1 : 0),
  };

  // 3. CHINA STATE + TECH STACK (Beijing, Huawei, SMIC, Alibaba, DeepSeek, Kimi)
  // Incentives: neutralize US silicon chokepoints, close AGI gap, expand Global South AI sphere
  const uChina = {
    domestic_fab_blitz:
      0.65 +
      0.85 * s.export_control_strictness +
      0.65 * Math.max(0, 0.35 - s.wafer_china_domestic) +
      0.45 * (s.taiwan_ruptured ? 1 : 0),

    open_weight_softpower:
      0.55 +
      0.70 * Math.max(0, 0.70 - d.usChinaGap) +
      0.45 * (s.geopol_tension < 0.85 ? 1 : 0),

    espionage_and_arbitrage:
      0.15 +
      0.95 * Math.max(0, d.usChinaGap - 0.25) +
      0.85 * s.us_internal_overhang +
      0.45 * (s.rsi_activated ? 1 : 0) -
      0.55 * s.us_infosec_hardening,

    rare_earth_or_taiwan_coercion:
      -0.85 +
      1.15 * Math.max(0, s.geopol_tension - 0.65) +
      0.85 * Math.max(0, d.usChinaGap - 0.65) + // strategic desperation if falling far behind in AGI
      0.55 * (s.rsi_activated ? 1 : 0) -
      0.90 * s.treaty_strength -
      (s.taiwan_ruptured ? 1.20 : 0),
  };

  // 4. HYPERSCALERS & CAPITAL MARKETS (Microsoft, Amazon, Oracle, Bond/Equity Markets, Neoclouds)
  // Incentives: earn >12% return on capital, avoid balance-sheet ruin, don't miss platform shift
  const uMarkets = {
    supercycle_leverage:
      0.35 +
      1.35 * Math.max(0, d.roiCoverage - 0.65) +
      0.60 * (s.rsi_activated ? 1 : 0) +
      0.45 * (d.hyperscalerNetFcf > 0 ? 1 : 0) -
      1.20 * Math.max(0, s.credit_spread_bps - 260) / 250 -
      0.85 * Math.max(0, d.leverageRatio - 0.95) * params.credit_crunch_sensitivity,

    capex_discipline:
      0.45 +
      0.85 * Math.max(0, 0.80 - d.roiCoverage) +
      0.55 * Math.max(0, d.leverageRatio - 0.70),

    credit_freeze_deleveraging:
      -0.55 +
      1.55 * Math.max(0, 0.58 - d.roiCoverage) * params.credit_crunch_sensitivity +
      1.35 * Math.max(0, s.credit_spread_bps - 310) / 220 +
      0.85 * Math.max(0, -s.macro_output_gap * 30) +
      0.80 * (s.taiwan_ruptured ? 1 : 0),
  };

  // 5. US FEDERAL & STATE REGULATORS / NATIONAL SECURITY APPARATUS
  // Incentives: maintain US competitiveness, prevent domestic cyber/bio/labor crisis, respond to voters
  const uUsGov = {
    deregulate_accelerate:
      0.30 +
      0.95 * s.us_political_stance +
      0.45 * Math.max(0, 0.45 - d.usChinaGap) -
      0.85 * Math.min(2, s.major_cyber_bio_incidents) -
      0.70 * Math.max(0, s.public_backlash - 0.55),

    targeted_export_and_cyber_rules:
      0.55 +
      0.45 * s.geopol_tension +
      0.40 * Math.max(0, s.cap_us_closed.cyber_bio - 2.0),

    national_security_cooption:
      -0.10 +
      0.90 * (s.rsi_activated ? 1 : 0) +
      0.85 * Math.max(0, s.geopol_tension - 0.58) +
      0.75 * Math.min(2, s.espionage_leaks) +
      0.70 * (s.taiwan_ruptured ? 1 : 0),

    binding_compute_licensing_and_treaty:
      -0.45 -
      0.75 * s.us_political_stance +
      0.95 * Math.min(2, s.major_cyber_bio_incidents) +
      0.85 * Math.max(0, s.public_backlash - 0.55) +
      0.65 * Math.max(0, 0.50 - s.alignment_assurance) -
      0.50 * (s.taiwan_ruptured ? 1 : 0),
  };

  // 6. MIDDLE POWERS & SUPPLY-CHAIN CHOKEPOINTS (TSMC/Taiwan, ASML/EU, Korea/Japan HBM, Gulf SWFs, India)
  // Incentives: preserve chokepoint rents, attract sovereign compute capital, avoid getting crushed in US-China crossfire
  const uMiddle = {
    allied_supply_expansion:
      0.50 +
      0.70 * Math.max(0, 1.0 - s.hbm_adequacy) +
      0.55 * (s.taiwan_ruptured ? 1 : 0) +
      0.35 * (d.roiCoverage > 0.70 ? 1 : 0),

    gulf_sovereign_capital_bridge:
      0.35 +
      0.75 * Math.max(0, s.credit_spread_bps - 220) / 250 +
      0.55 * Math.max(0, 1.0 - d.powerAdequacy),

    eu_regulatory_friction:
      0.20 +
      0.75 * Math.max(0, s.public_backlash - 0.45) +
      0.65 * Math.min(2, s.major_cyber_bio_incidents),

    hedge_neutrality:
      0.35 +
      0.70 * Math.max(0, s.geopol_tension - 0.60) +
      0.55 * Math.max(0, 0.40 - d.usChinaGap),
  };

  return {
    us_closed: { utilities: uUsClosed, beta: 2.3 },
    open_disruptors: { utilities: uOpen, beta: 2.1 },
    china_stack: { utilities: uChina, beta: 2.2 },
    capital_markets: { utilities: uMarkets, beta: 2.5 },
    us_gov: { utilities: uUsGov, beta: 2.0 },
    middle_powers: { utilities: uMiddle, beta: 1.9 },
  };
}

/**
 * Sample a full joint action profile across all 6 actors, allowing optional MCTS overrides.
 */
export function sampleJointActions(s, params, rng, overrides = null) {
  const dists = computeAgentActionDists(s, params);
  const actions = {};
  let jointProb = 1.0;

  for (const [agent, { utilities, beta }] of Object.entries(dists)) {
    const res = softmaxSample(utilities, beta, rng);
    if (overrides && overrides[agent]) {
      const forced = overrides[agent];
      actions[agent] = forced;
      jointProb *= res.probs[forced] ?? 1e-6;
    } else {
      actions[agent] = res.action;
      jointProb *= res.prob;
    }
  }

  return { actions, jointProb };
}
