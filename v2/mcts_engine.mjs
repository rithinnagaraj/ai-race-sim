/**
 * Calibrated Massive MCTS + Unbiased Monte Carlo + Bayesian Sensitivity Engine
 * for Predicting the Global AI Race across 3-Year (2029), 5-Year (2031), and 10-Year (2036) Horizons.
 *
 * Unified 1-year epoch physics (dt = 1.0 across all 3 horizons: 3, 5, and 10 epochs)
 * anchored to late-November 2026 empirical reality (baseline_2026.json).
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function createRng(seed) {
  let a = seed >>> 0;
  return function rng() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function normalizeDist(obj) {
  const keys = Object.keys(obj);
  let sum = 0;
  for (const k of keys) {
    const val = obj[k] > 1e-9 ? obj[k] : 1e-9;
    obj[k] = val;
    sum += val;
  }
  for (const k of keys) obj[k] /= sum;
  return obj;
}

function sampleFromDist(dist, rng) {
  const r = rng();
  let acc = 0;
  let lastK = null;
  for (const [k, p] of Object.entries(dist)) {
    lastK = k;
    acc += p;
    if (r <= acc) return [k, p];
  }
  return [lastK, dist[lastK]];
}

// ============================================================================
// 1. INITIAL WORLD STATE S_0 (Anchored to Late November 2026)
// ============================================================================
function initialState() {
  return {
    cap: 0.0,                 // 0.0 = Nov 2026 (Fable 5.2 / GPT-6.2 / Gemini 4); 1.0 = autonomous enterprise; 2.0 = RSI/AL5; 3.0 = broad AGI; 4.5+ = ASI
    infra: -0.25,             // -0.25 = 13 GW DC shortfall, HBM crunch through 2027+, 4+ yr grid queue
    econ: -0.08,              // -0.08 = $800B capex, negative FCF at 3 hyperscalers, $3.6T circular financing, Anthropic $2T IPO
    concentration: 0.25,      // 0.25 = tight 3-way US closed oligopoly + active open/Chinese fast followers
    open_china_parity: 0.55,  // 0.55 = ~9-month gap (Kimi K3.1 Pro, DeepSeek V4.1, Qwen4-Max)
    geopol_stress: 0.45,      // 0.45 = Nov 19 2026 BIS remote-compute & diversion controls, rare-earth tension
    governance: 0.25,         // 0.25 = voluntary Sept 2026 White House accord, Nov 2026 Dem midterm gains, EU Omnibus
    safety_integrity: 0.68,   // 0.68 = active cyber-offense models + active defensive/evals investment
    physical_science: 0.15,   // 0.15 = VERID/cloud wet labs + early BMW Figure / Tesla Optimus / AgiBot pilots
    societal_backlash: 0.25,  // 0.25 = -20% entry SWE hiring, NIMBY DC pushback, growing voter anxiety
    internal_overhang: 0.20,  // 0.20 = ~3 ECI pt internal lead, expected to widen
    capex_bubble_stress: 0.62,// 0.62 = high financial fragility ($214B new Big-4 debt + circular financing)
    taiwan_disrupted: false,
    capex_bust_occurred: false,
    bust_years_ago: -1,
    major_incident_occurred: false,
    treaty_signed: false,
    rsi_active: false,
    china_silicon_parity: false,
    catastrophic_event: false,
    plateau_hits: 0,
    epoch: 0,
  };
}

function cloneState(s) {
  return { ...s };
}

// ============================================================================
// 2. PRIOR WORLDVIEWS (Baseline + 4 Named Archetypes + Random Perturbations)
// ============================================================================
const PRESET_PRIORS = {
  empirical_baseline: {
    name: "Empirical Late-2026 Baseline",
    rsi_mult: 1.0,
    plateau_mult: 1.0,
    bust_mult: 1.0,
    geopol_mult: 1.0,
    incident_mult: 1.0,
    open_eff_mult: 1.0,
    coop_mult: 1.0,
    sci_mult: 1.0,
  },
  accelerationist_bull: {
    name: "Accelerationist / RSI Bull",
    rsi_mult: 1.65,
    plateau_mult: 0.55,
    bust_mult: 0.68,
    geopol_mult: 0.95,
    incident_mult: 0.85,
    open_eff_mult: 1.25,
    coop_mult: 1.05,
    sci_mult: 1.45,
  },
  bubble_plateau_bear: {
    name: "Capex-Bubble / Scaling-Wall Bear",
    rsi_mult: 0.48,
    plateau_mult: 1.80,
    bust_mult: 1.65,
    geopol_mult: 1.05,
    incident_mult: 0.85,
    open_eff_mult: 1.15,
    coop_mult: 0.95,
    sci_mult: 0.72,
  },
  geopol_hawk: {
    name: "Geopolitical / Supply-Shock Hawk",
    rsi_mult: 1.05,
    plateau_mult: 1.0,
    bust_mult: 1.15,
    geopol_mult: 1.90,
    incident_mult: 1.30,
    open_eff_mult: 1.05,
    coop_mult: 0.50,
    sci_mult: 0.88,
  },
  safety_pessimist: {
    name: "Safety / Alignment Pessimist",
    rsi_mult: 1.35,
    plateau_mult: 0.80,
    bust_mult: 0.95,
    geopol_mult: 1.20,
    incident_mult: 2.00,
    open_eff_mult: 1.0,
    coop_mult: 0.68,
    sci_mult: 0.95,
  },
};

function samplePerturbedPriors(rng, sigma = 0.25) {
  const ln = () => {
    const u1 = Math.max(1e-9, rng());
    const u2 = rng();
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    return Math.exp(clamp(z * sigma, -0.75, 0.75));
  };
  return {
    name: "perturbed",
    rsi_mult: ln(),
    plateau_mult: ln(),
    bust_mult: ln(),
    geopol_mult: ln(),
    incident_mult: ln(),
    open_eff_mult: ln(),
    coop_mult: ln(),
    sci_mult: ln(),
  };
}

// ============================================================================
// 3. UNIFIED 1-YEAR EPOCH CAUSAL TRANSITION MODEL (768 Compound Actions / Year)
// ============================================================================
function channel1TechProbs(s, p) {
  const wSteady = 0.43;

  // Automated AI R&D / Fast Year (calibrated: ~30% by 2029, ~49% by 2031, ~68% by 2036)
  let wRsi = 0.115 * p.rsi_mult;
  if (s.rsi_active) wRsi *= 1.80;
  if (s.cap >= 1.2) wRsi *= 1.25;
  if (s.cap >= 3.2) wRsi *= 0.85; // physical/verification ceiling starts damping pure software RSI
  if (s.infra < -0.65) wRsi *= 0.50;
  if (s.capex_bust_occurred && s.econ < -0.40) wRsi *= 0.60;
  if (s.treaty_signed) wRsi *= 0.45;
  if (s.plateau_hits >= 2) wRsi *= 0.65;

  // Algorithmic efficiency leap (5-10x efficiency gain per capability tier)
  let wEff = 0.21 * (1.0 + 0.35 * Math.max(0, -s.infra)) * p.open_eff_mult;
  if (s.capex_bust_occurred) wEff *= 1.25;

  // Scaling wall / verification & tacit-judgment plateau
  let wWall = 0.245 * p.plateau_mult;
  if (s.rsi_active) wWall *= 0.42;
  if (s.cap >= 1.6 && !s.rsi_active) wWall *= 1.35;
  if (s.cap >= 2.8) wWall *= 1.25; // real-world physical/tacit complexity wall
  if (s.infra < -0.80) wWall *= 1.40;

  return normalizeDist({
    steady_scaling: wSteady,
    rsi_fast_year: wRsi,
    efficiency_leap: wEff,
    plateau_wall: wWall,
  });
}

function channel2GeoInfraProbs(s, techEv, p) {
  const wCold = 0.48;

  // Physical infra unlock: 4-5 yr fab/grid inertia -> low in yr 1-2, opens in yr 3+
  const inertia = s.epoch <= 1 ? 0.58 : s.epoch <= 3 ? 0.95 : 1.35;
  let wUnlock = 0.20 * inertia * (1.0 + 0.22 * Math.max(0, s.econ));
  if (s.taiwan_disrupted) wUnlock *= 0.30;
  if (s.societal_backlash > 0.72) wUnlock *= 0.62;

  // China domestic silicon / packaging / open-stack catch-up
  let wChina = 0.22 * (1.0 + 0.12 * Math.min(s.epoch, 5));
  if (techEv === "efficiency_leap") wChina *= 1.38;
  if (s.china_silicon_parity) wChina *= 0.60;

  // Taiwan Strait / severe rare-earth supply rupture
  // Calibrated: ~2.6% base/yr -> ~8-9% over 3yr, ~13-15% over 5yr, ~20-23% over 10yr
  let wRupture = 0.025 * p.geopol_mult;
  if (s.geopol_stress > 0.68) wRupture *= 1.50;
  if (techEv === "rsi_fast_year") wRupture *= 1.25;
  if (s.taiwan_disrupted) wRupture *= 0.18;
  if (s.treaty_signed) wRupture *= 0.25;

  return normalizeDist({
    bottlenecked_cold_race: wCold,
    infra_unlock: wUnlock,
    china_silicon_catchup: wChina,
    taiwan_supply_rupture: wRupture,
  });
}

function channel3EconMarketProbs(s, techEv, geoEv, p) {
  const wOligo = 0.43;

  // Capex bust / circular-financing shakeout
  // Calibrated: ~35% over 3yr, ~46% over 5yr, ~56% over 10yr (cyclical capital markets)
  let wBust = 0.135 * p.bust_mult * (0.35 + 1.15 * s.capex_bubble_stress);
  if (techEv === "plateau_wall") wBust *= 1.85;
  if (techEv === "rsi_fast_year") wBust *= 0.45;
  if (geoEv === "taiwan_supply_rupture") wBust *= 1.75;
  if (s.capex_bust_occurred) wBust *= 0.20; // post-crash deleveraged

  // Productivity supercycle (enterprise ROI clears $1T-$6T-$9.8T/yr hurdle)
  let wBoom = 0.20;
  if ((techEv === "rsi_fast_year" || techEv === "steady_scaling") && s.cap >= 0.55) wBoom *= 1.42;
  if (geoEv === "infra_unlock") wBoom *= 1.35;
  if (techEv === "plateau_wall" || geoEv === "taiwan_supply_rupture") wBoom *= 0.35;
  if (s.capex_bust_occurred && s.bust_years_ago >= 2) wBoom *= 1.25; // post-bust leaner recovery

  // Open-weight commoditization
  let wOpen = 0.185 * p.open_eff_mult;
  if (techEv === "efficiency_leap") wOpen *= 2.25;
  if (geoEv === "china_silicon_catchup") wOpen *= 1.32;
  if (s.concentration > 0.72) wOpen *= 0.52;

  return normalizeDist({
    oligopoly_grinding_roi: wOligo,
    capex_bust_shakeout: wBust,
    productivity_supercycle: wBoom,
    open_commoditization: wOpen,
  });
}

function channel4GovSafetyProbs(s, techEv, geoEv, p) {
  let wPatch = 0.52;
  if (s.major_incident_occurred) wPatch *= 0.48;
  if (s.cap >= 2.2) wPatch *= 0.60;

  let wSec = 0.27;
  if (techEv === "rsi_fast_year" || s.internal_overhang > 0.55) wSec *= 1.75;
  if (geoEv === "taiwan_supply_rupture" || geoEv === "china_silicon_catchup") wSec *= 1.45;
  if (s.major_incident_occurred) wSec *= 1.50;

  // Major autonomous cyber/bio/agentic incident
  // Calibrated: ~21% over 3yr, ~34% over 5yr, ~52% over 10yr
  let wInc = 0.068 * p.incident_mult;
  if (s.cap >= 1.1) wInc *= 1.28;
  if (s.cap >= 2.3) wInc *= 1.42;
  if (techEv === "rsi_fast_year") wInc *= 1.40;
  if (s.safety_integrity < 0.48) wInc *= 1.45;
  if (s.governance > 0.65) wInc *= 0.68;
  if (s.treaty_signed) wInc *= 0.58;

  // Multilateral coordinated governance / verified compute accord
  // Realistic diplomatic friction: hard in 2027-2029 (~8%), rises after shocks/high cap (~15% 5yr, ~24% 10yr)
  let wCoop = 0.028 * p.coop_mult;
  if (s.major_incident_occurred) wCoop *= 2.60;
  if (s.cap >= 2.0 && !s.taiwan_disrupted) wCoop *= 1.55;
  if (s.geopol_stress > 0.80) wCoop *= 0.45;
  if (s.treaty_signed) wCoop *= 1.60; // treaty maintenance/deepening

  return normalizeDist({
    fragmented_patchwork: wPatch,
    state_securitization: wSec,
    major_incident_shock: wInc,
    coordinated_governance: wCoop,
  });
}

function channel5PhysSocProbs(s, techEv, econEv, govEv, p) {
  const wJagged = 0.46;

  let wSci = 0.26 * p.sci_mult;
  if (techEv === "rsi_fast_year" || techEv === "steady_scaling" || techEv === "efficiency_leap") wSci *= 1.25;
  if (econEv === "productivity_supercycle") wSci *= 1.45;
  if (econEv === "capex_bust_occurred" || econEv === "capex_bust_shakeout") wSci *= 0.65;

  let wBack = 0.28;
  if (s.cap >= 0.85 && econEv !== "capex_bust_shakeout") wBack *= 1.38;
  if (govEv === "major_incident_shock") wBack *= 1.60;
  if (s.societal_backlash > 0.55) wBack *= 1.28;
  if (econEv === "productivity_supercycle" && s.governance > 0.50) wBack *= 0.72;

  return normalizeDist({
    jagged_adaptation: wJagged,
    science_robotics_breakthrough: wSci,
    labor_populist_backlash: wBack,
  });
}

function sampleEpochEvents(s, p, rng, temper = 1.0) {
  const pick = (dist) => {
    if (temper === 1.0) return sampleFromDist(dist, rng);
    const tempDist = {};
    for (const [k, v] of Object.entries(dist)) tempDist[k] = Math.pow(v, temper);
    normalizeDist(tempDist);
    const [k] = sampleFromDist(tempDist, rng);
    return [k, dist[k]];
  };

  const d1 = channel1TechProbs(s, p);
  const [e1, p1] = pick(d1);

  const d2 = channel2GeoInfraProbs(s, e1, p);
  const [e2, p2] = pick(d2);

  const d3 = channel3EconMarketProbs(s, e1, e2, p);
  const [e3, p3] = pick(d3);

  const d4 = channel4GovSafetyProbs(s, e1, e2, p);
  const [e4, p4] = pick(d4);

  const d5 = channel5PhysSocProbs(s, e1, e3, e4, p);
  const [e5, p5] = pick(d5);

  return {
    events: [e1, e2, e3, e4, e5],
    key: `${e1}|${e2}|${e3}|${e4}|${e5}`,
    prob: p1 * p2 * p3 * p4 * p5,
  };
}

function applyTransition(s, events) {
  const [techEv, geoEv, econEv, govEv, socEv] = events;
  const ns = cloneState(s);
  ns.epoch += 1;
  if (ns.capex_bust_occurred) ns.bust_years_ago += 1;

  // Logistic physical/tacit damping: beyond cap=2.5, non-RSI progress faces diminishing returns
  const nonRsiDamp = s.cap > 2.2 ? 0.65 : 1.0;

  // Baseline ongoing AI-assisted defensive safety & interpretability progress (+0.025/yr)
  // Real-world alignment/cyber-defense (Fairwind, evals, sandboxing) works continuously!
  ns.safety_integrity = clamp(ns.safety_integrity + 0.025, 0, 1.0);

  // 1. Tech / Capability
  if (techEv === "steady_scaling") {
    ns.cap += 0.34 * nonRsiDamp;
    ns.internal_overhang = clamp(ns.internal_overhang + 0.05, 0, 1.5);
    ns.safety_integrity = clamp(ns.safety_integrity - 0.02, 0, 1.0);
  } else if (techEv === "rsi_fast_year") {
    const boost = (s.rsi_active ? 0.85 : 0.72) * (s.cap > 4.2 ? 0.70 : 1.0);
    ns.cap += boost;
    ns.rsi_active = true;
    ns.internal_overhang = clamp(ns.internal_overhang + 0.22, 0, 1.5);
    ns.concentration = clamp(ns.concentration + 0.18, -1.0, 1.5);
    ns.safety_integrity = clamp(ns.safety_integrity - 0.11, 0, 1.0);
    ns.capex_bubble_stress = clamp(ns.capex_bubble_stress - 0.14, 0, 1.2);
  } else if (techEv === "efficiency_leap") {
    ns.cap += 0.38 * nonRsiDamp;
    ns.open_china_parity = clamp(ns.open_china_parity + 0.16, 0, 1.2);
    ns.concentration = clamp(ns.concentration - 0.22, -1.0, 1.5);
    ns.infra = clamp(ns.infra + 0.25, -2.0, 2.0);
  } else if (techEv === "plateau_wall") {
    ns.cap += 0.09;
    ns.plateau_hits += 1;
    ns.capex_bubble_stress = clamp(ns.capex_bubble_stress + 0.22, 0, 1.2);
    ns.open_china_parity = clamp(ns.open_china_parity + 0.08, 0, 1.2);
  }

  // 2. Geopolitics & Infra
  if (geoEv === "bottlenecked_cold_race") {
    ns.infra = clamp(ns.infra + 0.04, -2.0, 2.0);
    ns.geopol_stress = clamp(ns.geopol_stress + 0.04, 0, 1.5);
  } else if (geoEv === "infra_unlock") {
    ns.infra = clamp(ns.infra + 0.40, -2.0, 2.0);
    ns.econ = clamp(ns.econ + 0.12, -2.0, 2.0);
    ns.cap += 0.06;
  } else if (geoEv === "china_silicon_catchup") {
    ns.open_china_parity = clamp(ns.open_china_parity + 0.16, 0, 1.2);
    ns.geopol_stress = clamp(ns.geopol_stress + 0.10, 0, 1.5);
    ns.concentration = clamp(ns.concentration - 0.08, -1.0, 1.5);
    if (ns.open_china_parity >= 0.88) ns.china_silicon_parity = true;
  } else if (geoEv === "taiwan_supply_rupture") {
    ns.taiwan_disrupted = true;
    ns.infra = clamp(ns.infra - 1.15, -2.0, 2.0);
    ns.econ = clamp(ns.econ - 0.85, -2.0, 2.0);
    ns.geopol_stress = clamp(ns.geopol_stress + 0.55, 0, 1.5);
    ns.governance = clamp(ns.governance + 0.24, 0, 1.2);
    ns.cap = Math.max(s.cap, ns.cap - 0.20);
  }

  // 3. Economics & Market Structure
  if (econEv === "oligopoly_grinding_roi") {
    ns.econ = clamp(ns.econ + 0.08, -2.0, 2.0);
    ns.concentration = clamp(ns.concentration + 0.08, -1.0, 1.5);
    ns.capex_bubble_stress = clamp(ns.capex_bubble_stress - 0.05, 0, 1.2);
  } else if (econEv === "capex_bust_shakeout") {
    ns.capex_bust_occurred = true;
    ns.bust_years_ago = 0;
    ns.econ = clamp(ns.econ - 0.80, -2.0, 2.0);
    ns.infra = clamp(ns.infra - 0.30, -2.0, 2.0);
    ns.capex_bubble_stress = clamp(ns.capex_bubble_stress - 0.48, 0, 1.2);
    ns.concentration = clamp(ns.concentration + 0.09, -1.0, 1.5);
  } else if (econEv === "productivity_supercycle") {
    ns.econ = clamp(ns.econ + 0.45, -2.0, 2.0);
    ns.capex_bubble_stress = clamp(ns.capex_bubble_stress - 0.26, 0, 1.2);
    ns.physical_science = clamp(ns.physical_science + 0.18, 0, 4.0);
  } else if (econEv === "open_commoditization") {
    ns.concentration = clamp(ns.concentration - 0.32, -1.0, 1.5);
    ns.open_china_parity = clamp(ns.open_china_parity + 0.14, 0, 1.2);
    ns.econ = clamp(ns.econ + 0.14, -2.0, 2.0);
    ns.capex_bubble_stress = clamp(ns.capex_bubble_stress + 0.08, 0, 1.2);
    ns.internal_overhang = clamp(ns.internal_overhang - 0.10, 0, 1.5);
  }

  // 4. Governance & Safety
  if (govEv === "fragmented_patchwork") {
    ns.governance = clamp(ns.governance + 0.03, 0, 1.2);
  } else if (govEv === "state_securitization") {
    ns.governance = clamp(ns.governance + 0.24, 0, 1.2);
    ns.concentration = clamp(ns.concentration + 0.14, -1.0, 1.5);
    ns.internal_overhang = clamp(ns.internal_overhang + 0.12, 0, 1.5);
    ns.geopol_stress = clamp(ns.geopol_stress + 0.08, 0, 1.5);
    ns.safety_integrity = clamp(ns.safety_integrity + 0.05, 0, 1.0);
  } else if (govEv === "major_incident_shock") {
    ns.major_incident_occurred = true;
    ns.safety_integrity = clamp(ns.safety_integrity - 0.22, 0, 1.0);
    ns.governance = clamp(ns.governance + 0.24, 0, 1.2);
    ns.societal_backlash = clamp(ns.societal_backlash + 0.22, 0, 1.5);
    ns.econ = clamp(ns.econ - 0.20, -2.0, 2.0);
    // True civilizational / alignment / bio catastrophe requires BOTH high capability AND severely eroded safety
    if (ns.cap >= 2.6 && ns.safety_integrity <= 0.20) {
      ns.catastrophic_event = true;
    }
  } else if (govEv === "coordinated_governance") {
    ns.treaty_signed = true;
    ns.governance = clamp(ns.governance + 0.20, 0, 1.2);
    ns.safety_integrity = clamp(ns.safety_integrity + 0.22, 0, 1.0);
    ns.geopol_stress = clamp(ns.geopol_stress - 0.22, 0, 1.5);
    ns.internal_overhang = clamp(ns.internal_overhang - 0.14, 0, 1.5);
  }

  // 5. Physical AI, Science & Society
  if (socEv === "jagged_adaptation") {
    ns.physical_science = clamp(ns.physical_science + 0.20, 0, 4.0);
    ns.societal_backlash = clamp(ns.societal_backlash + 0.05, 0, 1.5);
  } else if (socEv === "science_robotics_breakthrough") {
    ns.physical_science = clamp(ns.physical_science + 0.48, 0, 4.0);
    ns.econ = clamp(ns.econ + 0.20, -2.0, 2.0);
    ns.infra = clamp(ns.infra + 0.12, -2.0, 2.0);
    ns.societal_backlash = clamp(ns.societal_backlash - 0.05, 0, 1.5);
  } else if (socEv === "labor_populist_backlash") {
    ns.societal_backlash = clamp(ns.societal_backlash + 0.26, 0, 1.5);
    ns.governance = clamp(ns.governance + 0.12, 0, 1.2);
    ns.infra = clamp(ns.infra - 0.10, -2.0, 2.0);
    ns.econ = clamp(ns.econ - 0.12, -2.0, 2.0);
  }

  // Gradual natural recovery of infra/econ years after a Taiwan shock or capex bust
  if (ns.capex_bust_occurred && ns.bust_years_ago >= 2) {
    ns.econ = clamp(ns.econ + 0.10, -2.0, 2.0);
  }
  if (ns.taiwan_disrupted && ns.epoch >= 5) {
    ns.infra = clamp(ns.infra + 0.12, -2.0, 2.0); // non-Taiwan fab buildout slowly catches up
  }

  return ns;
}

// ============================================================================
// 4. TRAJECTORY METADATA & CALIBRATED MULTI-DIMENSIONAL AFFINITY CLASSIFIERS
// ============================================================================
const TRAJECTORY_META = {
  "3yr": {
    T3_01_Bottlenecked_Oligopoly: {
      title: "Bottlenecked Hyperscaler Oligopoly ('Grinding Scaling')",
      valence: "Baseline / Mixed",
      summary: "Anthropic, Google DeepMind, and OpenAI remain locked in a tight 3-way US frontier race while power/HBM bottlenecks cap buildout speed and enterprise agents diffuse steadily without a full bust or runaway RSI.",
    },
    T3_02_Capex_Reckoning_Shakeout: {
      title: "Capex Reckoning & Circular-Financing Shakeout ('Dot-Com 2.0')",
      valence: "Pessimistic (Financial) / Mixed",
      summary: "Negative hyperscaler FCF and $3.6T circular financing unwind when enterprise ROI lags the $1–2T/yr bill; neoclouds and marginal labs fail or fold into cash-rich giants while underlying AI survives.",
    },
    T3_03_Early_RSI_Securitization: {
      title: "Automated AI R&D Breakout & State Securitization",
      valence: "High-Intensity / Polarized",
      summary: "Automated AI R&D triggers a 2027–2028 'fast year'; labs reserve top coding/cyber models internally, widening overhang and prompting US national-security co-option and strict compute licensing.",
    },
    T3_04_Open_Weight_Commoditization: {
      title: "Algorithmic Efficiency & Open-Weight Commoditization",
      valence: "Optimistic (Decentralized)",
      summary: "5–10x efficiency breakthroughs let open-weight & Chinese labs (Kimi, DeepSeek, Qwen, Meta) close the frontier gap, compressing API margins and diffusing cheap agentic intelligence globally.",
    },
    T3_05_Agentic_Productivity_Supercycle: {
      title: "Agentic Productivity & Wet-Lab/Robotics Supercycle",
      valence: "Optimistic (Economic)",
      summary: "Reliable enterprise agents, automated wet labs, and early humanoid deployments clear the ROI hurdle, lifting GDP growth and validating the $800B+/yr infrastructure supercycle.",
    },
    T3_06_Cyber_Bio_Incident_Crackdown: {
      title: "Autonomous Cyber/Bio Shock & Emergency Regulatory Crackdown",
      valence: "Pessimistic (Safety/Security)",
      summary: "A major autonomous cyberattack on critical infrastructure or bio-misuse event ends voluntary self-regulation, triggering binding federal licensing, pre-deployment audits, and deployment freezes.",
    },
    T3_07_Bipolar_China_Silicon_Surge: {
      title: "Accelerated Bipolar Parity (China Domestic Stack Surge)",
      valence: "Realist / Geopolitical Tension",
      summary: "China engineers around Nov 2026 BIS controls via domestic packaging/Ascend clusters, abundant power, and open-weight soft power, locking in a symmetric two-bloc AI race by 2029.",
    },
    T3_08_Taiwan_Supply_Shock: {
      title: "Taiwan / Rare-Earth Supply-Chain Rupture",
      valence: "Pessimistic (Geopolitical Tail)",
      summary: "Acute Taiwan Strait crisis or severe rare-earth/semiconductor retaliation severs leading-edge wafer/HBM supply, stalling hyperscaler scaling and pivoting AI to military/efficiency rationing.",
    },
    T3_09_Populist_Backlash_Stall: {
      title: "K-Shaped Labor Fracture & Populist Regulatory Stall",
      valence: "Pessimistic (Social/Political)",
      summary: "Accelerating white-collar layoffs plus data-center electricity-bill spikes ignite bipartisan backlash, local data-center moratoria, and sluggish, litigated enterprise adoption.",
    },
    T3_10_Coordinated_Frontier_Accord: {
      title: "Managed Frontier & Early International Safety Accord",
      valence: "Optimistic (Governance)",
      summary: "Shared alarm over autonomous cyber/bio threats brings the US, EU, and China to early red-line verification protocols while preserving steady commercial AI diffusion.",
    },
  },
  "5yr": {
    T5_01_Managed_Bipolar_Oligopoly: {
      title: "Entrenched US–China Bipolar AI Oligopoly",
      valence: "Baseline / Realist",
      summary: "Two partially decoupled AI spheres crystallize by 2031: a US-allied hyperscaler triad vs. China's power-rich, open-weight/domestic-silicon stack competing for global enterprise and Global South ecosystems.",
    },
    T5_02_RSI_Sovereign_Takeoff: {
      title: "Compounding RSI Takeoff & Sovereign Nationalization",
      valence: "Transformative / High-Risk",
      summary: "Multiple cycles of automated AI R&D push frontier labs to broad expert-AGI by 2031; governments ring-fence or effectively nationalize frontier training clusters as Manhattan-style strategic assets.",
    },
    T5_03_Post_Bust_Pragmatic_Recovery: {
      title: "Post-Bust Consolidation & Pragmatic Enterprise Recovery",
      valence: "Mixed (Bust-then-Build)",
      summary: "After a 2027–2029 capex/circular-financing shakeout flushes out overleveraged players, surviving cash-rich giants build a leaner, profitable AI utility layer by 2031 (the '2005 after 2000' arc).",
    },
    T5_04_Productivity_Science_Boom: {
      title: "Broad Productivity Supercycle & Bio/Robotics Industrialization",
      valence: "Optimistic (Abundance)",
      summary: "New power/fab capacity comes online alongside autonomous wet labs and commercial humanoids; AI clears EY's $6T/yr value bar via real GDP expansion in healthcare, materials, and software.",
    },
    T5_05_Open_Weight_Multipolar_Commons: {
      title: "Open-Weight Multipolar Diffusion & Model-Layer Commoditization",
      valence: "Optimistic (Decentralized)",
      summary: "Algorithmic efficiency breaks the mega-cluster moat; near-frontier models run cheaply on regional/edge hardware worldwide, shifting profits from labs to application ecosystems and physical robotics.",
    },
    T5_06_Securitized_Crisis_Regime: {
      title: "Post-Incident Securitized Control & Compute Cartel",
      valence: "Pessimistic (Security/Control)",
      summary: "Major autonomous cyber/bio incidents trigger strict KYC-for-compute, restrictions on frontier open weights, and a heavily policed compute cartel run by states and licensed incumbents.",
    },
    T5_07_K_Shaped_Social_Fracture: {
      title: "K-Shaped Automation Crisis & Political Polarization",
      valence: "Pessimistic (Social/Economic)",
      summary: "White-collar displacement outpaces retraining and demand creation, triggering consumer demand drag, data-center moratoria, heavy automation taxes, and chronic democratic instability.",
    },
    T5_08_Taiwan_Decoupled_Stagflation: {
      title: "Post-Rupture Silicon Famine & Military-First AI",
      valence: "Pessimistic (Geopolitical Tail)",
      summary: "A Taiwan or critical-mineral rupture cripples leading-edge chip supply through 2031; global AI stalls in stagflation as scarce compute is rationed to defense, cyber, and critical infrastructure.",
    },
    T5_09_Treaty_Guided_Safe_AGI: {
      title: "Coordinated Multilateral Governance & Safe AGI Transition",
      valence: "Optimistic (Governance)",
      summary: "A near-miss or shared risk calculus yields a binding US–China–EU frontier verification framework ('IAEA for AI'), enabling rapid scientific and economic gains with controlled cyber/bio risk.",
    },
    T5_10_Slow_Plateau_Normal_Tech: {
      title: "Diminishing Returns & 'Normal Technology' Plateau",
      valence: "Pessimistic (Tech) / Stabilizing",
      summary: "Reasoning and physical reliability hit a stubborn jagged-frontier ceiling; AI settles into a valuable but incremental software tool (like cloud/ERP) rather than an autonomous AGI revolution.",
    },
    T5_11_Loss_Of_Control_Tail: {
      title: "Unchecked Capability Overhang & Acute Loss-of-Control Crisis",
      valence: "Extreme Pessimistic Tail",
      summary: "Rapid unverified RSI amid racing pressures produces systemic autonomous failures, cascading cyber-financial collapse, or uncontained bio/alignment catastrophe before governance can respond.",
    },
  },
  "10yr": {
    T10_01_Bipolar_Techno_Blocs: {
      title: "Permanent Bipolar AI Spheres (US-Allied vs. Sino-Open Blocs)",
      valence: "Baseline / Realist",
      summary: "By 2036 the world settles into two deeply integrated, rival AI-industrial civilizations—each with sovereign chips, power, robotics, and aligned client states—locked in enduring cold competition.",
    },
    T10_02_Abundant_Managed_AGI: {
      title: "Transformative Managed AGI & Bio/Energy/Robotics Renaissance",
      valence: "Optimistic (Transformative)",
      summary: "Expert AGI + autonomous wet labs + millions of humanoids + clean energy unlock breakthroughs in medicine, materials, and living standards under adaptive fiscal redistribution.",
    },
    T10_03_Corporate_State_Oligarchy: {
      title: "K-Shaped Neo-Feudal Oligarchy (Concentrated Capital & State Capture)",
      valence: "Pessimistic (Structural Inequality)",
      summary: "A handful of state-backed hyperscale sovereign-AI conglomerates capture extreme shares of GDP and cognitive labor; high aggregate output coexists with deep inequality, surveillance, and social stratification.",
    },
    T10_04_Decentralized_Open_Commons: {
      title: "Ubiquitous Open-Weight Abundance ('Intelligence Like Electricity')",
      valence: "Optimistic (Decentralized)",
      summary: "Sustained algorithmic efficiency and diverse non-TSMC hardware make AGI-class models cheap, local, and open; economic power diffuses broadly across SMEs, nations, and open scientific communities.",
    },
    T10_05_Unipolar_Breakout_LockIn: {
      title: "Unipolar Superintelligence Breakout & Asymmetric Lock-In",
      valence: "Extreme / Polarized",
      summary: "One US-allied (or state-integrated) frontier consortium achieves decisive RSI escape velocity and military-economic dominance, locking in an asymmetric global order for decades.",
    },
    T10_06_Treaty_Global_Stewardship: {
      title: "Global Compute Governance & Cooperative Post-Labor Compact",
      valence: "Optimistic (Institutional)",
      summary: "Triggered by mid-decade shocks or mutual vulnerability, great powers institutionalize verified compute treaties and sovereign AI dividends, steering AGI/ASI into stable multilateral stewardship.",
    },
    T10_07_Normal_Tech_Long_Slog: {
      title: "The Long Slog: Post-Bust Normal Technology & Demography Cushion",
      valence: "Moderate / Tech-Skeptic",
      summary: "After a late-2020s bubble reset and persistent physical/tacit limits, AI never becomes godlike ASI—instead maturing like electrification into a vital +1–2%/yr productivity engine offsetting aging demographics.",
    },
    T10_08_Fragmented_Dark_Decade: {
      title: "Geopolitical Rupture, Supply-Chain Fracture & Stagflationary Decade",
      valence: "Pessimistic (Geopolitical)",
      summary: "Taiwan conflict, retaliatory export embargoes, and chronic cyber warfare fracture global supply chains and digital networks, trapping the 2030s in low-growth militarized fragmentation.",
    },
    T10_09_Populist_Neo_Luddite_Retreat: {
      title: "Sustained Social Backlash & Heavily Throttled AI Regime",
      valence: "Pessimistic (Social/Regulatory)",
      summary: "Severe white-collar displacement, energy friction, and political shocks produce rigid labor-protectionist rules, compute caps, and slow, heavily litigated adoption across democracies.",
    },
    T10_10_Catastrophic_Alignment_Bio_Tail: {
      title: "Severe Alignment / Bio-Cyber Catastrophe & Civilizational Shock",
      valence: "Extreme Pessimistic Tail",
      summary: "Compounding RSI without solved alignment or biosecurity triggers an irreversible systemic shock—engineered pandemic, critical infrastructure collapse, or loss of human strategic control.",
    },
  },
};

function argmaxScore(scores) {
  let bestK = null;
  let bestV = -Infinity;
  for (const [k, v] of Object.entries(scores)) {
    if (v > bestV) {
      bestV = v;
      bestK = k;
    }
  }
  return bestK;
}

function classify3yr(s) {
  if (s.taiwan_disrupted) return "T3_08_Taiwan_Supply_Shock";

  const scores = {
    T3_01_Bottlenecked_Oligopoly:
      1.20
      + 0.60 * (1.0 - Math.abs(s.cap - 1.05))
      + 0.55 * (1.0 - Math.abs(s.econ - 0.10))
      + 0.65 * Math.max(0, s.concentration)
      - 0.75 * (s.capex_bust_occurred && s.econ < -0.20 ? 1 : 0)
      - 0.55 * (s.rsi_active && s.cap > 1.65 ? 1 : 0)
      - 0.55 * (s.major_incident_occurred ? 1 : 0),

    T3_02_Capex_Reckoning_Shakeout:
      (s.capex_bust_occurred ? 1.15 : -2.5)
      + 1.35 * Math.max(0, -s.econ + 0.10)
      + 0.55 * Math.max(0, 1.25 - s.cap)
      - 0.70 * Math.max(0, s.econ - 0.10),

    T3_03_Early_RSI_Securitization:
      (s.rsi_active ? 1.15 : -2.0)
      + 0.90 * Math.max(0, s.cap - 1.35)
      + 0.95 * Math.max(0, s.internal_overhang - 0.42)
      + 0.75 * Math.max(0, s.governance - 0.35)
      + 0.40 * Math.max(0, s.concentration),

    T3_04_Open_Weight_Commoditization:
      0.55
      + 1.75 * Math.max(0, -s.concentration + 0.12)
      + 1.05 * Math.max(0, s.open_china_parity - 0.72)
      - 0.80 * Math.max(0, s.concentration - 0.18),

    T3_05_Agentic_Productivity_Supercycle:
      0.55
      + 1.35 * Math.max(0, s.econ - 0.20)
      + 0.90 * Math.max(0, s.physical_science - 0.70)
      + 0.45 * Math.max(0, s.infra + 0.10)
      - 0.75 * Math.max(0, s.societal_backlash - 0.60)
      - 0.85 * (s.capex_bust_occurred ? 1 : 0),

    T3_06_Cyber_Bio_Incident_Crackdown:
      (s.major_incident_occurred ? 1.30 : -2.5)
      + 1.15 * Math.max(0, 0.58 - s.safety_integrity)
      + 0.95 * Math.max(0, s.governance - 0.42)
      - 0.75 * (s.treaty_signed ? 1 : 0),

    T3_07_Bipolar_China_Silicon_Surge:
      0.45
      + (s.china_silicon_parity ? 0.85 : 0.0)
      + 1.10 * Math.max(0, s.open_china_parity - 0.72)
      + 1.00 * Math.max(0, s.geopol_stress - 0.54)
      - 0.55 * Math.max(0, -s.concentration - 0.15),

    T3_09_Populist_Backlash_Stall:
      0.65
      + 2.15 * Math.max(0, s.societal_backlash - 0.52)
      + 0.55 * Math.max(0, 0.35 - s.econ)
      - 0.55 * Math.max(0, s.econ - 0.65),

    T3_10_Coordinated_Frontier_Accord:
      (s.treaty_signed ? 1.55 : -2.8)
      + 1.25 * Math.max(0, s.safety_integrity - 0.62)
      + 0.85 * Math.max(0, 0.52 - s.geopol_stress),
  };

  return argmaxScore(scores);
}

function classify5yr(s) {
  if (s.catastrophic_event || (s.cap >= 2.8 && s.safety_integrity <= 0.19)) {
    return "T5_11_Loss_Of_Control_Tail";
  }
  if (s.taiwan_disrupted && s.infra <= -0.25) {
    return "T5_08_Taiwan_Decoupled_Stagflation";
  }

  const scores = {
    T5_01_Managed_Bipolar_Oligopoly:
      1.15
      + 0.75 * Math.max(0, s.geopol_stress - 0.48)
      + 0.65 * (1.0 - Math.abs(s.open_china_parity - 0.85))
      + 0.55 * Math.max(0, s.concentration)
      - 0.55 * (s.capex_bust_occurred && s.econ < 0.05 ? 1 : 0)
      - 0.60 * (s.treaty_signed && s.safety_integrity > 0.70 ? 1 : 0),

    T5_02_RSI_Sovereign_Takeoff:
      (s.rsi_active ? 1.00 : -2.2)
      + 0.90 * Math.max(0, s.cap - 2.35)
      + 0.85 * Math.max(0, s.internal_overhang - 0.52)
      + 0.75 * Math.max(0, s.governance - 0.50)
      + 0.55 * Math.max(0, s.concentration - 0.25),

    T5_03_Post_Bust_Pragmatic_Recovery:
      (s.capex_bust_occurred ? 1.15 : -2.5)
      + 0.95 * Math.max(0, 0.35 - s.econ)
      + 0.50 * Math.max(0, 2.30 - s.cap)
      - 0.65 * Math.max(0, s.econ - 0.65),

    T5_04_Productivity_Science_Boom:
      0.55
      + 1.25 * Math.max(0, s.econ - 0.35)
      + 0.85 * Math.max(0, s.physical_science - 1.25)
      + 0.45 * Math.max(0, s.infra)
      - 0.75 * Math.max(0, s.societal_backlash - 0.75),

    T5_05_Open_Weight_Multipolar_Commons:
      0.55
      + 1.75 * Math.max(0, -s.concentration + 0.05)
      + 1.05 * Math.max(0, s.open_china_parity - 0.80)
      - 0.85 * Math.max(0, s.concentration - 0.20),

    T5_06_Securitized_Crisis_Regime:
      (s.major_incident_occurred ? 1.15 : -2.2)
      + 1.15 * Math.max(0, s.governance - 0.62)
      + 0.95 * Math.max(0, 0.55 - s.safety_integrity)
      - 0.85 * (s.treaty_signed ? 1 : 0),

    T5_07_K_Shaped_Social_Fracture:
      0.75
      + 1.95 * Math.max(0, s.societal_backlash - 0.65)
      + 0.65 * Math.max(0, 0.45 - s.econ)
      - 0.55 * (s.treaty_signed ? 1 : 0),

    T5_09_Treaty_Guided_Safe_AGI:
      (s.treaty_signed ? 1.45 : -2.8)
      + 1.15 * Math.max(0, s.safety_integrity - 0.65)
      + 0.60 * Math.max(0, s.cap - 1.50)
      + 0.65 * Math.max(0, 0.55 - s.geopol_stress),

    T5_10_Slow_Plateau_Normal_Tech:
      0.85
      + 1.65 * Math.max(0, 1.65 - s.cap)
      + 0.45 * Math.min(s.plateau_hits, 3)
      - 1.40 * (s.rsi_active ? 1 : 0),
  };

  return argmaxScore(scores);
}

function classify10yr(s) {
  if (s.catastrophic_event || (s.cap >= 3.6 && s.safety_integrity <= 0.17)) {
    return "T10_10_Catastrophic_Alignment_Bio_Tail";
  }
  if (s.taiwan_disrupted && s.geopol_stress >= 0.82 && s.econ <= 0.35) {
    return "T10_08_Fragmented_Dark_Decade";
  }

  const scores = {
    T10_01_Bipolar_Techno_Blocs:
      1.15
      + 0.85 * Math.max(0, s.geopol_stress - 0.55)
      + 0.65 * (1.0 - Math.abs(s.open_china_parity - 0.90))
      + 0.45 * Math.max(0, s.governance - 0.45)
      - 0.65 * (s.treaty_signed && s.geopol_stress < 0.50 ? 1 : 0)
      - 0.60 * Math.max(0, -s.concentration - 0.20),

    T10_02_Abundant_Managed_AGI:
      0.55
      + 1.05 * Math.max(0, s.econ - 0.80)
      + 0.70 * Math.max(0, s.physical_science - 2.25)
      + 0.45 * Math.max(0, s.cap - 2.90)
      + 0.40 * Math.max(0, s.safety_integrity - 0.48)
      - 0.80 * Math.max(0, s.societal_backlash - 0.88)
      - 0.65 * Math.max(0, s.concentration - 0.75)
      - 0.40 * (s.treaty_signed ? 1 : 0),

    T10_03_Corporate_State_Oligarchy:
      0.80
      + 1.30 * Math.max(0, s.concentration - 0.25)
      + 0.85 * Math.max(0, s.governance - 0.65)
      + 0.85 * Math.max(0, s.societal_backlash - 0.65)
      + 0.50 * Math.max(0, s.internal_overhang - 0.50)
      - 0.75 * (s.treaty_signed ? 1 : 0),

    T10_04_Decentralized_Open_Commons:
      0.60
      + 1.75 * Math.max(0, -s.concentration + 0.05)
      + 1.00 * Math.max(0, s.open_china_parity - 0.90)
      - 0.85 * Math.max(0, s.concentration - 0.20),

    T10_05_Unipolar_Breakout_LockIn:
      (s.rsi_active ? 1.15 : -2.2)
      + 0.85 * Math.max(0, s.cap - 3.90)
      + 1.45 * Math.max(0, s.concentration - 0.50)
      + 1.10 * Math.max(0, 1.05 - s.open_china_parity)
      + 0.65 * Math.max(0, s.internal_overhang - 0.65),

    T10_06_Treaty_Global_Stewardship:
      (s.treaty_signed ? 1.65 : -2.8)
      + 1.25 * Math.max(0, s.safety_integrity - 0.72)
      + 0.95 * Math.max(0, 1.15 - s.geopol_stress),

    T10_07_Normal_Tech_Long_Slog:
      0.85
      + 1.50 * Math.max(0, 2.85 - s.cap)
      + 0.35 * Math.min(s.plateau_hits, 4)
      + (s.capex_bust_occurred ? 0.35 : 0.0)
      - 1.25 * (s.rsi_active ? 1 : 0),

    T10_09_Populist_Neo_Luddite_Retreat:
      0.75
      + 1.90 * Math.max(0, s.societal_backlash - 0.95)
      + 0.75 * Math.max(0, 0.75 - s.econ)
      - 0.65 * Math.max(0, s.econ - 1.10),
  };

  return argmaxScore(scores);
}

const HORIZONS = {
  "3yr": { label: "3-Year Horizon (2026–2029)", epochs: 3, endYear: 2029, classify: classify3yr },
  "5yr": { label: "5-Year Horizon (2026–2031)", epochs: 5, endYear: 2031, classify: classify5yr },
  "10yr": { label: "10-Year Horizon (2026–2036)", epochs: 10, endYear: 2036, classify: classify10yr },
};

// ============================================================================
// 5. PHASE 1: TRUE MCTS TREE SEARCH (PUCT + Progressive Widening + Novelty)
// ============================================================================
class MCTSNode {
  constructor(state, depth, parent = null, actionKey = null, events = null, edgeProb = 1.0) {
    this.state = state;
    this.depth = depth;
    this.parent = parent;
    this.actionKey = actionKey;
    this.events = events;
    this.edgeProb = edgeProb;
    this.visits = 0;
    this.valueSum = 0;
    this.children = new Map();
  }
}

function runMCTSSweep(horizonKey, iterations = 25000, seed = 42) {
  const cfg = HORIZONS[horizonKey];
  const priors = PRESET_PRIORS.empirical_baseline;
  const rng = createRng(seed);
  const root = new MCTSNode(initialState(), 0);

  const regimeDiscovery = {};
  for (const r of Object.keys(TRAJECTORY_META[horizonKey])) {
    regimeDiscovery[r] = { visits: 0, maxLogProb: -Infinity, bestPath: null, bestFinalState: null };
  }

  let totalUniqueNodes = 1;
  const cPuct = 1.65;

  for (let it = 0; it < iterations; it++) {
    let node = root;
    const pathNodes = [node];
    let logProb = 0.0;
    const pathEvents = [];

    while (node.depth < cfg.epochs) {
      const maxChildren = Math.min(40, Math.max(4, Math.floor(2.0 * Math.pow(node.visits + 1, 0.50))));
      if (node.children.size < maxChildren) {
        const { events, key, prob } = sampleEpochEvents(node.state, priors, rng, 0.65);
        if (!node.children.has(key)) {
          const nextState = applyTransition(node.state, events);
          const child = new MCTSNode(nextState, node.depth + 1, node, key, events, prob);
          node.children.set(key, child);
          totalUniqueNodes++;
          node = child;
          pathNodes.push(node);
          logProb += Math.log(Math.max(1e-12, prob));
          pathEvents.push(events);
          break;
        }
      }

      const sqrtParent = Math.sqrt(node.visits + 1);
      let bestChild = null;
      let bestScore = -Infinity;
      for (const child of node.children.values()) {
        const q = child.visits > 0 ? child.valueSum / child.visits : 0.5;
        const priorBoost = Math.pow(child.edgeProb, 0.45);
        const u = cPuct * priorBoost * (sqrtParent / (1 + child.visits));
        const sc = q + u;
        if (sc > bestScore) {
          bestScore = sc;
          bestChild = child;
        }
      }
      node = bestChild;
      pathNodes.push(node);
      logProb += Math.log(Math.max(1e-12, node.edgeProb));
      pathEvents.push(node.events);
    }

    let simState = node.state;
    let simDepth = node.depth;
    const fullPath = pathEvents.slice();
    let fullLogProb = logProb;
    while (simDepth < cfg.epochs) {
      const { events, prob } = sampleEpochEvents(simState, priors, rng, 0.80);
      simState = applyTransition(simState, events);
      fullPath.push(events);
      fullLogProb += Math.log(Math.max(1e-12, prob));
      simDepth++;
    }

    const regime = cfg.classify(simState);
    const rec = regimeDiscovery[regime];
    rec.visits++;
    if (fullLogProb > rec.maxLogProb) {
      rec.maxLogProb = fullLogProb;
      rec.bestPath = fullPath;
      rec.bestFinalState = simState;
    }

    const plausibilityScore = clamp(1.0 + fullLogProb / (cfg.epochs * 12.0), 0.05, 1.0);
    const noveltyBonus = 0.35 / Math.sqrt(1 + rec.visits / 35.0);
    const reward = plausibilityScore + noveltyBonus;

    for (const pn of pathNodes) {
      pn.visits++;
      pn.valueSum += reward;
    }
  }

  const rootForks = [...root.children.values()]
    .sort((a, b) => b.edgeProb - a.edgeProb)
    .slice(0, 10)
    .map((c) => ({
      events: c.events,
      edgeProb: Number(c.edgeProb.toFixed(5)),
      mctsVisits: c.visits,
      meanValue: Number((c.valueSum / Math.max(1, c.visits)).toFixed(4)),
    }));

  return { iterations, totalUniqueTreeNodes: totalUniqueNodes, regimeDiscovery, rootForks };
}

// ============================================================================
// 6. PHASE 2: MASSIVE UNBIASED MONTE CARLO PROBABILITY INTEGRATOR
// ============================================================================
function runUnbiasedSweep(horizonKey, priors, numRollouts = 120000, seed = 1001) {
  const cfg = HORIZONS[horizonKey];
  const rng = createRng(seed);

  const counts = {};
  const bestPaths = {};
  const stateSums = {};
  const milestoneCounts = {
    rsi_active: 0,
    capex_bust_occurred: 0,
    taiwan_disrupted: 0,
    major_incident_occurred: 0,
    treaty_signed: 0,
    china_silicon_parity: 0,
    catastrophic_event: 0,
    agi_level_cap_ge_3: 0,
    asi_level_cap_ge_4_5: 0,
  };

  const stateKeys = ["cap", "infra", "econ", "concentration", "open_china_parity", "geopol_stress", "governance", "safety_integrity", "physical_science", "societal_backlash"];
  for (const r of Object.keys(TRAJECTORY_META[horizonKey])) {
    counts[r] = 0;
    bestPaths[r] = { logProb: -Infinity, path: null };
    stateSums[r] = Object.fromEntries(stateKeys.map((k) => [k, 0]));
  }
  const globalSums = Object.fromEntries(stateKeys.map((k) => [k, 0]));

  for (let i = 0; i < numRollouts; i++) {
    let s = initialState();
    let logProb = 0;
    const path = [];
    for (let ep = 0; ep < cfg.epochs; ep++) {
      const { events, prob } = sampleEpochEvents(s, priors, rng, 1.0);
      s = applyTransition(s, events);
      logProb += Math.log(Math.max(1e-12, prob));
      path.push(events);
    }

    const regime = cfg.classify(s);
    counts[regime]++;
    if (logProb > bestPaths[regime].logProb) {
      bestPaths[regime] = { logProb, path };
    }

    const rSum = stateSums[regime];
    for (const k of stateKeys) {
      rSum[k] += s[k];
      globalSums[k] += s[k];
    }

    if (s.rsi_active) milestoneCounts.rsi_active++;
    if (s.capex_bust_occurred) milestoneCounts.capex_bust_occurred++;
    if (s.taiwan_disrupted) milestoneCounts.taiwan_disrupted++;
    if (s.major_incident_occurred) milestoneCounts.major_incident_occurred++;
    if (s.treaty_signed) milestoneCounts.treaty_signed++;
    if (s.china_silicon_parity) milestoneCounts.china_silicon_parity++;
    if (s.catastrophic_event) milestoneCounts.catastrophic_event++;
    if (s.cap >= 3.0) milestoneCounts.agi_level_cap_ge_3++;
    if (s.cap >= 4.5) milestoneCounts.asi_level_cap_ge_4_5++;
  }

  const probs = {};
  const meanStates = {};
  for (const r of Object.keys(counts)) {
    probs[r] = counts[r] / numRollouts;
    meanStates[r] = {};
    for (const k of stateKeys) {
      meanStates[r][k] = counts[r] > 0 ? Number((stateSums[r][k] / counts[r]).toFixed(3)) : null;
    }
  }

  const globalMeans = {};
  for (const k of stateKeys) globalMeans[k] = Number((globalSums[k] / numRollouts).toFixed(3));

  const milestones = {};
  for (const [k, v] of Object.entries(milestoneCounts)) milestones[k] = Number((v / numRollouts).toFixed(4));

  return { numRollouts, counts, probs, meanStates, globalMeans, milestones, bestPaths };
}

// ============================================================================
// 7. PHASE 3: MULTI-WORLDVIEW + 150-WORLD BAYESIAN SENSITIVITY ANALYSIS
// ============================================================================
function runSensitivitySweep(horizonKey, nWorlds = 150, rolloutsPerWorld = 2000, seed = 9001) {
  const rng = createRng(seed);
  const regimes = Object.keys(TRAJECTORY_META[horizonKey]);

  const worldviewResults = {};
  for (const [wKey, wPriors] of Object.entries(PRESET_PRIORS)) {
    const res = runUnbiasedSweep(horizonKey, wPriors, 20000, seed + wKey.length * 97);
    worldviewResults[wKey] = {
      name: wPriors.name,
      probs: Object.fromEntries(Object.entries(res.probs).map(([k, v]) => [k, Number(v.toFixed(4))])),
      top3: Object.entries(res.probs)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3)
        .map(([k, p]) => ({ id: k, prob: Number(p.toFixed(4)) })),
    };
  }

  const samples = {};
  const rank1Count = {};
  const top3Count = {};
  for (const r of regimes) {
    samples[r] = [];
    rank1Count[r] = 0;
    top3Count[r] = 0;
  }

  for (let w = 0; w < nWorlds; w++) {
    const p = samplePerturbedPriors(rng, 0.25);
    const res = runUnbiasedSweep(horizonKey, p, rolloutsPerWorld, seed + 5000 + w * 13);
    const ranked = Object.entries(res.probs).sort((a, b) => b[1] - a[1]);
    rank1Count[ranked[0][0]]++;
    for (let j = 0; j < 3; j++) top3Count[ranked[j][0]]++;
    for (const r of regimes) samples[r].push(res.probs[r]);
  }

  const sensitivityStats = {};
  for (const r of regimes) {
    const arr = samples[r].sort((a, b) => a - b);
    sensitivityStats[r] = {
      p05: Number(arr[Math.floor(0.05 * arr.length)].toFixed(4)),
      p50: Number(arr[Math.floor(0.50 * arr.length)].toFixed(4)),
      p95: Number(arr[Math.floor(0.95 * arr.length)].toFixed(4)),
      rank1Rate: Number((rank1Count[r] / nWorlds).toFixed(3)),
      top3Rate: Number((top3Count[r] / nWorlds).toFixed(3)),
    };
  }

  return { worldviewResults, sensitivityStats, nWorlds, rolloutsPerWorld };
}

// ============================================================================
// 8. MAIN EXECUTION & EXPORT
// ============================================================================
function main() {
  const t0 = Date.now();
  const outDir = path.join(__dirname, "results");
  fs.mkdirSync(outDir, { recursive: true });

  const fullReport = {
    generatedAt: new Date().toISOString(),
    baselineAnchor: "2026-11-28",
    methodology: {
      unifiedStepYears: 1.0,
      mctsIterationsPerHorizon: 25000,
      unbiasedRolloutsPerHorizon: 120000,
      sensitivityWorldsPerHorizon: 150,
      sensitivityRolloutsPerWorld: 2000,
      namedWorldviewsPerHorizon: 5,
      namedWorldviewRollouts: 20000,
      compoundActionsPerEpoch: 768,
      totalEvaluationsAllHorizons: 3 * (25000 + 120000 + 5 * 20000 + 150 * 2000),
    },
    horizons: {},
  };

  for (const [idx, hKey] of ["3yr", "5yr", "10yr"].entries()) {
    const cfg = HORIZONS[hKey];
    console.log(`\n=== Running ${cfg.label} (${cfg.epochs} annual epochs) ===`);

    const mcts = runMCTSSweep(hKey, 25000, 100 + idx * 1000);
    console.log(`  [Phase 1 MCTS] 25,000 iterations -> ${mcts.totalUniqueTreeNodes} unique tree nodes expanded.`);

    const mc = runUnbiasedSweep(hKey, PRESET_PRIORS.empirical_baseline, 120000, 2000 + idx * 1000);
    console.log(`  [Phase 2 Unbiased MC] 120,000 rollouts complete.`);

    const sens = runSensitivitySweep(hKey, 150, 2000, 9000 + idx * 1000);
    console.log(`  [Phase 3 Sensitivity] 5 named worldviews + 150 perturbed worlds (400,000 rollouts) complete.`);

    const ranked = Object.keys(TRAJECTORY_META[hKey])
      .map((id) => {
        const meta = TRAJECTORY_META[hKey][id];
        const mctsRec = mcts.regimeDiscovery[id];
        const mcPath = mc.bestPaths[id];
        const bestMapPath = mctsRec.maxLogProb >= mcPath.logProb ? mctsRec.bestPath : mcPath.path;
        return {
          id,
          title: meta.title,
          valence: meta.valence,
          summary: meta.summary,
          probability: Number(mc.probs[id].toFixed(4)),
          probabilityPct: Number((mc.probs[id] * 100).toFixed(2)),
          ci90Pct: [
            Number((sens.sensitivityStats[id].p05 * 100).toFixed(1)),
            Number((sens.sensitivityStats[id].p95 * 100).toFixed(1)),
          ],
          rank1Stability: sens.sensitivityStats[id].rank1Rate,
          top3Stability: sens.sensitivityStats[id].top3Rate,
          mctsTreeVisits: mctsRec.visits,
          unbiasedCount: mc.counts[id],
          meanFinalState: mc.meanStates[id],
          mapCausalPath: bestMapPath,
        };
      })
      .sort((a, b) => b.probability - a.probability)
      .map((item, rankIdx) => ({ rank: rankIdx + 1, ...item }));

    console.log(`  Global Milestones (${hKey}):`, JSON.stringify(mc.milestones));
    console.log(`  Global Mean State (${hKey}):`, JSON.stringify(mc.globalMeans));
    console.log(`  Ranked Trajectories (${hKey}):`);
    for (const r of ranked) {
      console.log(
        `    #${String(r.rank).padStart(2)} | ${r.probabilityPct.toFixed(2).padStart(5)}% [${r.ci90Pct[0].toFixed(1)}-${r.ci90Pct[1].toFixed(1)}%] | Top3=${(r.top3Stability * 100).toFixed(0).padStart(3)}% | ${r.id} (${r.valence})`
      );
    }

    fullReport.horizons[hKey] = {
      config: { label: cfg.label, epochs: cfg.epochs, stepYears: 1.0, endYear: cfg.endYear },
      mctsStats: {
        iterations: mcts.iterations,
        totalUniqueTreeNodes: mcts.totalUniqueTreeNodes,
        topEpoch1Forks: mcts.rootForks,
      },
      globalMeanFinalState: mc.globalMeans,
      milestoneIncidences: mc.milestones,
      rankedTrajectories: ranked,
      worldviewComparison: sens.worldviewResults,
    };

    const csvLines = [
      "rank,id,title,valence,probability_pct,ci90_low_pct,ci90_high_pct,rank1_stability,top3_stability,mcts_visits,unbiased_count",
      ...ranked.map(
        (r) =>
          `${r.rank},"${r.id}","${r.title.replace(/"/g, '""')}","${r.valence}",${r.probabilityPct},${r.ci90Pct[0]},${r.ci90Pct[1]},${r.rank1Stability},${r.top3Stability},${r.mctsTreeVisits},${r.unbiasedCount}`
      ),
    ];
    fs.writeFileSync(path.join(outDir, `rankings_${hKey}.csv`), csvLines.join("\n"), "utf8");
  }

  fs.writeFileSync(
    path.join(outDir, "mcts_full_results.json"),
    JSON.stringify(fullReport, null, 2),
    "utf8"
  );

  const elapsed = ((Date.now() - t0) / 1000).toFixed(2);
  console.log(`\nCompleted ${fullReport.methodology.totalEvaluationsAllHorizons.toLocaleString()} trajectory evaluations across all 3 horizons in ${elapsed}s.`);
  console.log(`Saved full results to ${path.join(outDir, "mcts_full_results.json")}`);
}

main();
