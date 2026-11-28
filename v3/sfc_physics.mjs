/**
 * v3 Stock-Flow Consistent (SFC) Quarterly World Physics Engine.
 *
 * Implements:
 * 1. Physical construction FIFO pipelines (4-yr GW power/DC queue, 5-yr fab build queues, 4-yr GPU depreciation).
 * 2. Training-vs-Inference compute cannibalization (agentic test-time compute competes for fleet FLOPs).
 * 3. Endogenous balance-sheet accounting (AI revenue vs. 12% capital recovery + 3x EY enterprise overhead,
 *    circular financing exposure, hyperscaler core FCF buffer, endogenous credit spreads).
 * 4. 5-axis jagged capability vectors for US Closed, Open-Weight Global, and China Sovereign stacks
 *    with RLVR-to-AI-R&D generalization, physical wet-lab/robotics constraints, and state weight exfiltration.
 * 5. Hawkes self-exciting jump cascades (financial contagion, cyber/bio shocks, geopolitical crises).
 * 6. Macroeconomic cycle (real rates, output gap, US electoral clock, aging-demography labor pull).
 */

import { DT_YEARS } from "./config.mjs";

export function createRng(seed) {
  let a = seed >>> 0;
  return function rng() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function randn(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

/** Heavy-tailed Student-t(df=4) innovation for macro/capability shocks. */
export function randStudentT4(rng) {
  const z = randn(rng);
  let chi2 = 0;
  for (let i = 0; i < 4; i++) {
    const g = randn(rng);
    chi2 += g * g;
  }
  return z / Math.sqrt(chi2 / 4.0);
}

export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function cloneState(s) {
  return {
    ...s,
    gw_pipeline: s.gw_pipeline.slice(),
    fab_nontaiwan_pipeline: s.fab_nontaiwan_pipeline.slice(),
    fab_china_pipeline: s.fab_china_pipeline.slice(),
    gpu_vintages: s.gpu_vintages.slice(),
    cap_us_closed: { ...s.cap_us_closed },
    cap_open_global: { ...s.cap_open_global },
    cap_china_sovereign: { ...s.cap_china_sovereign },
    last_actions: s.last_actions ? { ...s.last_actions } : null,
  };
}

export function meanCapability(vec) {
  return (
    0.22 * vec.code_math +
    0.24 * vec.long_horizon_agency +
    0.24 * vec.ai_rd +
    0.12 * vec.cyber_bio +
    0.18 * vec.physical_wetlab
  );
}

/**
 * Compute key balance-sheet & physical ratios used by both physics and strategic agents.
 */
export function computeDiagnostics(s, params) {
  const totalFleetCompute = s.gpu_vintages.reduce((a, b) => a + b, 0);
  const powerShortfallGw = Math.max(0, s.gw_demand - s.gw_energized);
  const powerAdequacy = clamp(s.gw_energized / Math.max(1.0, s.gw_demand), 0.35, 1.35);

  // Required annual revenue for a 12% capital recovery on cumulative recent capex + opex
  // Approximation: 4-yr depreciation + 12% hurdle => ~0.33 * annual capex steady state + energy opex
  const annualPowerOpex = s.gw_energized * 0.65 * s.electricity_price_index; // ~$0.65B/GW-yr
  const requiredDirectRev = 0.34 * s.hyperscaler_capex_annual + annualPowerOpex + 0.06 * s.ai_debt_stock;
  const roiCoverage = s.ai_end_user_revenue_annual / Math.max(25.0, requiredDirectRev);

  // Hyperscaler net FCF after AI capex (negative FCF triggers capital market scrutiny)
  const hyperscalerNetFcf =
    s.hyperscaler_core_fcf_annual + 0.55 * s.ai_end_user_revenue_annual - s.hyperscaler_capex_annual;

  const leverageRatio =
    (s.ai_debt_stock + 0.45 * s.circular_financing_stock) /
    Math.max(120.0, s.hyperscaler_core_fcf_annual + s.ai_end_user_revenue_annual);

  const usMean = meanCapability(s.cap_us_closed);
  const openMean = meanCapability(s.cap_open_global);
  const chinaMean = meanCapability(s.cap_china_sovereign);

  const cyberBioMargin = s.cyber_bio_defense - Math.max(s.cap_us_closed.cyber_bio, s.cap_open_global.cyber_bio * 1.05);

  return {
    totalFleetCompute,
    powerShortfallGw,
    powerAdequacy,
    requiredDirectRev,
    roiCoverage,
    hyperscalerNetFcf,
    leverageRatio,
    usMean,
    openMean,
    chinaMean,
    usOpenGap: usMean - openMean,
    usChinaGap: usMean - chinaMean,
    cyberBioMargin,
    enterpriseEffectiveValueRatio:
      (usMean * 0.42 + openMean * 0.25) / Math.max(0.8, params.enterprise_overhead_mult * 0.42),
  };
}

/**
 * Advance the world by one quarter (dt = 0.25 yr) given strategic actions from all 6 actors.
 *
 * @param {object} prevState
 * @param {object} actions - { us_closed, open_disruptors, china_stack, capital_markets, us_gov, middle_powers }
 * @param {object} params  - Structural parameters (BASELINE_PARAMS or Sobol sample)
 * @param {function} rng   - PRNG returning [0, 1)
 * @returns {object} nextState
 */
export function stepQuarter(prevState, actions, params, rng) {
  const s = cloneState(prevState);
  s.quarter += 1;
  s.year = Number((prevState.year + DT_YEARS).toFixed(2));
  s.last_actions = { ...actions };

  const diag = computeDiagnostics(prevState, params);
  const dt = DT_YEARS;

  // ==========================================================================
  // 1. MACROECONOMIC & POLITICAL CLOCK
  // ==========================================================================
  // Correlated heavy-tailed macro innovation (recessions / rate shocks)
  const macroShock = clamp(randStudentT4(rng) * 0.0055, -0.032, 0.022);
  s.macro_output_gap = clamp(
    0.84 * prevState.macro_output_gap + macroShock + 0.002 * (prevState.gdp_ai_lift_pct - 0.4),
    -0.06,
    0.04
  );

  // Real interest rate responds to inflation (electricity + capex overheating) & output gap
  const targetRate = clamp(
    0.018 + 0.35 * s.macro_output_gap + 0.025 * Math.max(0, prevState.electricity_price_index - 1.05),
    -0.005,
    0.055
  );
  s.real_interest_rate = clamp(
    prevState.real_interest_rate + 0.22 * (targetRate - prevState.real_interest_rate) + randn(rng) * 0.002,
    -0.01,
    0.065
  );

  // Aging-demography structural automation pull rises steadily into 2030s
  s.demographic_pull = clamp(prevState.demographic_pull + 0.011, 0.1, 0.85);

  // US Presidential Election Window (Q4 of 2028, 2032, 2036 -> year % 4 === 0.75)
  const isUsElectionQuarter = Math.abs((s.year - 0.75) % 4) < 0.01 && s.year >= 2028.0;
  if (isUsElectionQuarter) {
    // Voters punish acute displacement, electricity inflation, and uncontained incidents
    const voterShift =
      -0.85 * Math.max(0, prevState.white_collar_displacement_rate - 0.06) -
      0.55 * Math.max(0, prevState.electricity_price_index - 1.15) -
      0.30 * Math.min(2, prevState.major_cyber_bio_incidents) +
      0.40 * Math.max(0, prevState.gdp_ai_lift_pct - 0.75) +
      randn(rng) * 0.32;
    s.us_political_stance = clamp(0.45 * prevState.us_political_stance + voterShift, -1.0, 1.0);
  }

  // ==========================================================================
  // 2. HAWKES SELF-EXCITING CRISIS JUMPS (Financial, Cyber/Bio, Geopolitical)
  // ==========================================================================
  // Decay intensities toward endogenous baselines
  const baseFinHaz =
    0.006 +
    params.credit_crunch_sensitivity *
      (0.045 * Math.max(0, 0.72 - diag.roiCoverage) +
        0.032 * Math.max(0, diag.leverageRatio - 0.85) +
        0.020 * Math.max(0, s.real_interest_rate - 0.028) +
        0.025 * Math.max(0, -s.macro_output_gap * 25));

  const baseCyberBioHaz =
    0.005 +
    0.026 * Math.max(0, prevState.cap_us_closed.cyber_bio - 1.6) * params.cyber_offense_asymmetry +
    0.022 * Math.max(0, -diag.cyberBioMargin + 0.15) * params.cyber_offense_asymmetry +
    0.015 * Math.max(0, prevState.cap_open_global.cyber_bio - 2.0) -
    0.016 * prevState.governance_bindingness;

  const baseGeopolHaz =
    (params.taiwan_base_hazard * dt) *
    (0.65 + 1.25 * prevState.geopol_tension) *
    (actions.china_stack === "rare_earth_or_taiwan_coercion" ? 2.1 : 1.0) *
    (prevState.treaty_strength > 0.55 ? 0.35 : 1.0) *
    (prevState.taiwan_ruptured ? 0.20 : 1.0);

  s.hawkes_financial = clamp(0.70 * prevState.hawkes_financial + 0.30 * Math.max(0.002, baseFinHaz), 0.002, 0.45);
  s.hawkes_cyber_bio = clamp(0.72 * prevState.hawkes_cyber_bio + 0.28 * Math.max(0.002, baseCyberBioHaz), 0.002, 0.40);
  s.hawkes_geopol = clamp(0.78 * prevState.hawkes_geopol + 0.22 * Math.max(0.001, baseGeopolHaz), 0.001, 0.25);

  // Sample jump events (Poisson 1 - exp(-lambda))
  const finJump = rng() < 1.0 - Math.exp(-s.hawkes_financial);
  const cyberBioJump = rng() < 1.0 - Math.exp(-s.hawkes_cyber_bio);
  const taiwanJump = !prevState.taiwan_ruptured && rng() < 1.0 - Math.exp(-s.hawkes_geopol);

  // Cross-excitation on jumps!
  if (finJump) {
    s.hawkes_financial = clamp(s.hawkes_financial + 0.08, 0, 0.45); // neocloud contagion
    s.capex_bust_count += 1;
  }
  if (cyberBioJump) {
    s.hawkes_cyber_bio = clamp(s.hawkes_cyber_bio + 0.06, 0, 0.40);
    s.hawkes_geopol = clamp(s.hawkes_geopol + 0.015, 0, 0.25);
    s.major_cyber_bio_incidents += 1;
  }
  if (taiwanJump) {
    s.taiwan_ruptured = true;
    s.taiwan_rupture_quarter = s.quarter;
    s.hawkes_financial = clamp(s.hawkes_financial + 0.14, 0, 0.45);
    s.geopol_tension = clamp(s.geopol_tension + 0.55, 0, 1.5);
  }

  // ==========================================================================
  // 3. PHYSICAL INFRASTRUCTURE STOCK-FLOW & PIPELINE UPDATES
  // ==========================================================================
  // Energize oldest quarter of GW pipeline (damped by grid permitting & NIMBY backlash)
  const permittingYield = clamp(
    (1.0 / params.grid_fab_lead_friction) *
      (1.0 - 0.30 * Math.max(0, prevState.public_backlash - 0.50)) *
      (actions.us_gov === "deregulate_accelerate" ? 1.15 : 1.0) *
      (actions.middle_powers === "gulf_sovereign_capital_bridge" ? 1.08 : 1.0),
    0.45,
    1.35
  );
  const gwCompleted = s.gw_pipeline.shift() * permittingYield;
  s.gw_energized = Math.max(20.0, prevState.gw_energized + gwCompleted);

  // Commit NEW GW into back of 16-quarter pipeline based on current Capex & Market regime
  const capexActionMult =
    actions.capital_markets === "supercycle_leverage"
      ? 1.16
      : actions.capital_markets === "capex_discipline"
        ? 0.90
        : 0.58; // credit_freeze_deleveraging

  const newGwCommit =
    clamp((prevState.hyperscaler_capex_annual / 85.0) * capexActionMult * (finJump ? 0.55 : 1.0), 1.5, 22.0);
  s.gw_pipeline.push(newGwCommit);

  // Leading-edge wafer supply (Taiwan vs Non-Taiwan vs China domestic)
  const nontaiwanFabAdded =
    s.fab_nontaiwan_pipeline.shift() *
    (actions.middle_powers === "allied_supply_expansion" ? 1.20 : 0.95) /
    Math.sqrt(params.grid_fab_lead_friction);
  const chinaFabAdded =
    s.fab_china_pipeline.shift() *
    params.china_indigenization_rate *
    (actions.china_stack === "domestic_fab_blitz" ? 1.35 : 0.95) *
    (1.0 - 0.25 * prevState.export_control_strictness);

  s.wafer_allied_nontaiwan = prevState.wafer_allied_nontaiwan + nontaiwanFabAdded;
  s.wafer_china_domestic = prevState.wafer_china_domestic + chinaFabAdded;

  if (taiwanJump) {
    s.wafer_tsmc = prevState.wafer_tsmc * 0.18; // ~82% immediate loss of Taiwan leading-edge supply
  } else if (s.taiwan_ruptured) {
    // Slow partial recovery / rerouting over years
    s.wafer_tsmc = clamp(prevState.wafer_tsmc + 0.015, 0.10, 0.55);
  } else {
    s.wafer_tsmc = prevState.wafer_tsmc + 0.022;
  }

  // New fab commitments into 20-quarter (5-yr) pipelines
  const emergencyAlliedFab = s.taiwan_ruptured ? 1.65 : 1.0;
  s.fab_nontaiwan_pipeline.push(
    clamp(0.022 * capexActionMult * emergencyAlliedFab * (actions.middle_powers === "allied_supply_expansion" ? 1.25 : 1.0), 0.005, 0.08)
  );
  s.fab_china_pipeline.push(
    clamp(0.020 * params.china_indigenization_rate * (actions.china_stack === "domestic_fab_blitz" ? 1.40 : 1.0), 0.005, 0.07)
  );

  // HBM memory adequacy (recovers gradually from 2026-2027 crunch unless Taiwan/Korea disrupted)
  const hbmRecovery =
    (actions.middle_powers === "allied_supply_expansion" ? 0.045 : 0.025) -
    (taiwanJump ? 0.35 : 0.0) -
    (actions.china_stack === "rare_earth_or_taiwan_coercion" ? 0.04 : 0.0);
  s.hbm_adequacy = clamp(prevState.hbm_adequacy + hbmRecovery, 0.30, 1.15);

  // GPU Fleet vintage retirement (4-year depreciation) & new shipment constrained by Capex, Wafers, Power, HBM
  const retiredVintage = s.gpu_vintages.shift();
  const globalWaferSupply = s.wafer_tsmc + s.wafer_allied_nontaiwan + 0.55 * s.wafer_china_domestic;
  const physicalCeiling =
    Math.min(globalWaferSupply * 24.0, (s.gw_energized / 4.5) * s.hbm_adequacy);
  const financialShipment = (prevState.hyperscaler_capex_annual / 42.0) * capexActionMult;
  const newGpuShipment = Math.max(1.0, Math.min(physicalCeiling, financialShipment));
  s.gpu_vintages.push(newGpuShipment);

  // ==========================================================================
  // 4. FINANCIAL BALANCE SHEET & CREDIT SPREAD DYNAMICS
  // ==========================================================================
  // Credit spread reacts to leverage, ROI shortfall, financial jumps, and macro rates
  const targetSpread = clamp(
    115 +
      240 * Math.max(0, 0.85 - diag.roiCoverage) * params.credit_crunch_sensitivity +
      135 * Math.max(0, diag.leverageRatio - 0.75) +
      (finJump ? 260 : 0) +
      (taiwanJump ? 220 : 0) +
      1400 * Math.max(0, -s.macro_output_gap),
    80,
    950
  );
  s.credit_spread_bps = clamp(0.62 * prevState.credit_spread_bps + 0.38 * targetSpread, 75, 1000);

  // Endogenous Hyperscaler Capex adjustment
  let capexGrowth =
    actions.capital_markets === "supercycle_leverage"
      ? 0.055
      : actions.capital_markets === "capex_discipline"
        ? -0.015
        : -0.11; // credit freeze
  if (finJump) capexGrowth -= 0.14;
  if (taiwanJump) capexGrowth -= 0.12;
  if (actions.middle_powers === "gulf_sovereign_capital_bridge") capexGrowth += 0.025;
  if (diag.roiCoverage > 1.05) capexGrowth += 0.03;

  s.hyperscaler_capex_annual = clamp(prevState.hyperscaler_capex_annual * (1.0 + capexGrowth), 120.0, 2800.0);
  if (s.hyperscaler_capex_annual > s.peak_capex_annual) {
    s.peak_capex_annual = s.hyperscaler_capex_annual;
  }
  const currDrawdown = (s.peak_capex_annual - s.hyperscaler_capex_annual) / Math.max(1, s.peak_capex_annual);
  s.max_capex_drawdown = Math.max(prevState.max_capex_drawdown, currDrawdown);

  // Debt & circular financing stock-flow
  const quarterlyFcfGap = Math.max(0, -diag.hyperscalerNetFcf) * dt;
  const debtRepayment = Math.max(0, diag.hyperscalerNetFcf) * dt * 0.35 + (finJump ? prevState.ai_debt_stock * 0.18 : 0);
  s.ai_debt_stock = clamp(prevState.ai_debt_stock + quarterlyFcfGap * 0.85 - debtRepayment, 20.0, 3500.0);

  const circularChange =
    finJump
      ? -0.35 * prevState.circular_financing_stock
      : actions.capital_markets === "supercycle_leverage"
        ? 0.04 * prevState.circular_financing_stock
        : -0.05 * prevState.circular_financing_stock;
  s.circular_financing_stock = clamp(prevState.circular_financing_stock + circularChange, 20.0, 2600.0);

  // Token price deflation (faster under open-weight dumping & high algorithmic efficiency)
  const openDumpFactor = actions.open_disruptors === "efficiency_open_dump" ? 0.11 : 0.055;
  s.token_price_index = Math.max(0.02, prevState.token_price_index * (1.0 - openDumpFactor));

  // Enterprise Adoption S-curve (explicitly slowed by EY 3x deployment overhead & backlash, accelerated by capability & demographic pull)
  const netEnterpriseValue =
    (0.45 * prevState.cap_us_closed.long_horizon_agency +
      0.30 * prevState.cap_us_closed.code_math +
      0.25 * prevState.cap_open_global.code_math) /
    params.enterprise_overhead_mult;
  const adoptionVelocity =
    0.045 *
    Math.max(0.05, netEnterpriseValue - 0.18) *
    (1.0 + 0.55 * s.demographic_pull) *
    (1.0 - 0.35 * prevState.public_backlash) *
    (1.0 + 5.0 * s.macro_output_gap) *
    (1.0 - prevState.enterprise_adoption_frac);
  s.enterprise_adoption_frac = clamp(prevState.enterprise_adoption_frac + adoptionVelocity, 0.01, 0.92);

  // Endogenous Direct AI Revenue ($B/yr): Volume grows nonlinearly with adoption + physical AI, tempered by token price deflation & open margin compression
  const marginCompression =
    actions.open_disruptors === "efficiency_open_dump" && diag.usOpenGap < 0.35 ? 0.88 : 1.0;
  const physicalRevAdd = 65.0 * Math.pow(Math.max(0, prevState.cap_us_closed.physical_wetlab - 1.2), 1.45);
  const targetRevenue =
    (1400.0 * s.enterprise_adoption_frac * (0.45 + 0.25 * diag.usMean) * marginCompression + physicalRevAdd) *
    (1.0 + 3.0 * s.macro_output_gap);
  s.ai_end_user_revenue_annual = clamp(
    0.72 * prevState.ai_end_user_revenue_annual + 0.28 * Math.max(20.0, targetRevenue),
    15.0,
    6500.0
  );

  // Core hyperscaler FCF grows moderately with macro + AI cloud uplift
  s.hyperscaler_core_fcf_annual = clamp(
    prevState.hyperscaler_core_fcf_annual * (1.0 + 0.012 + 0.4 * s.macro_output_gap),
    220.0,
    1800.0
  );

  // Electricity price & DC demand feedback
  const inferenceGrowth =
    0.04 + 0.12 * s.enterprise_adoption_frac + (actions.us_closed === "inference_monetization_pivot" ? 0.04 : 0);
  s.gw_demand = clamp(
    prevState.gw_demand * (1.0 + inferenceGrowth * 0.55) + (s.hyperscaler_capex_annual / 160.0),
    35.0,
    750.0
  );
  const powerTightness = Math.max(0, (s.gw_demand - s.gw_energized) / Math.max(10, s.gw_energized));
  s.electricity_price_index = clamp(
    0.85 * prevState.electricity_price_index + 0.15 * (1.0 + 0.85 * powerTightness),
    0.85,
    1.85
  );

  // ==========================================================================
  // 5. TRAINING VS. INFERENCE CANNIBALIZATION & 5-AXIS JAGGED CAPABILITIES
  // ==========================================================================
  const totalFleet = s.gpu_vintages.reduce((a, b) => a + b, 0);
  const targetInfShare = clamp(
    0.32 +
      0.52 * s.enterprise_adoption_frac +
      (actions.us_closed === "inference_monetization_pivot" ? 0.12 : 0) -
      (actions.us_closed === "aggressive_rsi_scale" ? 0.08 : 0),
    0.25,
    0.90
  );
  s.inference_share_of_compute = clamp(0.75 * prevState.inference_share_of_compute + 0.25 * targetInfShare, 0.22, 0.92);

  // Net training compute available (cannibalized if inference_share -> 0.90!)
  const netTrainingCompute = totalFleet * (1.0 - s.inference_share_of_compute) * diag.powerAdequacy;

  // Quarterly algorithmic efficiency progress (boosted by AI R&D automation!)
  const rdMultiplier =
    prevState.cap_us_closed.ai_rd >= 3.2
      ? 1.0 + 0.45 * params.rlvr_to_rd_generalization * (prevState.cap_us_closed.ai_rd - 3.0)
      : 1.0;
  const openAlgoBoost = actions.open_disruptors === "efficiency_open_dump" ? 1.12 : 1.0;
  const quarterlyAlgoMult = Math.pow(params.algo_efficiency_rate, dt * rdMultiplier * openAlgoBoost * (0.9 + 0.2 * rng()));
  s.algo_efficiency_cum = prevState.algo_efficiency_cum * quarterlyAlgoMult;

  // Log-effective training drive (diminishing returns on pure pre-training scale unless RSI unlocks)
  const effectiveTrainingScale = Math.log2(1.0 + netTrainingCompute * s.algo_efficiency_cum);
  const scaleDelta = Math.max(0.01, (effectiveTrainingScale - Math.log2(1.0 + Math.max(1, retiredVintage + totalFleet * 0.45) * prevState.algo_efficiency_cum)) * 0.45 + 0.085);

  const labEffortMult =
    actions.us_closed === "aggressive_rsi_scale"
      ? 1.22
      : actions.us_closed === "secret_internal_hoard"
        ? 1.15
        : actions.us_closed === "safety_gated_scale"
          ? 0.88
          : 0.92; // inference_monetization_pivot

  const govThrottle =
    actions.us_gov === "binding_compute_licensing_and_treaty" && prevState.governance_bindingness > 0.60 ? 0.76 : 1.0;

  // Heavy-tailed breakthrough / wall noise
  const techNoise = clamp(1.0 + randStudentT4(rng) * 0.18, 0.35, 1.95);

  // RSI feedback loop (activates when AI R&D >= 4.2, i.e., approaching AL5 autonomous research)
  if (prevState.cap_us_closed.ai_rd >= 4.2) {
    s.rsi_activated = true;
    if (s.rsi_quarter < 0) s.rsi_quarter = s.quarter;
  }
  const rsiBoost = s.rsi_activated ? 1.0 + 0.38 * params.rlvr_to_rd_generalization * Math.min(2.5, prevState.cap_us_closed.ai_rd - 3.8) : 1.0;

  const baseDrive = scaleDelta * labEffortMult * govThrottle * techNoise * rsiBoost;

  // Update 5 JAGGED AXES for US Closed Frontier
  // 1. Code/Math (verifiable -> fastest scaling!)
  s.cap_us_closed.code_math = clamp(prevState.cap_us_closed.code_math + baseDrive * 1.28, 0, 10.0);
  // 2. Long-horizon enterprise agency (error-compounding damping above 4.0)
  const agencyDamp = prevState.cap_us_closed.long_horizon_agency > 4.0 ? 0.72 : 1.0;
  s.cap_us_closed.long_horizon_agency = clamp(
    prevState.cap_us_closed.long_horizon_agency + baseDrive * 0.98 * agencyDamp,
    0,
    10.0
  );
  // 3. Automated AI R&D (depends critically on RLVR-to-judgment generalization!)
  const rdBridge = 0.45 + 0.95 * params.rlvr_to_rd_generalization;
  const rdDamp = prevState.cap_us_closed.ai_rd > 5.8 && !s.rsi_activated ? 0.65 : 1.0;
  s.cap_us_closed.ai_rd = clamp(prevState.cap_us_closed.ai_rd + baseDrive * rdBridge * rdDamp, 0, 10.0);
  // 4. Cyber/Bio Dual-Use (tracks code_math + wetlab)
  s.cap_us_closed.cyber_bio = clamp(prevState.cap_us_closed.cyber_bio + baseDrive * 1.05, 0, 10.0);
  // 5. Physical / Wet-Lab / Humanoid Robotics (constrained by real-world hardware & sim-to-real friction!)
  const physDamp = prevState.cap_us_closed.physical_wetlab > 3.0 ? 0.68 : 0.82;
  s.cap_us_closed.physical_wetlab = clamp(
    prevState.cap_us_closed.physical_wetlab + baseDrive * 0.74 * physDamp * (0.85 + 0.30 * diag.powerAdequacy),
    0,
    9.0
  );

  // Internal-vs-public overhang
  const overhangDelta =
    actions.us_closed === "secret_internal_hoard"
      ? 0.08
      : actions.us_closed === "aggressive_rsi_scale"
        ? 0.04
        : actions.us_closed === "safety_gated_scale"
          ? 0.02
          : -0.03;
  s.us_internal_overhang = clamp(
    prevState.us_internal_overhang + overhangDelta + (s.rsi_activated ? 0.05 : 0) - 0.04 * prevState.treaty_strength,
    0.05,
    2.2
  );

  // Open-Weight Global & China Sovereign catch-up (distillation, algorithmic efficiency, domestic silicon)
  const openCatchupRate =
    (actions.open_disruptors === "efficiency_open_dump" ? 0.24 : 0.14) *
    (0.75 + 0.18 * params.algo_efficiency_rate);
  const chinaSiliconRatio = clamp(
    (s.wafer_china_domestic * 4.5) / Math.max(0.25, s.wafer_tsmc + s.wafer_allied_nontaiwan),
    0.15,
    1.15
  );
  const chinaCatchupRate =
    (0.14 + 0.14 * chinaSiliconRatio) *
    (actions.china_stack === "open_weight_softpower" ? 1.15 : 1.0) *
    (1.0 - 0.18 * prevState.export_control_strictness);

  // State-level Model Weight Exfiltration / Espionage Check!
  const espionageHaz =
    params.espionage_leak_rate *
    dt *
    (0.7 + 0.9 * prevState.us_internal_overhang + 0.6 * Math.max(0, diag.usChinaGap)) *
    (actions.china_stack === "espionage_and_arbitrage" ? 2.1 : 1.0) *
    (1.0 - 0.65 * prevState.us_infosec_hardening);
  const espionageLeak = rng() < 1.0 - Math.exp(-Math.max(0, espionageHaz));
  if (espionageLeak) {
    s.espionage_leaks += 1;
    s.geopol_tension = clamp(s.geopol_tension + 0.14, 0, 1.5);
  }

  for (const axis of ["code_math", "long_horizon_agency", "ai_rd", "cyber_bio", "physical_wetlab"]) {
    const usPublic = Math.max(0, s.cap_us_closed[axis] - 0.45 * s.us_internal_overhang);
    const physBonusChina = axis === "physical_wetlab" ? 0.045 : 0.0; // China manufacturing/robotics advantage

    const openTarget = usPublic * (actions.open_disruptors === "efficiency_open_dump" ? 0.96 : 0.88);
    s.cap_open_global[axis] = clamp(
      prevState.cap_open_global[axis] +
        Math.max(0.02, (openTarget - prevState.cap_open_global[axis]) * openCatchupRate) +
        (espionageLeak ? 0.25 * Math.max(0, s.cap_us_closed[axis] - prevState.cap_open_global[axis]) : 0),
      0,
      9.8
    );

    const chinaTarget = s.cap_us_closed[axis] * (0.85 + 0.18 * chinaSiliconRatio);
    s.cap_china_sovereign[axis] = clamp(
      prevState.cap_china_sovereign[axis] +
        Math.max(0.02, (chinaTarget - prevState.cap_china_sovereign[axis]) * chinaCatchupRate) +
        physBonusChina +
        (espionageLeak ? 0.60 * Math.max(0, s.cap_us_closed[axis] - prevState.cap_china_sovereign[axis]) : 0),
      0,
      9.8
    );
  }

  // ==========================================================================
  // 6. SAFETY, CYBER/BIO DEFENSE, LABOR, GOVERNANCE & CATASTROPHIC TAIL
  // ==========================================================================
  // Defensive cyber/bio scales with AI capability + safety investment
  const safetyFocus =
    (actions.us_closed === "safety_gated_scale" ? 1.28 : actions.us_closed === "aggressive_rsi_scale" ? 0.82 : 1.0) *
    (actions.us_gov === "national_security_cooption" || actions.us_gov === "binding_compute_licensing_and_treaty" ? 1.15 : 1.0);
  s.cyber_bio_defense = clamp(
    prevState.cyber_bio_defense + baseDrive * 0.96 * params.safety_defense_scaling * safetyFocus,
    0,
    10.0
  );

  // Technical alignment assurance erodes under fast unverified RSI, recovers under safety gating & treaties
  const alignDelta =
    0.014 * params.safety_defense_scaling * safetyFocus -
    (s.rsi_activated ? 0.042 : 0.008) -
    (cyberBioJump ? 0.08 : 0) +
    (actions.us_gov === "binding_compute_licensing_and_treaty" ? 0.025 : 0);
  s.alignment_assurance = clamp(prevState.alignment_assurance + alignDelta, 0.02, 0.98);

  // Infosec hardening rises after espionage leaks or national-security co-option
  s.us_infosec_hardening = clamp(
    prevState.us_infosec_hardening +
      (espionageLeak ? 0.12 : 0.01) +
      (actions.us_gov === "national_security_cooption" ? 0.06 : 0),
    0.15,
    0.95
  );

  // Catastrophic Loss-of-Control / Bio-Cyber Tail Trigger
  // Requires high dual-use/RSI capability AND severe alignment/defense breakdown during a shock
  if (
    !s.catastrophic_failure &&
    ((cyberBioJump && s.cap_us_closed.cyber_bio >= 5.2 && s.alignment_assurance <= 0.24) ||
      (s.rsi_activated && s.cap_us_closed.ai_rd >= 6.8 && s.alignment_assurance <= 0.18 && rng() < 0.18))
  ) {
    s.catastrophic_failure = true;
  }

  // Labor displacement & GDP productivity lift
  const dispDelta =
    0.018 *
    Math.max(0, s.enterprise_adoption_frac - 0.08) *
    (0.6 + 0.25 * prevState.cap_us_closed.long_horizon_agency) *
    (1.0 - 0.35 * s.demographic_pull);
  s.white_collar_displacement_rate = clamp(prevState.white_collar_displacement_rate + dispDelta, 0.0, 0.55);

  const targetGdpLift =
    0.35 +
    2.6 * s.enterprise_adoption_frac * (0.5 + 0.15 * diag.usMean) +
    0.45 * Math.max(0, s.cap_us_closed.physical_wetlab - 1.5) -
    1.8 * Math.max(0, s.white_collar_displacement_rate - 0.16) - // demand drag if displacement outpaces income
    (finJump ? 0.85 : 0) -
    (taiwanJump ? 1.40 : 0);
  s.gdp_ai_lift_pct = clamp(0.75 * prevState.gdp_ai_lift_pct + 0.25 * targetGdpLift, -2.5, 6.5);

  // Societal backlash (displacement + electricity bills + incidents - GDP prosperity)
  const backlashTarget = clamp(
    0.15 +
      1.65 * s.white_collar_displacement_rate +
      0.75 * Math.max(0, s.electricity_price_index - 1.05) +
      0.16 * Math.min(3, s.major_cyber_bio_incidents) -
      0.12 * Math.max(0, s.gdp_ai_lift_pct - 0.8),
    0.05,
    1.25
  );
  s.public_backlash = clamp(0.80 * prevState.public_backlash + 0.20 * backlashTarget, 0.05, 1.25);

  // Governance, Export Controls, Geopolitics & Treaties
  if (actions.us_gov === "deregulate_accelerate") {
    s.governance_bindingness = clamp(prevState.governance_bindingness - 0.025, 0.05, 1.0);
  } else if (actions.us_gov === "targeted_export_and_cyber_rules") {
    s.governance_bindingness = clamp(prevState.governance_bindingness + 0.03, 0.05, 1.0);
    s.export_control_strictness = clamp(prevState.export_control_strictness + 0.035, 0.1, 1.0);
  } else if (actions.us_gov === "national_security_cooption") {
    s.governance_bindingness = clamp(prevState.governance_bindingness + 0.08, 0.05, 1.0);
    s.export_control_strictness = clamp(prevState.export_control_strictness + 0.06, 0.1, 1.0);
    s.geopol_tension = clamp(s.geopol_tension + 0.04, 0, 1.5);
  } else if (actions.us_gov === "binding_compute_licensing_and_treaty") {
    s.governance_bindingness = clamp(prevState.governance_bindingness + 0.09, 0.05, 1.0);
    const treatyProb =
      0.18 *
      (1.0 + 0.9 * Math.min(2, s.major_cyber_bio_incidents)) *
      (s.taiwan_ruptured ? 0.25 : 1.0) *
      (1.0 - 0.35 * Math.max(0, s.geopol_tension - 0.7));
    if (rng() < treatyProb) {
      s.treaty_strength = clamp(prevState.treaty_strength + 0.22, 0, 1.0);
      s.geopol_tension = clamp(s.geopol_tension - 0.12, 0, 1.5);
    }
  }

  // Geopolitical drift from China coercion / EU friction / incidents
  const geoDrift =
    (actions.china_stack === "rare_earth_or_taiwan_coercion" ? 0.06 : 0.008) -
    0.04 * s.treaty_strength +
    (actions.middle_powers === "hedge_neutrality" ? -0.015 : 0.005);
  s.geopol_tension = clamp(s.geopol_tension + geoDrift, 0.05, 1.5);

  return s;
}
