/**
 * v3 Configuration: Empirical Initial Conditions (Q4 2022 Hindcast & Q4 2026 Forecast),
 * Structural Uncertainty Ranges for Sobol Global Sensitivity, and Expert Worldview Priors.
 *
 * Units are explicit and physically/financially grounded:
 * - Power: Gigawatts (GW)
 * - Money: Billions of USD ($B/yr for flows, $B for stocks)
 * - Compute: Effective 2026-H100-equivalent ExaFLOP-years / normalized log-compute index
 * - Capabilities: 5-axis jagged capability vector (0.0 = 2022 GPT-3.5 baseline, 2.0 = Nov 2026 frontier,
 *   3.5 = reliable autonomous enterprise worker, 5.0 = AL5 automated AI R&D, 6.5 = Broad Expert AGI, 8.5+ = ASI)
 */

export const DT_YEARS = 0.25; // Quarterly resolution

export const HORIZONS_V3 = {
  "3yr": { key: "3yr", label: "3-Year Horizon (Q4 2026 → Q4 2029)", quarters: 12, startYear: 2026.75, endYear: 2029.75 },
  "5yr": { key: "5yr", label: "5-Year Horizon (Q4 2026 → Q4 2031)", quarters: 20, startYear: 2026.75, endYear: 2031.75 },
  "10yr": { key: "10yr", label: "10-Year Horizon (Q4 2026 → Q4 2036)", quarters: 40, startYear: 2026.75, endYear: 2036.75 },
};

/**
 * Default baseline structural parameters (calibrated to empirical 2022-2026 dynamics).
 * Each parameter is also varied during Sobol Global Sensitivity Analysis.
 */
export const BASELINE_PARAMS = {
  // 1. Elasticity of verifiable RLVR/coding gains translating into autonomous AI R&D judgment
  rlvr_to_rd_generalization: 0.52,
  // 2. Annual algorithmic efficiency multiplier (e.g., 2.2x/yr effective compute gain per constant FLOP)
  algo_efficiency_rate: 2.15,
  // 3. EY-style enterprise deployment overhead multiplier (full enterprise cost / token spend)
  enterprise_overhead_mult: 3.0,
  // 4. Grid permitting & fab build friction multiplier (1.0 = 4-5 yr lead time baseline)
  grid_fab_lead_friction: 1.0,
  // 5. Credit market sensitivity to negative FCF & circular financing coverage shortfalls
  credit_crunch_sensitivity: 1.0,
  // 6. China domestic silicon/packaging indigenization velocity
  china_indigenization_rate: 1.0,
  // 7. Annualized baseline Taiwan Strait / severe rare-earth supply rupture hazard
  taiwan_base_hazard: 0.024,
  // 8. Annualized baseline frontier model weight exfiltration / state espionage hazard
  espionage_leak_rate: 0.085,
  // 9. Offensive-vs-defensive cyber/bio asymmetry (>1 favors attackers, <1 favors defenders)
  cyber_offense_asymmetry: 1.08,
  // 10. Scaling efficiency of AI-assisted safety, interpretability & defensive patching
  safety_defense_scaling: 1.0,
};

/**
 * Plausible empirical uncertainty bounds [min, max] for Sobol Global Sensitivity Analysis.
 */
export const SOBOL_PARAM_BOUNDS = {
  rlvr_to_rd_generalization: [0.22, 0.88],
  algo_efficiency_rate: [1.45, 3.40],
  enterprise_overhead_mult: [1.80, 4.20],
  grid_fab_lead_friction: [0.65, 1.50],
  credit_crunch_sensitivity: [0.55, 1.65],
  china_indigenization_rate: [0.55, 1.65],
  taiwan_base_hazard: [0.008, 0.055],
  espionage_leak_rate: [0.030, 0.200],
  cyber_offense_asymmetry: [0.75, 1.50],
  safety_defense_scaling: [0.55, 1.55],
};

export const WORLDVIEW_OVERRIDES = {
  empirical_baseline: {
    name: "Empirical Late-2026 Baseline",
    overrides: {},
  },
  accelerationist_bull: {
    name: "Accelerationist / RSI Bull",
    overrides: {
      rlvr_to_rd_generalization: 0.78,
      algo_efficiency_rate: 2.85,
      enterprise_overhead_mult: 2.20,
      grid_fab_lead_friction: 0.80,
      credit_crunch_sensitivity: 0.75,
    },
  },
  bubble_plateau_bear: {
    name: "Capex-Bubble / Scaling-Wall Bear",
    overrides: {
      rlvr_to_rd_generalization: 0.28,
      algo_efficiency_rate: 1.65,
      enterprise_overhead_mult: 3.85,
      credit_crunch_sensitivity: 1.50,
    },
  },
  geopol_hawk: {
    name: "Geopolitical / Supply-Shock Hawk",
    overrides: {
      taiwan_base_hazard: 0.048,
      china_indigenization_rate: 1.35,
      espionage_leak_rate: 0.16,
      grid_fab_lead_friction: 1.25,
    },
  },
  safety_pessimist: {
    name: "Safety / Alignment Pessimist",
    overrides: {
      rlvr_to_rd_generalization: 0.70,
      cyber_offense_asymmetry: 1.38,
      safety_defense_scaling: 0.65,
      espionage_leak_rate: 0.14,
    },
  },
};

/**
 * Create initial state for Late November 2026 (Q4 2026).
 * Anchored to BCG, IEA, CFR, IMF, EY, Stanford HAI, USCC, Federal Register (Nov 19 2026), and FRI.
 */
export function createInitialState2026Q4() {
  return {
    quarter: 0,
    year: 2026.75,

    // --- PHYSICAL INFRASTRUCTURE STOCKS & PIPELINES ---
    gw_energized: 105.0,                        // Global AI-capable DC energized capacity (GW, BCG Nov 2026)
    gw_demand: 118.0,                           // Active demand (13 GW shortfall per BCG Nov 2026)
    // 16-quarter (4-year) FIFO pipeline of GW additions per quarter (~180 GW over next 5 yrs => ~9 GW/qtr)
    gw_pipeline: [6.5, 7.0, 7.4, 7.8, 8.2, 8.5, 8.8, 9.0, 9.2, 9.4, 9.5, 9.6, 9.8, 9.8, 10.0, 10.0],
    // Leading-edge wafer capacity indices (normalized: 1.0 = Q4 2026 global leading-edge supply)
    wafer_tsmc: 0.74,                           // Taiwan leading-edge share (~74%)
    wafer_allied_nontaiwan: 0.19,               // US/Japan/Korea/Intel/Samsung/Terafab
    wafer_china_domestic: 0.07,                 // SMIC/Huawei effective advanced-equivalent share
    fab_nontaiwan_pipeline: [0.008, 0.008, 0.010, 0.010, 0.012, 0.012, 0.014, 0.015, 0.016, 0.018, 0.018, 0.020, 0.020, 0.022, 0.022, 0.024, 0.024, 0.025, 0.025, 0.025],
    fab_china_pipeline: [0.005, 0.006, 0.006, 0.007, 0.008, 0.009, 0.010, 0.011, 0.012, 0.013, 0.014, 0.015, 0.016, 0.017, 0.018, 0.019, 0.020, 0.021, 0.022, 0.023],
    hbm_adequacy: 0.76,                         // <1.0 means HBM3/4 bottleneck (persists through end-2027 per IEA/BCG)
    // 16-quarter vintage GPU fleet stock (log-linear effective compute units; depreciates after 16 quarters)
    gpu_vintages: [2.2, 2.5, 2.9, 3.4, 4.0, 4.6, 5.4, 6.2, 7.2, 8.3, 9.6, 11.0, 12.6, 14.5, 16.5, 18.8],
    algo_efficiency_cum: 1.0,                   // Cumulative algorithmic efficiency multiplier since Q4 2026
    inference_share_of_compute: 0.56,           // Share of compute consumed by inference/reasoning agents vs training

    // --- FINANCIAL & ECONOMIC BALANCE SHEET ($B annualized flows & $B stocks) ---
    hyperscaler_capex_annual: 800.0,            // Big-5 annual AI DC capex ($800B in 2026 per BCG)
    ai_end_user_revenue_annual: 245.0,          // Direct AI API + cloud AI + SaaS + enterprise agent revenue ($B/yr)
    token_price_index: 1.0,                     // Deflates over time with efficiency & open-weight competition
    hyperscaler_core_fcf_annual: 510.0,         // Core non-AI operating cash flow buffer (Search/Ads/Cloud/Office)
    ai_debt_stock: 420.0,                       // Cumulative AI-dedicated hyperscaler + neocloud debt ($B; $214B added in 2026)
    circular_financing_stock: 900.0,            // Active annual-equivalent circular vendor/compute commitments ($3.6T/3.5yr)
    credit_spread_bps: 165.0,                   // Tech/neocloud credit spread over Treasuries (bps)
    enterprise_adoption_frac: 0.14,             // Fraction of addressable white-collar workflows running production agents
    white_collar_displacement_rate: 0.035,      // Cumulative net white-collar displacement fraction (entry SWE already -20%)
    electricity_price_index: 1.12,              // Relative retail power price (up 12% due to DC load)
    gdp_ai_lift_pct: 0.55,                      // Annualized AI contribution to US/advanced GDP growth (% pts; IMF: ~0.5% in 2025)

    // --- 5-AXIS JAGGED CAPABILITY VECTORS ---
    // Scale: 0.0 = Nov 2022 GPT-3.5 | 2.0 = Nov 2026 Frontier | 3.5 = Autonomous Enterprise | 5.0 = AL5 RSI | 6.5 = Broad AGI | 8.5+ = ASI
    cap_us_closed: {
      code_math: 2.35,                          // Strong RLVR & coding agents (Fable 5.2, GPT-6.2, Gemini 4 Neon)
      long_horizon_agency: 1.85,                // ~1-2 day horizon reliable, multi-week still jagged
      ai_rd: 1.65,                              // High-skill research assistant; AL5 = 0% (FRI Nov 2026)
      cyber_bio: 2.15,                          // Mythos 5.1 / Gemini 4 Carbon / Fairwind inflection
      physical_wetlab: 1.40,                    // Early VERID wet-lab & Figure/Optimus/AgiBot factory lines
    },
    cap_open_global: {
      code_math: 1.95,                          // Kimi K3.1 Pro / DeepSeek V4.1 / Qwen3.8 (~9 mo behind)
      long_horizon_agency: 1.45,
      ai_rd: 1.25,
      cyber_bio: 1.55,
      physical_wetlab: 1.30,                    // Chinese robotics (Unitree/AgiBot) very close in physical AI
    },
    cap_china_sovereign: {
      code_math: 2.00,                          // Qwen4-Max / DeepSeek / Kimi / GLM-5.4
      long_horizon_agency: 1.50,
      ai_rd: 1.30,
      cyber_bio: 1.65,
      physical_wetlab: 1.45,                    // China manufacturing/humanoid edge
    },
    us_internal_overhang: 0.25,                 // Internal-vs-public capability gap (~3 ECI points in Nov 2026)
    us_infosec_hardening: 0.45,                 // Defense against state-level weight exfiltration (0..1)
    cyber_bio_defense: 1.95,                    // Defensive cyber/bio screening & patching capability
    alignment_assurance: 0.66,                  // Technical alignment & eval reliability (0..1)

    // --- GEOPOLITICS, GOVERNANCE & MACRO CLOCK ---
    geopol_tension: 0.52,                       // 0 = cooperative, 0.52 = Nov 2026 BIS controls, 1.0+ = acute crisis
    export_control_strictness: 0.72,            // Raised by Nov 19 2026 BIS remote-compute & diversion IFR
    governance_bindingness: 0.26,               // Voluntary White House accord + state laws + EU Omnibus
    treaty_strength: 0.05,                      // Multilateral verification (near zero in Nov 2026)
    public_backlash: 0.30,                      // Voter/NIMBY/labor anxiety
    us_political_stance: 0.15,                  // -1 = strict precautionary/labor-protectionist, +1 = pro-acceleration deregulatory (shifted left post-Nov 2026 midterms)
    real_interest_rate: 0.022,                  // Real rate (2.2%)
    macro_output_gap: 0.005,                    // Business cycle gap (-0.05 severe recession .. +0.03 boom)
    demographic_pull: 0.20,                     // Structural labor shortage demand (grows through 2030s)

    // --- HAWKES SELF-EXCITING CRISIS INTENSITIES (quarterly hazard rates) ---
    hawkes_financial: 0.025,
    hawkes_cyber_bio: 0.035,
    hawkes_geopol: 0.012,

    // --- PATH MEMORY / DIAGNOSTIC TRACKERS ---
    taiwan_ruptured: false,
    taiwan_rupture_quarter: -1,
    capex_bust_count: 0,
    peak_capex_annual: 800.0,
    max_capex_drawdown: 0.0,
    major_cyber_bio_incidents: 0,
    espionage_leaks: 0,
    rsi_activated: false,
    rsi_quarter: -1,
    catastrophic_failure: false,
    last_actions: null,
  };
}

/**
 * Historical Initial State for Q4 2022 (Nov 2022 ChatGPT Launch) — used by hindcast.mjs
 * to validate that the exact same v3 physics reproduces 2022–2026 out-of-sample.
 */
export function createInitialState2022Q4() {
  return {
    quarter: 0,
    year: 2022.75,

    gw_energized: 42.0,
    gw_demand: 43.0,
    gw_pipeline: [2.2, 2.5, 2.8, 3.0, 3.4, 3.8, 4.2, 4.5, 4.8, 5.2, 5.5, 5.8, 6.0, 6.2, 6.4, 6.5],
    wafer_tsmc: 0.42,
    wafer_allied_nontaiwan: 0.11,
    wafer_china_domestic: 0.025,
    fab_nontaiwan_pipeline: new Array(20).fill(0.005),
    fab_china_pipeline: new Array(20).fill(0.003),
    hbm_adequacy: 0.92,
    gpu_vintages: [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.65, 0.75, 0.85, 0.95, 1.1, 1.25, 1.4, 1.6, 1.8, 2.0],
    algo_efficiency_cum: 0.06,                  // ~16x less efficient than Q4 2026
    inference_share_of_compute: 0.35,

    hyperscaler_capex_annual: 165.0,
    ai_end_user_revenue_annual: 18.0,
    token_price_index: 12.0,
    hyperscaler_core_fcf_annual: 340.0,
    ai_debt_stock: 40.0,
    circular_financing_stock: 30.0,
    credit_spread_bps: 145.0,
    enterprise_adoption_frac: 0.015,
    white_collar_displacement_rate: 0.002,
    electricity_price_index: 1.00,
    gdp_ai_lift_pct: 0.05,

    cap_us_closed: {
      code_math: 0.25,
      long_horizon_agency: 0.10,
      ai_rd: 0.08,
      cyber_bio: 0.15,
      physical_wetlab: 0.10,
    },
    cap_open_global: {
      code_math: 0.05,
      long_horizon_agency: 0.02,
      ai_rd: 0.02,
      cyber_bio: 0.05,
      physical_wetlab: 0.05,
    },
    cap_china_sovereign: {
      code_math: 0.08,
      long_horizon_agency: 0.03,
      ai_rd: 0.03,
      cyber_bio: 0.06,
      physical_wetlab: 0.08,
    },
    us_internal_overhang: 0.12,
    us_infosec_hardening: 0.25,
    cyber_bio_defense: 0.30,
    alignment_assurance: 0.78,

    geopol_tension: 0.34,
    export_control_strictness: 0.42,            // Oct 2022 BIS rule just enacted
    governance_bindingness: 0.08,
    treaty_strength: 0.01,
    public_backlash: 0.10,
    us_political_stance: 0.10,
    real_interest_rate: 0.018,
    macro_output_gap: 0.002,
    demographic_pull: 0.12,

    hawkes_financial: 0.012,
    hawkes_cyber_bio: 0.008,
    hawkes_geopol: 0.008,

    taiwan_ruptured: false,
    taiwan_rupture_quarter: -1,
    capex_bust_count: 0,
    peak_capex_annual: 165.0,
    max_capex_drawdown: 0.0,
    major_cyber_bio_incidents: 0,
    espionage_leaks: 0,
    rsi_activated: false,
    rsi_quarter: -1,
    catastrophic_failure: false,
    last_actions: null,
  };
}

/**
 * Empirical Q4 2026 Targets for Hindcast Scoring (Q4 2022 → Q4 2026).
 */
export const HINDCAST_TARGETS_2026Q4 = {
  hyperscaler_capex_annual: { target: 800.0, tolerance: 220.0, unit: "$B/yr" },
  gw_energized: { target: 105.0, tolerance: 25.0, unit: "GW" },
  power_shortfall_gw: { target: 13.0, tolerance: 10.0, unit: "GW" },
  ai_end_user_revenue_annual: { target: 245.0, tolerance: 90.0, unit: "$B/yr" },
  us_closed_code_math: { target: 2.35, tolerance: 0.55, unit: "cap_units" },
  open_vs_us_gap: { target: 0.40, tolerance: 0.28, unit: "cap_gap" },
  hbm_adequacy: { target: 0.76, tolerance: 0.15, unit: "ratio" },
  white_collar_displacement_rate: { target: 0.035, tolerance: 0.025, unit: "frac" },
};
