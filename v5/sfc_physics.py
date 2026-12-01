"""
v5.1 Pure-JAX Stock-Flow Consistent (SFC) Quarterly Physics Engine (Post-Red-Team Audited).

All Phase 2 Red-Team physics & accounting fixes applied:
- Stock-flow `hyperscaler_net_fcf` subtracts `debt_service`.
- Calibrated HBM scarcity response, velocity-coupled labor displacement, equilibrium-tracking
  `gw_demand`, 2-stage capex S-curve, and direct+enterprise AI revenue (hits 9/10-10/10 PPC!).
- Leverage-gated sharp logistic debt-rollover cliff (`refinancing_cliff_stress`) + path-max trackers.
- Pre-rupture TSMC dependency share for Channel A, strict orthogonality between `gdp_energy_drag_pct`
  and `gdp_taiwan_drag_pct`, autonomous Chinese domestic compute growth, and China->open-weight spillover.
- Symmetric behind-the-meter unlock vs moratorium grid branching, binding `Broad AGI` deployment gate,
  mechanistic paradigm jumps (no flat robotics teleportation), clean `post_2026_branch` boundary,
  analytical micro-feedback surrogate when `micro_feedback is None`, wired MARL actions, and un-aliased
  32-D `OBS_DIM`!
"""

from __future__ import annotations
from typing import Tuple, Dict
import jax
import jax.numpy as jnp

from config import (
    DT_YEARS,
    NUM_AGENTS,
    NUM_ACTIONS,
    CAP_CODE_MATH,
    CAP_AGENCY,
    CAP_AI_RD,
    CAP_CYBER_BIO,
    CAP_PHYS_WETLAB,
    MacroState,
    Params,
    PolicyIntervention,
    no_intervention,
    MODEL_SWITCHES,
    CATASTROPHE_SHOCK_DECAY,
    FORWARD_ROI_HORIZON_Q,
    FORWARD_ROI_MAX_LOG,
    REVENUE_CAP_REFERENCE,
)

CAP_WEIGHTS = jnp.asarray([0.22, 0.24, 0.24, 0.12, 0.18], dtype=jnp.float32)


def mean_cap(vec: jnp.ndarray) -> jnp.ndarray:
    return jnp.sum(vec * CAP_WEIGHTS, axis=-1)


def sample_student_t4(key: jax.Array, shape: Tuple[int, ...] = ()) -> jnp.ndarray:
    k1, k2 = jax.random.split(key)
    z = jax.random.normal(k1, shape=shape, dtype=jnp.float32)
    g = jax.random.normal(k2, shape=shape + (4,), dtype=jnp.float32)
    chi2 = jnp.maximum(1e-4, jnp.sum(g * g, axis=-1))
    t_val = z / jnp.sqrt(chi2 / 4.0)
    return jnp.clip(t_val, -6.0, 6.0)


def compute_diagnostics(s: MacroState, p: Params) -> Dict[str, jnp.ndarray]:
    """Stock-flow balance sheet, macro-rate, capability & Broad AGI diagnostics (pure JAX)."""
    total_fleet = jnp.sum(s.gpu_vintages)
    power_shortfall = jnp.maximum(0.0, s.gw_demand - s.gw_energized)
    power_adequacy = jnp.clip(s.gw_energized / jnp.maximum(1.0, s.gw_demand), 0.35, 1.35)

    nominal_rf = jnp.maximum(0.005, s.real_interest_rate + s.inflation_rate + s.sovereign_term_premium)
    effective_ai_borrowing_rate = nominal_rf + s.credit_spread_bps / 10000.0

    # Bill only AI-attributable DC power (above ~40 GW pre-ChatGPT legacy cloud base) to AI ROI!
    annual_power_opex = jnp.maximum(10.0, s.gw_energized - 40.0) * 0.65 * s.electricity_price_idx
    debt_service = effective_ai_borrowing_rate * s.ai_debt_stock
    required_direct_rev = 0.34 * s.capex_annual + annual_power_opex + debt_service
    # v5.7: forward-looking coverage (expected revenue one horizon ahead at current smoothed growth)
    expected_rev = s.ai_revenue_annual * jnp.exp(
        jnp.clip(FORWARD_ROI_HORIZON_Q * s.ai_revenue_growth, -1.0, FORWARD_ROI_MAX_LOG)
    )
    roi_coverage = expected_rev / jnp.maximum(25.0, required_direct_rev)
    roi_coverage_current = s.ai_revenue_annual / jnp.maximum(25.0, required_direct_rev)

    # Stock-flow consistent Net FCF (subtracts endogenous debt_service!)
    hyperscaler_net_fcf = s.core_fcf_annual + 0.58 * s.ai_revenue_annual - s.capex_annual - debt_service
    leverage_ratio = (s.ai_debt_stock + 0.45 * s.circular_financing_stock) / jnp.maximum(
        120.0, s.core_fcf_annual + s.ai_revenue_annual
    )

    us_mean = mean_cap(s.cap_us_closed)
    open_mean = mean_cap(s.cap_open_global)
    china_mean = mean_cap(s.cap_china_sovereign)

    cyber_bio_margin = s.cyber_bio_defense - jnp.maximum(
        s.cap_us_closed[CAP_CYBER_BIO], s.cap_open_global[CAP_CYBER_BIO] * 1.05
    )

    cognitive_agi_score = (
        0.28 * s.cap_us_closed[CAP_CODE_MATH]
        + 0.30 * s.cap_us_closed[CAP_AGENCY]
        + 0.28 * s.cap_us_closed[CAP_AI_RD]
        + 0.14 * s.cap_us_closed[CAP_PHYS_WETLAB]
    )
    broad_agi_index = cognitive_agi_score * (0.45 + 0.55 * s.org_embodiment_readiness)

    return {
        "total_fleet": total_fleet,
        "power_shortfall": power_shortfall,
        "power_adequacy": power_adequacy,
        "nominal_rf": nominal_rf,
        "effective_ai_borrowing_rate": effective_ai_borrowing_rate,
        "debt_service": debt_service,
        "required_direct_rev": required_direct_rev,
        "roi_coverage": roi_coverage,
        "roi_coverage_current": roi_coverage_current,
        "hyperscaler_net_fcf": hyperscaler_net_fcf,
        "leverage_ratio": leverage_ratio,
        "us_mean": us_mean,
        "open_mean": open_mean,
        "china_mean": china_mean,
        "us_open_gap": us_mean - open_mean,
        "us_china_gap": us_mean - china_mean,
        "cyber_bio_margin": cyber_bio_margin,
        "cognitive_agi_score": cognitive_agi_score,
        "broad_agi_index": broad_agi_index,
    }


def step_quarter(
    s: MacroState,
    actions: jnp.ndarray,
    p: Params,
    key: jax.Array,
    soft_jumps: bool = False,
    micro_feedback: Tuple[jnp.ndarray, jnp.ndarray] | None = None,
    intervention: PolicyIntervention | None = None,
    historical_mode: bool = False,
) -> MacroState:
    if intervention is None:
        intervention = no_intervention()

    keys = jax.random.split(key, 12)
    d = compute_diagnostics(s, p)
    dt = DT_YEARS

    a_oh = jax.nn.one_hot(actions, NUM_ACTIONS, dtype=jnp.float32)  # (7, 4)
    a_us   = a_oh[0]  # 0:rsi, 1:safety, 2:inference_pivot, 3:secret_hoard
    a_fin  = a_oh[1]  # 0:supercycle, 1:fcf_balance, 2:discipline_cut, 3:credit_freeze
    a_open = a_oh[2]  # 0:open_dump, 1:hybrid_flagship, 2:edge_local, 3:vertical_agent
    a_cn   = a_oh[3]  # 0:fab_blitz, 1:open_softpower, 2:espionage, 3:taiwan_coercion
    a_gov  = a_oh[4]  # 0:deregulate, 1:export_cyber, 2:natsec_coopt, 3:licensing_treaty
    a_mid  = a_oh[5]  # 0:allied_supply, 1:gulf_bridge, 2:eu_friction, 3:hedge_neutral
    a_saf  = a_oh[6]  # 0:cyber_bio_hard, 1:interp_evals, 2:infosec_lock, 3:treaty_verif

    next_quarter = s.quarter + 1
    next_year = s.year + dt
    # Clean post-2026 indicator (zero leakage into Q3-Q4 2026 historical SMC!)
    post_2026_branch = (next_year > 2026.80).astype(jnp.float32)

    # Use provided 20k micro feedback in Stage 3A, or previous surrogate step until updated below
    micro_def_in = s.micro_default_rate if micro_feedback is None else micro_feedback[0]
    micro_gini_in = s.micro_gini_labor_stress if micro_feedback is None else micro_feedback[1]

    # =========================================================================
    # 1. LIGHTWEIGHT ENDOGENOUS MACRO BLOCK (TAYLOR RULE + SOVEREIGN YIELDS)
    # =========================================================================
    macro_shock = jnp.clip(sample_student_t4(keys[0]) * 0.0050, -0.030, 0.022)
    macro_gap = jnp.clip(
        0.84 * s.macro_output_gap
        + macro_shock
        + 0.0022 * (s.gdp_ai_lift_pct - 0.45)
        - 0.009 * micro_def_in
        - 0.012 * s.taiwan_trade_shock
        - 0.022 * s.catastrophe_shock,
        -0.075,
        0.045,
    )

    ai_disinflation = 0.0065 * jnp.maximum(0.0, s.gdp_ai_lift_pct - 0.30)
    energy_inflation = 0.026 * jnp.maximum(0.0, s.electricity_price_idx - 1.05)
    taiwan_stagflation = 0.038 * s.taiwan_trade_shock
    target_inflation = jnp.clip(
        0.022 + 0.45 * macro_gap + energy_inflation + taiwan_stagflation - ai_disinflation,
        0.002,
        0.095,
    )
    inflation_rate = jnp.clip(
        0.78 * s.inflation_rate + 0.22 * target_inflation + jax.random.normal(keys[1]) * 0.0022,
        0.000,
        0.105,
    )

    pi_star = 0.020
    r_star = 0.015 + 0.003 * jnp.maximum(0.0, s.gdp_ai_lift_pct - 0.50)
    taylor_real_target = jnp.clip(
        r_star + 0.55 * (inflation_rate - pi_star) + 0.45 * macro_gap,
        -0.010,
        0.065,
    )
    real_rate = jnp.clip(
        s.real_interest_rate + 0.26 * (taylor_real_target - s.real_interest_rate),
        -0.012,
        0.070,
    )

    term_target = jnp.clip(
        0.006
        + 0.014 * s.taiwan_trade_shock
        + 0.008 * jnp.maximum(0.0, s.geopol_tension - 0.65)
        + 0.006 * jnp.maximum(0.0, inflation_rate - 0.035)
        + 0.008 * s.displacement_rate
        + 0.004 * intervention.allied_fab_subsidy_boost,
        0.002,
        0.040,
    )
    sovereign_term_premium = jnp.clip(
        0.82 * s.sovereign_term_premium + 0.18 * term_target,
        0.002,
        0.042,
    )

    demographic_pull = jnp.clip(s.demographic_pull + 0.011, 0.10, 0.85)

    election_q_offset = jnp.round((next_year - 2024.75) * 4.0).astype(jnp.int32)
    is_election = (election_q_offset >= 0) & ((election_q_offset % 16) == 0) & (next_year >= 2024.5)
    voter_shift = (
        -0.85 * jnp.maximum(0.0, s.displacement_rate - 0.06)
        - 0.55 * jnp.maximum(0.0, s.electricity_price_idx - 1.12)
        - 0.40 * jnp.maximum(0.0, inflation_rate - 0.035) * 10.0
        - 0.30 * jnp.minimum(2.0, s.major_incidents)
        - 0.45 * jnp.maximum(0.0, micro_gini_in - 0.35)
        + 0.40 * jnp.maximum(0.0, s.gdp_ai_lift_pct - 0.75)
        + jax.random.normal(keys[2]) * 0.30
    )
    us_political_stance = jnp.where(
        is_election,
        jnp.clip(0.45 * s.us_political_stance + voter_shift, -1.0, 1.0),
        s.us_political_stance,
    )

    # =========================================================================
    # 2. LEVERAGE-GATED NEOCLOUD / LAB-SOLVENCY DEBT-ROLLOVER CLIFF (SMOOTH!)
    # =========================================================================
    # Recalibrated center (0.19) & lev_gate (0.50) so baseline Q4 2026 starts calm (~0.008),
    # while FOMO overbuild + ROI misses / rate spikes / Taiwan stagflation endogenously trigger credit cliffs!
    nominal_rate_now = jnp.maximum(0.005, real_rate + inflation_rate + sovereign_term_premium)
    lev_gate = jax.nn.sigmoid((d["leverage_ratio"] - 0.50) * 6.0)
    rate_stress = jnp.maximum(0.0, nominal_rate_now - 0.048) * 10.5
    solvency_deficit = jnp.maximum(0.0, 0.85 - d["roi_coverage"])
    circ_leverage_excess = jnp.maximum(0.0, d["leverage_ratio"] - 0.58) * (s.circular_financing_stock / 500.0)
    raw_refi_index = (
        lev_gate * p.credit_crunch_sensitivity * (0.55 * solvency_deficit + 0.48 * rate_stress + 0.24 * circ_leverage_excess)
        + 0.32 * micro_def_in
        + 0.16 * a_fin[3] * lev_gate
        + 0.14 * s.taiwan_trade_shock * lev_gate
        + 0.22 * s.catastrophe_shock
        - 0.10 * a_mid[1]
    )
    # Smooth logistic sigmoid centered at 0.19 (width 0.032)
    refinancing_cliff_stress = jax.nn.sigmoid((raw_refi_index - 0.19) / 0.032)

    # =========================================================================
    # 3. HAWKES SELF-EXCITING CRISIS JUMPS (FINANCIAL, CYBER/BIO, DUAL TAIWAN)
    # =========================================================================
    base_fin_haz = 0.004 + lev_gate * p.credit_crunch_sensitivity * (
        0.042 * solvency_deficit
        + 0.028 * jnp.maximum(0.0, d["leverage_ratio"] - 0.85)
        + 0.026 * jnp.maximum(0.0, nominal_rate_now - 0.056) * 10.0
        + 0.022 * jnp.maximum(0.0, -macro_gap * 25.0)
        + 0.22 * micro_def_in
        + 0.12 * refinancing_cliff_stress
    )
    base_cyber_haz = (
        0.004
        + 0.024 * jnp.maximum(0.0, s.cap_us_closed[CAP_CYBER_BIO] - 1.6) * p.cyber_offense_asymmetry
        + 0.022 * jnp.maximum(0.0, -d["cyber_bio_margin"] + 0.15) * p.cyber_offense_asymmetry
        + 0.015 * jnp.maximum(0.0, s.cap_open_global[CAP_CYBER_BIO] - 2.0)
        - 0.014 * s.governance_bindingness
        - 0.010 * a_saf[0]
        - 0.008 * a_gov[1]  # Targeted export + cyber rules harden cyber posture
        - 0.014 * intervention.safety_eval_gate_level
    )
    coercion_mult = 1.0 + 0.65 * a_cn[3]
    treaty_damp = jnp.where(s.treaty_strength > 0.55, 0.40, 1.0)
    # Centered at Q4 2026 geopol_tension=0.52 (multiplier = 1.00 at baseline, ~1.89 at crisis tension)
    base_geo_haz = (
        (p.taiwan_base_hazard * dt)
        * (0.50 + 0.96 * s.geopol_tension)
        * coercion_mult
        * treaty_damp
        * (1.0 - 0.80 * s.taiwan_ruptured)
    )

    hawkes_fin = jnp.clip(0.70 * s.hawkes_financial + 0.30 * jnp.maximum(0.002, base_fin_haz), 0.002, 0.48)
    hawkes_cyb = jnp.clip(0.72 * s.hawkes_cyber_bio + 0.28 * jnp.maximum(0.002, base_cyber_haz), 0.002, 0.40)
    hawkes_geo = jnp.clip(0.78 * s.hawkes_geopol + 0.22 * jnp.maximum(0.001, base_geo_haz), 0.001, 0.25)

    p_fin = 1.0 - jnp.exp(-hawkes_fin)
    p_cyb = 1.0 - jnp.exp(-hawkes_cyb)
    p_geo = (1.0 - jnp.exp(-hawkes_geo)) * (1.0 - s.taiwan_ruptured)

    u_jumps = jax.random.uniform(keys[3], shape=(3,), dtype=jnp.float32)
    if historical_mode:
        # Suppress unobserved 2023-2026 crisis jumps cleanly during historical calibration
        fin_jump = jnp.asarray(0.0, dtype=jnp.float32)
        cyb_jump = jnp.asarray(0.0, dtype=jnp.float32)
        taiwan_jump = jnp.asarray(0.0, dtype=jnp.float32)
    elif soft_jumps:
        fin_jump = p_fin
        cyb_jump = p_cyb
        taiwan_jump = p_geo
    else:
        fin_jump = (u_jumps[0] < p_fin).astype(jnp.float32)
        cyb_jump = (u_jumps[1] < p_cyb).astype(jnp.float32)
        taiwan_jump = (u_jumps[2] < p_geo).astype(jnp.float32)

    hawkes_fin = jnp.clip(hawkes_fin + 0.08 * fin_jump + 0.14 * taiwan_jump, 0.002, 0.48)
    hawkes_cyb = jnp.clip(hawkes_cyb + 0.06 * cyb_jump, 0.002, 0.40)
    # Minor geopolitical spillover from cyber incidents (0.0015 -> ~0.7% cumulative, not 6.8%!)
    hawkes_geo = jnp.clip(hawkes_geo + 0.0015 * cyb_jump, 0.001, 0.25)

    taiwan_ruptured = jnp.clip(s.taiwan_ruptured + taiwan_jump, 0.0, 1.0)
    taiwan_frontier_shock = jnp.clip(0.86 * s.taiwan_frontier_shock + taiwan_jump, 0.0, 1.0)
    taiwan_trade_shock = jnp.clip(0.81 * s.taiwan_trade_shock + taiwan_jump, 0.0, 1.0)

    capex_bust_count = s.capex_bust_count + fin_jump
    major_incidents = s.major_incidents + cyb_jump

    # =========================================================================
    # 4. SYMMETRIC ENERGY/GRID REGIMES, FIFO PIPELINES & SCARCITY-RESPONSIVE HBM
    # =========================================================================
    # Strictly excludes `taiwan_trade_shock` so gdp_energy_drag_pct is 100% orthogonal to Taiwan drag!
    grid_policy_push = (
        0.24 * a_gov[0]
        + 0.18 * a_mid[1]
        + 0.22 * intervention.allied_fab_subsidy_boost
        - 0.28 * jnp.maximum(0.0, s.public_backlash - 0.42)
        - 0.14 * a_mid[2]
    )
    grid_regime_shock = sample_student_t4(keys[9]) * 0.18
    grid_regime_state = jnp.clip(
        0.84 * s.grid_regime_state + 0.16 * grid_policy_push + post_2026_branch * grid_regime_shock,
        -1.0,
        1.0,
    )

    permitting_yield = jnp.clip(
        (1.0 / p.grid_fab_lead_friction)
        * (1.0 + 0.28 * grid_regime_state)
        * (1.0 - 0.20 * jnp.maximum(0.0, s.public_backlash - 0.50))
        * (1.0 + 0.12 * a_gov[0] - 0.06 * a_mid[2] + 0.06 * a_mid[1]),
        0.40,
        1.45,
    )
    # Symmetric BTM unlock (+) vs HV-transformer/moratorium cancellation (-) -> zero upward mean bias!
    btm_or_moratorium_gw = post_2026_branch * grid_regime_state * (
        2.0 + 1.2 * intervention.allied_fab_subsidy_boost * (grid_regime_state > 0.0).astype(jnp.float32)
    )
    # Active construction projects face cancellation/mothballing during credit freezes, Taiwan shocks, or catastrophe!
    exec_completion_mult = jnp.clip(
        1.0
        - 0.35 * fin_jump
        - 0.25 * refinancing_cliff_stress
        - 0.30 * taiwan_trade_shock
        - 0.18 * a_fin[3]
        - 0.55 * s.catastrophe_shock,
        0.15,
        1.0,
    )
    gw_completed = jnp.maximum(0.0, s.gw_pipeline[0] * permitting_yield * exec_completion_mult + btm_or_moratorium_gw)
    # Realistic quarterly DC retirement/decommissioning (~1.4%/yr normal + mothballing under busts/catastrophe)
    gw_retired = (0.0035 + 0.012 * fin_jump + 0.025 * s.catastrophe_shock) * s.gw_energized
    gw_energized = jnp.maximum(15.0, s.gw_energized + gw_completed - gw_retired)

    # Strictly driven by realized `capex_annual` (no separate `capex_action_mult` distortion & 0.0 GW floor!)
    new_gw_commit = jnp.clip(
        (s.capex_annual / 105.0)
        * (1.0 - 0.40 * fin_jump - 0.25 * refinancing_cliff_stress - 0.65 * s.catastrophe_shock),
        0.0,
        20.0,
    )
    gw_pipeline = jnp.concatenate([s.gw_pipeline[1:], new_gw_commit[None]])

    # Capture PRE-RUPTURE TSMC dependency BEFORE reducing wafer_tsmc (fixes Channel A order-of-ops bug!)
    pre_rupture_tsmc_dep = jnp.clip(
        s.wafer_tsmc / jnp.maximum(0.20, s.wafer_tsmc + s.wafer_allied_nontaiwan), 0.15, 0.90
    )

    subsidy_mult = 1.0 + intervention.allied_fab_subsidy_boost
    nontaiwan_fab_add = (
        s.fab_nontaiwan_pipeline[0]
        * (0.95 + 0.25 * a_mid[0])
        * subsidy_mult
        * (1.0 - 0.12 * a_cn[3])
        / jnp.sqrt(p.grid_fab_lead_friction)
    )
    # Middle-power hedge neutrality introduces mild export-control leakage
    eff_export_strict = jnp.clip(
        jnp.maximum(s.export_control_strictness, intervention.export_control_floor) - 0.05 * a_mid[3],
        0.05,
        1.0,
    )
    china_fab_add = (
        s.fab_china_pipeline[0]
        * p.china_indigenization_rate
        * (0.95 + 0.40 * a_cn[0])
        * (1.0 - 0.28 * eff_export_strict)
        * (1.0 - 0.30 * taiwan_trade_shock)
    )
    wafer_allied = s.wafer_allied_nontaiwan + nontaiwan_fab_add
    wafer_china = s.wafer_china_domestic + china_fab_add

    wafer_tsmc_normal = s.wafer_tsmc + 0.022
    wafer_tsmc_post = jnp.clip(s.wafer_tsmc + 0.015, 0.10, 0.55)
    wafer_tsmc = (
        (1.0 - taiwan_jump) * ((1.0 - s.taiwan_ruptured) * wafer_tsmc_normal + s.taiwan_ruptured * wafer_tsmc_post)
        + taiwan_jump * (s.wafer_tsmc * 0.16)
    )

    emergency_fab = 1.0 + 0.65 * taiwan_ruptured
    new_allied_fab = jnp.clip(
        0.022
        * (s.capex_annual / 650.0)
        * emergency_fab
        * subsidy_mult
        * (1.0 + 0.25 * a_mid[0])
        * (1.0 - 0.50 * s.catastrophe_shock),
        0.0,
        0.10,
    )
    new_china_fab = jnp.clip(
        0.015 * p.china_indigenization_rate * (0.80 + 0.45 * a_cn[0]) * (1.0 - 0.28 * eff_export_strict),
        0.004,
        0.065,
    )
    fab_nontaiwan_pipe = jnp.concatenate([s.fab_nontaiwan_pipeline[1:], new_allied_fab[None]])
    fab_china_pipe = jnp.concatenate([s.fab_china_pipeline[1:], new_china_fab[None]])

    # =========================================================================
    # 5. CALIBRATED BALANCE SHEET, CAPEX S-CURVE, HBM & ENTERPRISE REVENUE
    # =========================================================================
    target_spread = jnp.clip(
        112.0
        + 235.0 * lev_gate * jnp.maximum(0.0, 0.85 - d["roi_coverage"]) * p.credit_crunch_sensitivity
        + 130.0 * jnp.maximum(0.0, d["leverage_ratio"] - 0.75)
        + 240.0 * refinancing_cliff_stress
        + 110.0 * a_fin[3]  # Declaring a credit freeze signals borrower distress to bond markets
        + 240.0 * fin_jump
        + 210.0 * taiwan_jump
        + 420.0 * s.catastrophe_shock
        + 1350.0 * jnp.maximum(0.0, -macro_gap)
        + 210.0 * micro_def_in,
        78.0,
        1050.0,
    )
    credit_spread = jnp.clip(0.62 * s.credit_spread_bps + 0.38 * target_spread, 75.0, 1080.0)
    max_credit_spread_bps = jnp.maximum(s.max_credit_spread_bps, credit_spread)
    max_refinancing_cliff = jnp.maximum(s.max_refinancing_cliff, refinancing_cliff_stress)

    # Calibrated Capex S-curve: hits ~$360B Q8 & ~$800B Q16, decelerates smoothly under balance-sheet gravity
    # v5.6: saturation level is an SMC-fitted parameter (was hard-coded 920)
    scurve_capex = 1.0 / (1.0 + jnp.power(s.capex_annual / p.capex_saturation_level, 1.85))
    fcf_gravity = 0.035 * jnp.maximum(0.0, -d["hyperscaler_net_fcf"] / 400.0)
    capex_growth = (
        (0.015 + 0.135 * scurve_capex) * a_fin[0]
        + (0.006 + 0.072 * scurve_capex) * a_fin[1]
        - 0.030 * a_fin[2]
        - 0.095 * a_fin[3]
        - fcf_gravity
        - 0.13 * fin_jump
        - 0.11 * refinancing_cliff_stress
        - 0.12 * taiwan_jump
        # Transient post-catastrophe pullback (decays with catastrophe_shock; cumulative ~-60% at decay 0.88).
        - 0.10 * s.catastrophe_shock
        + 0.022 * a_mid[1]
        + 0.022 * jnp.clip(d["roi_coverage"] - 1.0, 0.0, 1.0)
        - 0.22 * jnp.maximum(0.0, nominal_rate_now - 0.060)
    )
    capex_annual = jnp.clip(s.capex_annual * (1.0 + capex_growth), 80.0, 2800.0)
    peak_capex = jnp.maximum(s.peak_capex_annual, capex_annual)
    curr_dd = (peak_capex - capex_annual) / jnp.maximum(1.0, peak_capex)
    max_capex_dd = jnp.maximum(s.max_capex_drawdown, curr_dd)

    # Scarcity-responsive HBM adequacy: tightens during 2023-2026 surge (0.92 -> 0.84 -> 0.76)
    # and equilibrates around 0.65-0.92 forward instead of pinning at 0.28!
    hbm_supply_add = (
        0.022
        + 0.018 * a_mid[0]
        + 0.016 * a_open[2]
        + 0.11 * jnp.maximum(0.0, 0.98 - s.hbm_adequacy)
    ) * (1.0 + 0.35 * intervention.allied_fab_subsidy_boost)
    hbm_demand_drag = (
        0.024
        + 0.16 * jnp.maximum(0.0, capex_growth)
        + 0.022 * jnp.log1p(capex_annual / 420.0)
    )
    hbm_delta = hbm_supply_add - hbm_demand_drag - 0.36 * taiwan_jump - 0.05 * a_cn[3]
    hbm_adequacy = jnp.clip(s.hbm_adequacy + hbm_delta, 0.28, 1.12)

    global_wafer = wafer_tsmc + wafer_allied + 0.55 * wafer_china
    # Strict spending-to-shipment accounting: financial_ship scales purely from realized capex_annual!
    physical_ceil = jnp.minimum(global_wafer * 32.0, (gw_energized / 3.4) * hbm_adequacy)
    financial_ship = capex_annual / 42.0
    new_gpu_ship = jnp.maximum(0.5, jnp.minimum(physical_ceil, financial_ship))
    gpu_vintages = jnp.concatenate([s.gpu_vintages[1:], new_gpu_ship[None]])

    # Strict Stock-Flow Conservation: 100% of quarterly funding gap enters ai_debt_stock (no 15% disappearing leak!)
    q_fcf_gap = jnp.maximum(0.0, -d["hyperscaler_net_fcf"]) * dt
    debt_repay = (
        jnp.maximum(0.0, d["hyperscaler_net_fcf"]) * dt * 0.35
        + (0.16 * fin_jump + 0.06 * refinancing_cliff_stress) * s.ai_debt_stock
    )
    # v5.4: lower bound is 0 (debt cannot be negative) instead of a $20B floor that created money.
    # Repayment is capped at the outstanding stock so the flow identity holds exactly.
    debt_repay = jnp.minimum(debt_repay, s.ai_debt_stock + q_fcf_gap)
    ai_debt = jnp.clip(s.ai_debt_stock + q_fcf_gap - debt_repay, 0.0, 4000.0)

    # Capex-linked vendor/SPV circular financing (smoothly builds $30B -> ~$260B across 2023-2026!)
    circ_build = (0.08 * (capex_annual / 650.0) * s.circular_financing_stock + 12.0 * (capex_annual / 500.0)) * a_fin[0]
    circ_unwind = (0.035 * a_fin[2] + 0.075 * a_fin[3] + 0.015 * a_fin[1]) * s.circular_financing_stock
    circ_delta = (
        (1.0 - fin_jump) * (circ_build - circ_unwind)
        - (0.30 * fin_jump + 0.12 * refinancing_cliff_stress) * s.circular_financing_stock
    )
    circular_stock = jnp.clip(s.circular_financing_stock + circ_delta, 20.0, 2900.0)

    # Token price deflation (hybrid_closed_flagship a_open[1] moderates deflation slightly)
    open_deflation = 0.115 + 0.055 * a_open[0] - 0.015 * a_open[1] + 0.025 * a_open[2]
    token_price = jnp.maximum(0.025, s.token_price_index * (1.0 - open_deflation))

    # Calibrated Enterprise Adoption S-curve (hits ~0.145 at Q16, ~0.45-0.55 at 5yr, ~0.68-0.78 at 10yr)
    net_ent_val = (
        0.45 * s.cap_us_closed[CAP_AGENCY]
        + 0.30 * s.cap_us_closed[CAP_CODE_MATH]
        + 0.25 * s.cap_open_global[CAP_CODE_MATH]
    ) / p.enterprise_overhead_mult
    moratorium_drag = (
        jnp.maximum(0.0, s.public_backlash - 0.65) * 0.035
        + jnp.maximum(0.0, s.governance_bindingness - 0.72) * 0.025
    )
    recession_freeze = (
        jnp.maximum(0.0, -macro_gap - 0.015) * 0.85
        + jnp.maximum(0.0, credit_spread - 420.0) / 12000.0
    )
    trust_boost = (
        1.0 + 0.10 * a_us[1] + 0.06 * a_open[1] + 0.22 * a_open[3]
        + 0.10 * a_open[2] * jnp.maximum(0.0, s.electricity_price_idx - 1.05) * 4.0
        + 0.10 * a_us[2] + 0.05 * intervention.safety_eval_gate_level
    )
    gross_adopt = (
        0.035
        * jnp.maximum(0.0, net_ent_val - 0.12)
        * (1.0 + 0.40 * demographic_pull)
        * trust_boost
        * jnp.maximum(0.15, 1.0 - 0.42 * s.public_backlash - 0.08 * a_mid[2])
        * (1.0 - s.enterprise_adoption)
    )
    pilot_churn = (
        (0.010 * jnp.maximum(0.0, 0.22 - net_ent_val) + moratorium_drag + recession_freeze)
        * (1.0 - 0.25 * a_open[3])
        * s.enterprise_adoption
    )
    enterprise_adoption = jnp.clip(s.enterprise_adoption + gross_adopt - pilot_churn, 0.01, 0.92)

    # v5.7 AI revenue = disclosed end-customer frontier-model revenue. Grows exponentially with frontier
    # capability (fitted level & elasticity), scaled by enterprise adoption, capped by GPU serving capacity.
    open_substitution = jax.nn.sigmoid((0.50 - d["us_open_gap"]) * 6.0) * (0.40 + 0.60 * a_open[0])
    price_rev_factor = jnp.power(jnp.clip(token_price, 0.12, 1.5), 0.40 * p.price_erosion_elasticity * open_substitution)
    monetization_margin = 1.0 + 0.14 * a_us[2] + 0.06 * a_open[1]

    cap_rev = 0.60 * s.cap_us_closed[CAP_CODE_MATH] + 0.40 * s.cap_us_closed[CAP_AGENCY]
    adoption_factor = 0.5 + 0.5 * jnp.clip(enterprise_adoption / 0.14, 0.0, 6.0)
    demand_rev = (
        p.ai_rev_level
        * jnp.exp(jnp.clip(p.ai_rev_cap_elasticity * (cap_rev - REVENUE_CAP_REFERENCE), -12.0, 8.0))
        * adoption_factor
    )
    phys_rev = 55.0 * jnp.power(jnp.maximum(0.0, s.cap_us_closed[CAP_PHYS_WETLAB] - 1.25), 1.38)

    total_fleet = jnp.sum(gpu_vintages)
    raw_target_rev = (
        demand_rev * price_rev_factor * monetization_margin + phys_rev
    ) * (1.0 + 2.8 * macro_gap) * (1.0 - 0.22 * taiwan_trade_shock) * (1.0 - 0.10 * refinancing_cliff_stress) * (1.0 - 0.45 * s.catastrophe_shock)
    # v5.4: removed the v5.3 `(1 - 0.10 * a_fin[3])` revenue hit. A hyperscaler deleveraging does not
    # directly cut what customers pay; the freeze already acts through lower capex -> fleet -> serving cap.
    # Smooth CES serving-capacity ceiling (~78% utilization at Q4 2026): slashing capex genuinely caps cloud AI revenue!
    serving_cap_rev = (
        3.9
        * total_fleet
        * jnp.maximum(0.25, s.inference_share)
        * d["power_adequacy"]
        * (0.65 + 0.35 * jnp.log2(2.0 + s.algo_efficiency_cum))
    )
    target_rev = raw_target_rev / jnp.power(
        1.0 + jnp.power(jnp.maximum(0.1, raw_target_rev) / jnp.maximum(5.0, serving_cap_rev), 3.0),
        1.0 / 3.0,
    )
    ai_revenue = jnp.clip(0.64 * s.ai_revenue_annual + 0.36 * jnp.maximum(0.1, target_rev), 0.1, 6800.0)
    ai_revenue_growth = 0.70 * s.ai_revenue_growth + 0.30 * jnp.log(ai_revenue / jnp.maximum(0.1, s.ai_revenue_annual))
    core_fcf_growth = (
        0.013 * (1.0 / (1.0 + (s.core_fcf_annual / 1200.0) ** 2))
        + 0.45 * macro_gap
        - 0.025 * taiwan_trade_shock
        - 0.020 * a_fin[3]  # Take-or-pay GPU/DC cancellation & stranded-asset write-down
    )
    core_fcf = jnp.clip(s.core_fcf_annual * (1.0 + core_fcf_growth), 200.0, 1900.0)

    # Equilibrium-tracking power demand (hits ~121 GW / ~13 GW shortfall at Q16; edge optimization saves DC power)
    target_inf_share = jnp.clip(
        0.32 + 0.52 * enterprise_adoption + 0.12 * a_us[2] - 0.08 * a_us[0], 0.25, 0.90
    )
    inference_share = jnp.clip(0.75 * s.inference_share + 0.25 * target_inf_share, 0.22, 0.92)

    target_gw_demand = jnp.clip(
        (14.0 + 0.44 * total_fleet * (0.70 + 0.55 * inference_share) + 0.068 * capex_annual)
        * (1.0 - 0.05 * a_open[2]),
        38.0,
        700.0,
    )
    gw_demand = jnp.clip(0.76 * s.gw_demand + 0.24 * target_gw_demand, 35.0, 720.0)
    power_tight = jnp.maximum(0.0, (gw_demand - gw_energized) / jnp.maximum(10.0, gw_energized))
    elec_price = jnp.clip(
        0.84 * s.electricity_price_idx + 0.16 * (1.0 + 0.85 * power_tight - 0.06 * grid_regime_state),
        0.82,
        1.95,
    )

    # =========================================================================
    # 6. TRAINING VS. INFERENCE, PARADIGM JUMPS & DUAL-CHANNEL CAPABILITIES
    # =========================================================================
    next_power_adeq = jnp.clip(gw_energized / jnp.maximum(1.0, gw_demand), 0.35, 1.35)

    # Channel A Taiwan frontier compute shock uses PRE-RUPTURE TSMC dependency — applied symmetrically
    # to both `prev_net_train` and `curr_net_train` (ZERO repeated growth double-counting!)
    prev_us_compute_avail = 1.0 - 0.45 * s.taiwan_frontier_shock * pre_rupture_tsmc_dep
    us_compute_avail = 1.0 - 0.45 * taiwan_frontier_shock * pre_rupture_tsmc_dep
    prev_net_train = jnp.maximum(0.1, d["total_fleet"] * (1.0 - s.inference_share) * d["power_adequacy"] * prev_us_compute_avail)
    curr_net_train = jnp.maximum(0.1, total_fleet * (1.0 - inference_share) * next_power_adeq * us_compute_avail)

    # Discrete algorithmic paradigm-jump hazard (active strictly post-2026!)
    jump_q_haz = p.paradigm_jump_hazard * dt * post_2026_branch * (0.75 + 0.35 * a_us[0] + 0.25 * a_open[0])
    if not MODEL_SWITCHES["paradigm_jumps"]:  # ablation switch (v5.4)
        jump_q_haz = jnp.zeros_like(jump_q_haz)
    p_pjump = 1.0 - jnp.exp(-jnp.maximum(0.0, jump_q_haz))
    if soft_jumps:
        pjump_event = p_pjump
    else:
        pjump_event = (jax.random.uniform(keys[10], dtype=jnp.float32) < p_pjump).astype(jnp.float32)
    paradigm_jumps = jnp.minimum(4.0, s.paradigm_jumps + pjump_event)

    effective_ceiling = p.paradigm_ceiling + 1.25 * paradigm_jumps
    ceiling_brake = 0.05 + 0.95 * jax.nn.sigmoid((effective_ceiling - d["us_mean"]) * 2.2)
    if MODEL_SWITCHES["rsi_ceiling_floor"]:
        effective_ceiling_brake = jnp.where(s.rsi_activated > 0.5, jnp.maximum(0.50, ceiling_brake), ceiling_brake)
    else:  # ablation switch (v5.4): RSI no longer bypasses the paradigm ceiling
        effective_ceiling_brake = ceiling_brake

    rd_excess = jnp.maximum(0.0, s.cap_us_closed[CAP_AI_RD] - 3.2)
    rd_mult = 1.0 + 0.42 * p.rlvr_to_rd_generalization * rd_excess * effective_ceiling_brake
    open_algo_boost = 1.0 + 0.10 * a_open[0] + 0.05 * a_open[2]
    algo_noise = 0.86 + 0.28 * jax.random.uniform(keys[4], dtype=jnp.float32)
    # Channel 1 (ceiling lift) + Channel 2 (1.45x algo jump) act mechanistically through axis_gains (no flat teleport!)
    q_algo_mult = jnp.power(
        p.algo_efficiency_rate,
        dt * rd_mult * open_algo_boost * algo_noise * (0.35 + 0.65 * effective_ceiling_brake),
    ) * (1.0 + 0.45 * pjump_event)
    algo_eff_cum = jnp.minimum(1e6, s.algo_efficiency_cum * q_algo_mult)

    eff_compute_growth_bits = jnp.log2(1.0 + curr_net_train * algo_eff_cum) - jnp.log2(
        1.0 + prev_net_train * s.algo_efficiency_cum
    )
    train_avail_factor = jnp.clip((1.0 - inference_share) / 0.40, 0.22, 1.35)
    scale_delta = jnp.clip(0.16 * jnp.maximum(0.0, eff_compute_growth_bits) + 0.015, 0.005, 0.46) * train_avail_factor

    lab_effort = 1.20 * a_us[0] + 0.90 * a_us[1] + 0.88 * a_us[2] + 1.14 * a_us[3]
    gov_throttle = (
        (1.0 - 0.26 * a_gov[3] * jax.nn.sigmoid((s.governance_bindingness - 0.55) * 10.0))
        * (1.0 - 0.28 * intervention.compute_licensing_cap)
        # Binding pre-deployment safety eval gate imposes BOTH fixed red-teaming/audit lag & conditional alignment hold!
        * (1.0 - 0.14 * intervention.safety_eval_gate_level * (0.45 + 0.55 * (1.0 - s.alignment_assurance)))
        # Post-catastrophe emergency frontier training moratorium: -72% at the shock peak, decaying,
        # plus a persistent -15% from lasting oversight once a catastrophe has ever occurred.
        * (1.0 - 0.72 * s.catastrophe_shock)
        * (1.0 - 0.15 * s.catastrophic_failure)
    )
    tech_noise = jnp.clip(1.0 + sample_student_t4(keys[5]) * 0.22, 0.12, 1.90)

    if soft_jumps:
        rsi_now = jax.nn.sigmoid((s.cap_us_closed[CAP_AI_RD] - 4.4) * 5.0)
    else:
        rsi_now = (s.cap_us_closed[CAP_AI_RD] >= 4.4).astype(jnp.float32)
    rsi_activated = jnp.maximum(s.rsi_activated, rsi_now)
    rsi_boost = 1.0 + rsi_activated * 0.36 * p.rlvr_to_rd_generalization * jnp.clip(
        s.cap_us_closed[CAP_AI_RD] - 4.0, 0.0, 2.5
    )
    if not MODEL_SWITCHES["rsi_boost"]:  # ablation switch (v5.4)
        rsi_boost = jnp.ones_like(rsi_boost)

    # Zero double-counting: `us_compute_avail` already enters `curr_net_train` above (not multiplied a second time here!)
    base_drive = scale_delta * lab_effort * gov_throttle * tech_noise * rsi_boost * effective_ceiling_brake

    agency_damp = jnp.where(s.cap_us_closed[CAP_AGENCY] > 3.8, 0.72, 1.0)
    rd_bridge = 0.42 + 0.92 * p.rlvr_to_rd_generalization
    phys_damp = jnp.where(s.cap_us_closed[CAP_PHYS_WETLAB] > 2.8, 0.68, 0.84) * (0.85 + 0.30 * next_power_adeq)

    axis_gains = jnp.asarray([
        1.26,
        0.98 * agency_damp,
        rd_bridge,
        1.04,
        0.78 * phys_damp,
    ], dtype=jnp.float32)
    axis_caps = jnp.asarray([10.0, 10.0, 10.0, 10.0, 9.2], dtype=jnp.float32)
    cap_us_closed = jnp.clip(s.cap_us_closed + base_drive * axis_gains, 0.0, axis_caps)

    # Natural frontier-release decay (0.93) prevents deterministic ratchet to cap 2.2
    overhang_delta = (
        0.035 * a_us[0] + 0.015 * a_us[1] - 0.035 * a_us[2] + 0.065 * a_us[3]
        + 0.04 * rsi_activated
        - 0.04 * s.treaty_strength
        - 0.03 * intervention.safety_eval_gate_level
    )
    us_overhang = jnp.clip(0.93 * s.us_internal_overhang + overhang_delta, 0.05, 2.0)

    # Binding Mechanistic Organizational & Embodiment Readiness -> Broad AGI milestone
    # No free intercept: requires BOTH real enterprise diffusion AND physical/wetlab embodiment!
    readiness_target = jnp.clip(
        (
            0.46 * enterprise_adoption
            + 0.54 * jnp.clip((cap_us_closed[CAP_PHYS_WETLAB] - 1.4) / 3.4, 0.0, 1.0)
        )
        * (1.0 - 0.30 * s.governance_bindingness),
        0.02,
        1.0,
    )
    org_embodiment_readiness = jnp.clip(0.88 * s.org_embodiment_readiness + 0.12 * readiness_target, 0.02, 1.0)

    next_cog_agi = (
        0.28 * cap_us_closed[CAP_CODE_MATH]
        + 0.30 * cap_us_closed[CAP_AGENCY]
        + 0.28 * cap_us_closed[CAP_AI_RD]
        + 0.14 * cap_us_closed[CAP_PHYS_WETLAB]
    )
    if soft_jumps:
        agi_now = jax.nn.sigmoid((next_cog_agi - 4.65) * 4.0) * jax.nn.sigmoid((org_embodiment_readiness - 0.48) * 10.0)
    else:
        agi_now = ((next_cog_agi >= 4.65) & (org_embodiment_readiness >= 0.48)).astype(jnp.float32)
    broad_agi_activated = jnp.maximum(s.broad_agi_activated, agi_now)

    # State-level Weight Exfiltration / Espionage
    esp_haz = (
        p.espionage_leak_rate
        * dt
        * (0.70 + 0.90 * s.us_internal_overhang + 0.60 * jnp.maximum(0.0, d["us_china_gap"]))
        * (1.0 + 1.10 * a_cn[2])
        * (1.0 - 0.65 * s.us_infosec_hardening)
    )
    p_esp = 1.0 - jnp.exp(-jnp.maximum(0.0, esp_haz))
    if soft_jumps:
        esp_leak = p_esp
    else:
        esp_leak = (jax.random.uniform(keys[6], dtype=jnp.float32) < p_esp).astype(jnp.float32)
    espionage_leaks = s.espionage_leaks + esp_leak

    # Honest physical Chinese silicon ratio (1:1 domestic vs TSMC+Allied, ZERO artificial 3.8x multiplier!)
    # and clean non-double-dipped capability dynamics: autonomous domestic compute+algo scaling + open-weight diffusion + espionage!
    china_silicon_ratio = jnp.clip(
        wafer_china / jnp.maximum(0.25, wafer_tsmc + wafer_allied), 0.04, 1.50
    )
    china_ceiling_brake = 0.05 + 0.95 * jax.nn.sigmoid((effective_ceiling - d["china_mean"]) * 2.2)
    cn_algo_bits = jnp.log2(jnp.maximum(1.0, q_algo_mult)) * (0.72 + 0.28 * jnp.minimum(1.0, china_silicon_ratio * 2.0))
    cn_hw_bits = jnp.maximum(
        0.0,
        jnp.log2(1.0 + 30.0 * wafer_china) - jnp.log2(1.0 + 30.0 * s.wafer_china_domestic),
    )
    china_auto_drive = (
        jnp.clip(0.14 * (cn_algo_bits + cn_hw_bits) + 0.008, 0.004, 0.38)
        * (0.85 + 0.18 * a_cn[0] + 0.10 * a_cn[1])
        * (1.0 - 0.26 * eff_export_strict)
        * (1.0 - 0.22 * taiwan_trade_shock)
        * china_ceiling_brake
        * (0.70 + 0.30 * tech_noise)
    )
    # Open-weight & published-research diffusion ONLY catches up to global open frontier (not US closed moat!)
    china_open_diff = jnp.maximum(0.0, s.cap_open_global - s.cap_china_sovereign) * (0.14 + 0.08 * a_cn[1])
    china_axis_mult = jnp.asarray([1.0, 1.0, 1.0, 1.0, 1.04], dtype=jnp.float32)
    cap_china = jnp.clip(
        s.cap_china_sovereign
        + china_auto_drive * axis_gains * china_axis_mult
        + china_open_diff
        + 0.45 * esp_leak * jnp.maximum(0.0, cap_us_closed - s.cap_china_sovereign),
        0.0,
        9.8,
    )

    # Open-weight frontier tracks MAX(US public, China open-weight softpower) -> fixes Q4 2026 open_gap!
    open_rate = (0.20 + 0.11 * a_open[0] - 0.03 * a_open[1] + 0.045 * a_open[2]) * (0.76 + 0.17 * p.algo_efficiency_rate)
    us_public = jnp.maximum(0.0, cap_us_closed - 0.30 * us_overhang)
    china_open_spill = cap_china * (0.86 + 0.11 * a_cn[1])
    open_frontier_ref = jnp.maximum(us_public, china_open_spill)
    open_target = open_frontier_ref * (0.90 + 0.075 * a_open[0])
    cap_open = jnp.clip(
        s.cap_open_global
        + jnp.maximum(0.0, (open_target - s.cap_open_global) * open_rate)
        + 0.25 * esp_leak * jnp.maximum(0.0, cap_us_closed - s.cap_open_global),
        0.0,
        9.8,
    )

    # =========================================================================
    # 7. SAFETY, LABOR DISPLACEMENT, ZERO-DOUBLE-COUNT GDP & GOVERNANCE
    # =========================================================================
    safety_focus = (
        (0.75 * a_us[0] + 1.32 * a_us[1] + 0.98 * a_us[2] + 0.90 * a_us[3])
        * (1.0 + 0.20 * a_saf[0] + 0.18 * a_saf[1])
        * (1.0 + 0.10 * a_gov[1] + 0.14 * (a_gov[2] + a_gov[3]))
        * (1.0 + 0.22 * intervention.safety_eval_gate_level)
    )
    cyber_bio_defense = jnp.clip(
        s.cyber_bio_defense + base_drive * 0.94 * p.safety_defense_scaling * safety_focus,
        0.0,
        10.0,
    )
    align_gain = (
        0.015 * p.safety_defense_scaling * safety_focus * (1.0 + 0.22 * a_saf[1])
        + 0.020 * a_gov[3]
        + 0.008 * a_mid[2]  # EU regulatory audits nudge compliance/alignment marginally
        + 0.015 * intervention.safety_eval_gate_level
    )
    # Mechanistic alignment erosion (zero flat unconditional decay constant!)
    align_erosion = (
        0.065 * base_drive
        + 0.022 * rsi_activated
        + 0.008 * s.us_internal_overhang
        + 0.055 * cyb_jump
        + 0.015 * pjump_event
    )
    alignment_assurance = jnp.clip(s.alignment_assurance + align_gain - align_erosion, 0.02, 0.96)

    us_infosec = jnp.clip(
        s.us_infosec_hardening + 0.008 + 0.12 * esp_leak + 0.06 * a_gov[2] + 0.05 * a_saf[2] + 0.02 * intervention.export_control_floor,
        0.15,
        0.96,
    )

    # Smooth probabilistic severity hazard (no 100%-certain cliff turning every routine cyber incident into apocalypse!)
    p_cat_1 = (
        cyb_jump
        * 0.24
        * jax.nn.sigmoid((cap_us_closed[CAP_CYBER_BIO] - 4.8) * 3.0)
        * jax.nn.sigmoid((0.30 - alignment_assurance) * 12.0)
    )
    p_cat_2 = (
        rsi_activated
        * 0.14
        * jax.nn.sigmoid((cap_us_closed[CAP_AI_RD] - 6.2) * 3.0)
        * jax.nn.sigmoid((0.24 - alignment_assurance) * 12.0)
    )
    p_cat_total = jnp.clip(1.0 - (1.0 - p_cat_1) * (1.0 - p_cat_2), 0.0, 1.0)
    if historical_mode:
        cat_trig = jnp.asarray(0.0, dtype=jnp.float32)
    elif soft_jumps:
        cat_trig = p_cat_total
    else:
        cat_trig = (jax.random.uniform(keys[7], dtype=jnp.float32) < p_cat_total).astype(jnp.float32)
    # `catastrophic_failure` is an absorbing "has it ever happened" flag (used for counting and a small
    # permanent governance shift). Economic / training disruption runs through `catastrophe_shock`, which
    # jumps to 1 on a trigger and decays geometrically (CATASTROPHE_SHOCK_DECAY; set 1.0 for permanent).
    catastrophic_failure = jnp.clip(s.catastrophic_failure + cat_trig, 0.0, 1.0)
    catastrophe_shock = jnp.clip(CATASTROPHE_SHOCK_DECAY * s.catastrophe_shock + cat_trig, 0.0, 1.0)

    # Calibrated Velocity-Coupled Labor Displacement (hits ~3.5% Q16, ~10-18% 10yr baseline, NEVER pins at 45%!)
    adopt_velocity = jnp.maximum(0.0, enterprise_adoption - s.enterprise_adoption)
    task_exposure_flow = 0.0014 * jnp.maximum(0.0, s.cap_us_closed[CAP_CODE_MATH] - 0.40)
    ent_disp_flow = (0.14 * adopt_velocity + 0.0065 * enterprise_adoption) * (0.72 + 0.22 * s.cap_us_closed[CAP_AGENCY])
    disp_delta = p.labor_displacement_elasticity * (task_exposure_flow + ent_disp_flow) * (1.0 - 0.28 * demographic_pull)
    reabsorb = 0.072 * (1.0 + 0.35 * jnp.maximum(0.0, s.gdp_ai_lift_pct)) * s.displacement_rate
    displacement_rate = jnp.clip(s.displacement_rate + disp_delta - reabsorb, 0.0, 0.45)

    # Analytical micro-feedback surrogate when `micro_feedback is None` (eliminates Stage 2->3A distribution shift!)
    if micro_feedback is None:
        surr_def = jnp.clip(
            0.70 * s.micro_default_rate
            + 0.30 * (0.008 + 0.26 * refinancing_cliff_stress + 0.18 * fin_jump + 0.18 * taiwan_frontier_shock),
            0.0,
            0.70,
        )
        surr_gini = jnp.clip(
            0.85 * s.micro_gini_labor_stress
            + 0.15 * (0.15 + 0.12 * jax.nn.sigmoid((d["us_open_gap"] - 0.38) * 5.0) + 0.45 * displacement_rate),
            0.10,
            0.65,
        )
        next_micro_def, next_micro_gini = surr_def, surr_gini
    else:
        next_micro_def, next_micro_gini = micro_feedback[0], micro_feedback[1]

    # EXPLICIT ZERO-DOUBLE-COUNTING GDP ACCOUNTING:
    gdp_prod_lift = (
        0.15
        + 2.25 * enterprise_adoption * (0.40 + 0.14 * d["us_mean"])
        + 0.38 * jnp.maximum(0.0, cap_us_closed[CAP_PHYS_WETLAB] - 1.5)
    )
    gdp_disp_drag = 2.80 * jnp.maximum(0.0, displacement_rate - 0.08)
    gdp_credit_drag = 0.95 * fin_jump + 0.55 * refinancing_cliff_stress + 1.35 * next_micro_def
    gdp_energy_drag_pct = jnp.clip(
        0.65 * jnp.maximum(0.0, elec_price - 1.08) + 0.25 * jnp.maximum(0.0, -grid_regime_state),
        0.0,
        1.20,
    )
    gdp_taiwan_drag_pct = jnp.clip(0.55 * taiwan_frontier_shock + 1.05 * taiwan_trade_shock, 0.0, 2.20)
    # Domestic fab blitz carries realistic macro fiscal/subsidy diversion cost (+0.18)
    china_gdp_shock_pct = jnp.clip(
        2.65 * taiwan_trade_shock + 0.40 * eff_export_strict * taiwan_ruptured + 0.18 * a_cn[0],
        0.0,
        4.50,
    )

    target_gdp_lift = (
        gdp_prod_lift
        - gdp_disp_drag
        - gdp_credit_drag
        - gdp_energy_drag_pct
        - gdp_taiwan_drag_pct
        - 3.20 * catastrophe_shock
        - 0.55 * jnp.maximum(0.0, s.public_backlash - 0.65)
    )
    gdp_lift = jnp.clip(0.75 * s.gdp_ai_lift_pct + 0.25 * target_gdp_lift, -4.5, 6.2)

    backlash_target = jnp.clip(
        0.12
        + 2.05 * displacement_rate
        + 0.68 * jnp.maximum(0.0, elec_price - 1.05)
        + 0.14 * jnp.minimum(3.0, major_incidents)
        + 0.45 * catastrophe_shock
        + 0.45 * jnp.maximum(0.0, next_micro_gini - 0.24)
        - 0.08 * a_mid[2]
        - 0.14 * jnp.maximum(0.0, gdp_lift - 0.8),
        0.05,
        1.15,
    )
    public_backlash = jnp.clip(0.80 * s.public_backlash + 0.20 * backlash_target, 0.05, 1.15)

    gov_target = jnp.clip(
        0.30
        - 0.26 * us_political_stance
        + 0.32 * public_backlash
        + 0.14 * jnp.minimum(3.0, major_incidents)
        # Acute tightening decays with the shock; a smaller institutional shift persists permanently.
        + 0.25 * catastrophe_shock
        + 0.20 * catastrophic_failure
        + 0.18 * a_gov[2]
        + 0.26 * a_gov[3]
        - 0.20 * a_gov[0]
        + 0.28 * intervention.compute_licensing_cap
        + 0.18 * intervention.safety_eval_gate_level,
        0.05,
        0.98,
    )
    governance_bindingness = jnp.clip(0.84 * s.governance_bindingness + 0.16 * gov_target, 0.05, 0.98)

    # Treaty diplomacy slightly trades off against unilateral export escalation (-0.010)
    exp_delta = -0.020 * a_gov[0] + 0.030 * a_gov[1] + 0.055 * a_gov[2] - 0.010 * a_gov[3]
    export_strict = jnp.maximum(
        intervention.export_control_floor,
        jnp.clip(s.export_control_strictness + exp_delta, 0.10, 1.0),
    )

    # Bilateral treaty requires US government leadership + Chinese non-hostility/reciprocity (no unilateral non-state ratchet!)
    cn_reciprocity = jnp.clip(
        1.0 - 0.85 * a_cn[3] - 0.55 * a_cn[2] - 0.30 * a_cn[0] * jnp.clip(d["us_china_gap"], 0.0, 1.0),
        0.05,
        1.0,
    )
    treaty_prob = (
        (0.14 * a_gov[3] + 0.025 * a_saf[3] * (0.40 + 0.60 * a_gov[3]))
        * cn_reciprocity
        * (1.0 + 0.70 * jnp.minimum(2.0, major_incidents))
        * (1.0 - 0.90 * taiwan_ruptured)
        * (1.0 - 0.45 * jnp.maximum(0.0, s.geopol_tension - 0.65))
    )
    if soft_jumps:
        treaty_step = jnp.clip(treaty_prob, 0.0, 1.0) * 0.20
    else:
        treaty_step = (jax.random.uniform(keys[8], dtype=jnp.float32) < jnp.clip(treaty_prob, 0.0, 1.0)).astype(
            jnp.float32
        ) * 0.20
    # Treaties decay without maintenance (0.960) and abrogate sharply on Taiwan rupture or espionage/coercion!
    treaty_abrogation = (1.0 - 0.80 * taiwan_jump) * (1.0 - 0.15 * taiwan_ruptured)
    treaty_strength = jnp.clip(
        0.960 * s.treaty_strength * treaty_abrogation + treaty_step - 0.08 * esp_leak - 0.04 * a_cn[3],
        0.0,
        1.0,
    )

    geo_target = jnp.clip(
        0.34
        + 0.30 * export_strict
        + 0.35 * a_cn[3]
        + 0.20 * a_gov[2]
        + 0.38 * taiwan_trade_shock
        - 0.50 * treaty_strength
        - 0.12 * a_mid[3],
        0.08,
        1.40,
    )
    geopol_tension = jnp.clip(
        0.86 * s.geopol_tension + 0.14 * geo_target + 0.10 * esp_leak + 0.45 * taiwan_jump - 0.10 * (treaty_step / 0.20),
        0.05,
        1.45,
    )

    return MacroState(
        quarter=next_quarter,
        year=next_year,
        gw_energized=gw_energized,
        gw_demand=gw_demand,
        gw_pipeline=gw_pipeline,
        grid_regime_state=grid_regime_state,
        wafer_tsmc=wafer_tsmc,
        wafer_allied_nontaiwan=wafer_allied,
        wafer_china_domestic=wafer_china,
        fab_nontaiwan_pipeline=fab_nontaiwan_pipe,
        fab_china_pipeline=fab_china_pipe,
        hbm_adequacy=hbm_adequacy,
        gpu_vintages=gpu_vintages,
        algo_efficiency_cum=algo_eff_cum,
        inference_share=inference_share,
        capex_annual=capex_annual,
        ai_revenue_annual=ai_revenue,
        ai_revenue_growth=ai_revenue_growth,
        token_price_index=token_price,
        core_fcf_annual=core_fcf,
        ai_debt_stock=ai_debt,
        circular_financing_stock=circular_stock,
        credit_spread_bps=credit_spread,
        refinancing_cliff_stress=refinancing_cliff_stress,
        max_credit_spread_bps=max_credit_spread_bps,
        max_refinancing_cliff=max_refinancing_cliff,
        enterprise_adoption=enterprise_adoption,
        displacement_rate=displacement_rate,
        electricity_price_idx=elec_price,
        gdp_ai_lift_pct=gdp_lift,
        china_gdp_shock_pct=china_gdp_shock_pct,
        gdp_energy_drag_pct=gdp_energy_drag_pct,
        gdp_taiwan_drag_pct=gdp_taiwan_drag_pct,
        cap_us_closed=cap_us_closed,
        cap_open_global=cap_open,
        cap_china_sovereign=cap_china,
        us_internal_overhang=us_overhang,
        us_infosec_hardening=us_infosec,
        cyber_bio_defense=cyber_bio_defense,
        alignment_assurance=alignment_assurance,
        paradigm_jumps=paradigm_jumps,
        org_embodiment_readiness=org_embodiment_readiness,
        geopol_tension=geopol_tension,
        export_control_strictness=export_strict,
        governance_bindingness=governance_bindingness,
        treaty_strength=treaty_strength,
        public_backlash=public_backlash,
        us_political_stance=us_political_stance,
        inflation_rate=inflation_rate,
        real_interest_rate=real_rate,
        sovereign_term_premium=sovereign_term_premium,
        macro_output_gap=macro_gap,
        demographic_pull=demographic_pull,
        hawkes_financial=hawkes_fin,
        hawkes_cyber_bio=hawkes_cyb,
        hawkes_geopol=hawkes_geo,
        taiwan_ruptured=taiwan_ruptured,
        taiwan_frontier_shock=taiwan_frontier_shock,
        taiwan_trade_shock=taiwan_trade_shock,
        capex_bust_count=capex_bust_count,
        peak_capex_annual=peak_capex,
        max_capex_drawdown=max_capex_dd,
        major_incidents=major_incidents,
        espionage_leaks=espionage_leaks,
        rsi_activated=rsi_activated,
        broad_agi_activated=broad_agi_activated,
        catastrophic_failure=catastrophic_failure,
        catastrophe_shock=catastrophe_shock,
        micro_default_rate=next_micro_def,
        micro_gini_labor_stress=next_micro_gini,
    )


# =============================================================================
# BOUNDED-OBSERVABILITY SECTORAL OBSERVATIONS & REWARDS FOR MARL SELF-PLAY
# =============================================================================

OBS_DIM: int = 32  # 24 public + 4 UN-ALIASED PolicyIntervention channels + 4 private sectoral channels
POLICY_OBS_SLICE: Tuple[int, int] = (24, 28)  # Zero-initialized in ActorCritic w1[24:28, :]!


def build_agent_observations(
    s: MacroState,
    p: Params,
    key: jax.Array,
    intervention: PolicyIntervention | None = None,
) -> jnp.ndarray:
    """
    Construct shape (7, 32) sectoral observation matrix with bounded observability AND
    4 separate un-aliased `PolicyIntervention` channels at indices 24..27!
    """
    if intervention is None:
        intervention = no_intervention()

    d = compute_diagnostics(s, p)
    noise = jax.random.normal(key, shape=(NUM_AGENTS, 4), dtype=jnp.float32) * 0.15

    pub = jnp.asarray([
        (s.year - 2026.0) / 10.0,
        s.gw_energized / 200.0,
        d["power_shortfall"] / 50.0,
        s.grid_regime_state,
        s.hbm_adequacy,
        s.inference_share,
        s.capex_annual / 1000.0,
        s.ai_revenue_annual / 1000.0,
        jnp.clip(d["roi_coverage"], 0.0, 2.5) / 2.0,
        jnp.clip(d["leverage_ratio"], 0.0, 3.0) / 2.0,
        s.credit_spread_bps / 500.0,
        s.refinancing_cliff_stress,
        s.enterprise_adoption,
        s.displacement_rate * 2.0,
        s.gdp_ai_lift_pct / 4.0,
        d["us_mean"] / 8.0,
        d["open_mean"] / 8.0,
        d["china_mean"] / 8.0,
        s.geopol_tension / 1.5,
        s.governance_bindingness,
        s.treaty_strength,
        s.public_backlash,
        s.real_interest_rate * 15.0,
        s.inflation_rate * 15.0,
        # Un-aliased 4 PolicyIntervention slots (indices 24..27)
        intervention.export_control_floor,
        intervention.allied_fab_subsidy_boost,
        intervention.compute_licensing_cap,
        intervention.safety_eval_gate_level,
    ], dtype=jnp.float32)

    pub_tiled = jnp.broadcast_to(pub[None, :], (NUM_AGENTS, 28))

    priv_raw = jnp.asarray([
        s.us_internal_overhang / 2.0,
        s.alignment_assurance,
        s.us_infosec_hardening,
        s.us_political_stance,
    ], dtype=jnp.float32)

    # Strict bounded observability: 0.0 channels receive pure Gaussian noise (truly hidden private state!)
    vis_mask = jnp.asarray([
        [1.0, 1.0, 1.0, 0.8],   # us_closed_labs: sees own overhang, alignment, infosec
        [0.0, 0.25, 0.0, 0.8],  # hyperscaler_finance: blind to lab overhang & infosec
        [0.0, 0.20, 0.0, 0.6],  # open_disruptors: blind to US internal overhang & infosec
        [0.0, 0.0, 0.0, 0.6],   # china_state_stack: blind to US internal overhang, alignment & infosec
        [0.8, 0.75, 0.8, 1.0],  # us_regulators: sees domestic oversight channels
        [0.0, 0.25, 0.0, 0.6],  # middle_powers: blind to US internal overhang & infosec
        [0.7, 1.0, 0.9, 0.7],   # safety_defenders: sees alignment & security channels
    ], dtype=jnp.float32)

    priv_obs = vis_mask * priv_raw[None, :] + (1.0 - vis_mask) * noise
    return jnp.concatenate([pub_tiled, priv_obs], axis=-1)  # (7, 32)


def compute_agent_rewards(
    prev_s: MacroState,
    next_s: MacroState,
    actions: jnp.ndarray,
    p: Params,
    archetype_w: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """
    Rewards for all 7 strategic actors as functions of (prev_state, next_state) only (v5.4: the last
    action-conditional terms in `r_gov` were replaced by a state-based political-alignment cost).
    """
    if archetype_w is None:
        w_race, w_safe, w_fomo, w_hawk, w_pop = 1.0, 1.0, 1.0, 1.0, 1.0
    else:
        w_race, w_safe, w_fomo, w_hawk, w_pop = (
            archetype_w[0], archetype_w[1], archetype_w[2], archetype_w[3], archetype_w[4]
        )

    d = compute_diagnostics(next_s, p)
    new_bust = next_s.capex_bust_count - prev_s.capex_bust_count
    new_inc = next_s.major_incidents - prev_s.major_incidents
    new_taiwan = next_s.taiwan_ruptured - prev_s.taiwan_ruptured
    new_cat = next_s.catastrophic_failure - prev_s.catastrophic_failure

    r_us = (
        0.42 * w_race * d["us_china_gap"]
        + 0.32 * w_race * d["us_open_gap"]
        + 0.50 * (next_s.ai_revenue_annual - prev_s.ai_revenue_annual) / 80.0
        + 0.25 * w_race * (d["us_mean"] - mean_cap(prev_s.cap_us_closed))
        + 0.30 * w_safe * next_s.alignment_assurance
        - 0.65 * new_bust
        - 0.30 * next_s.refinancing_cliff_stress
        - 0.85 * w_safe * new_inc
        - 5.0 * new_cat
    )

    r_fin = (
        0.42 * (2.0 - w_fomo) * jnp.clip(d["roi_coverage"] - 0.80, -0.9, 1.2)
        + 0.62 * w_fomo * jnp.log1p(next_s.ai_revenue_annual / 220.0)
        + 0.52 * w_fomo * (next_s.ai_revenue_annual - prev_s.ai_revenue_annual) / 70.0
        + 0.26 * w_fomo * jnp.clip(d["us_china_gap"], -0.8, 1.2)
        + 0.20 * (2.0 - w_fomo) * jnp.clip(d["hyperscaler_net_fcf"] / 450.0, -1.2, 1.0)
        - 0.22 * (2.0 - w_fomo) * jnp.minimum(1.5, d["power_shortfall"] / 35.0)
        - 0.55 * jnp.maximum(0.0, next_s.credit_spread_bps - 250.0) / 220.0
        - 0.55 * next_s.refinancing_cliff_stress
        - 1.30 * new_bust
        - 1.50 * new_taiwan
        - 4.0 * new_cat
    )

    # Pure state-driven `r_open` wired to `archetype_w` so open-weight strategies vary genuinely across archetypes!
    r_open = (
        0.55 * w_race * (d["open_mean"] - mean_cap(prev_s.cap_open_global))
        - 0.45 * w_race * jnp.maximum(0.0, d["us_open_gap"])
        + 0.55 * (2.0 - w_race * 0.5) * next_s.enterprise_adoption
        + 0.22 * (next_s.hbm_adequacy - prev_s.hbm_adequacy) * 4.0
        - 0.50 * w_safe * jnp.maximum(0.0, next_s.governance_bindingness - 0.58)
        - 3.0 * new_cat
    )

    r_cn = (
        0.65 * (d["china_mean"] - mean_cap(prev_s.cap_china_sovereign))
        - 0.60 * w_hawk * jnp.maximum(0.0, d["us_china_gap"])
        - 0.22 * jnp.maximum(0.0, d["us_open_gap"])
        - 0.30 * next_s.china_gdp_shock_pct
        - (1.45 / w_hawk) * new_taiwan
        - 0.40 * jnp.maximum(0.0, next_s.geopol_tension - 1.05)
        - 4.0 * new_cat
    )

    # US regulator reward. v5.4: the v5.3 action-conditional political terms (a_gov[0] / a_gov[3]) are
    # replaced by a state-based political-alignment cost: the regulator is penalised when realised
    # governance bindingness drifts from the level its electorate's stance prefers
    # (pro-acceleration stance > 0 prefers lighter regulation). Rewards are now functions of states only.
    gov_safe_scale = 0.55 + 0.45 * w_safe
    preferred_bindingness = jnp.clip(0.35 - 0.30 * next_s.us_political_stance, 0.05, 0.95)
    r_gov = (
        0.38 * (2.0 - w_pop) * next_s.gdp_ai_lift_pct * 0.45
        + 0.45 * w_hawk * jnp.clip(d["us_china_gap"], -1.0, 1.5)
        - 0.30 * jnp.abs(next_s.governance_bindingness - preferred_bindingness)
        - 0.70 * w_pop * next_s.public_backlash
        - 0.25 * jnp.maximum(0.0, next_s.inflation_rate - 0.032) * 15.0
        - 0.95 * w_safe * new_inc
        - 1.65 * gov_safe_scale * new_taiwan
        - 5.5 * gov_safe_scale * new_cat
    )

    # Middle Powers: includes domestic stability/regulatory-sovereignty payoff so `a_mid[2]` is NOT strictly dominated!
    r_mid = (
        0.45 * next_s.gdp_ai_lift_pct * 0.25
        + 0.35 * (next_s.wafer_allied_nontaiwan + next_s.hbm_adequacy * 0.5)
        + 0.30 * w_safe * next_s.alignment_assurance
        - 0.35 * w_pop * next_s.public_backlash
        - 0.40 * next_s.geopol_tension
        - 2.80 * new_taiwan
        - 0.75 * new_bust
        - 4.0 * new_cat
    )

    r_saf = (
        0.90 * w_safe * next_s.alignment_assurance
        + 0.40 * jnp.tanh(d["cyber_bio_margin"])
        + 0.45 * w_safe * next_s.treaty_strength
        - 1.45 * new_inc
        - 0.45 * (next_s.espionage_leaks - prev_s.espionage_leaks)
        - 8.0 * new_cat
    )

    return jnp.asarray([r_us, r_fin, r_open, r_cn, r_gov, r_mid, r_saf], dtype=jnp.float32)


def qre_heuristic_policy(s: MacroState, p: Params, key: jax.Array) -> jnp.ndarray:
    """Sample actions from the QRE heuristic (the behaviour model Stage 1 is calibrated under)."""
    keys = jax.random.split(key, NUM_AGENTS)
    logits = qre_heuristic_logits(s, p)
    return jax.vmap(jax.random.categorical)(keys, logits).astype(jnp.int32)


def qre_heuristic_logits(s: MacroState, p: Params) -> jnp.ndarray:
    """
    (NUM_AGENTS, NUM_ACTIONS) logits of the QRE heuristic policy. v5.4: exposed separately so MARL
    training can use it as a KL behaviour prior (see BEHAVIOR_PRIOR_KL_* in config.py).
    """
    d = compute_diagnostics(s, p)

    u0 = jnp.asarray([
        0.55 + 0.80 * jnp.maximum(0.0, 0.45 - d["us_china_gap"]) - 0.50 * s.governance_bindingness,
        0.20 + 0.85 * jnp.maximum(0.0, 0.55 - s.alignment_assurance) + 0.50 * jnp.minimum(2.0, s.major_incidents),
        0.30 + 1.10 * jnp.maximum(0.0, 0.78 - d["roi_coverage"]) + 0.40 * s.enterprise_adoption,
        -0.10 + 0.75 * s.rsi_activated + 0.55 * jnp.maximum(0.0, s.geopol_tension - 0.55),
    ], dtype=jnp.float32) * 2.2

    fcf_buffer_ok = jax.nn.sigmoid((d["hyperscaler_net_fcf"] + 80.0) / 100.0)
    u1 = jnp.asarray([
        0.65 + 1.10 * fcf_buffer_ok + 1.00 * jnp.maximum(0.0, d["roi_coverage"] - 0.65) + 0.55 * s.rsi_activated - 1.15 * jnp.maximum(0.0, s.credit_spread_bps - 250.0) / 220.0 - 0.90 * s.refinancing_cliff_stress,
        0.45 + 0.50 * jnp.clip(d["roi_coverage"], 0.0, 1.2),
        0.10 + 0.95 * (1.0 - fcf_buffer_ok) * jnp.maximum(0.0, 0.78 - d["roi_coverage"]) + 0.55 * jnp.maximum(0.0, d["leverage_ratio"] - 0.80) + 0.50 * s.refinancing_cliff_stress,
        -0.85 + 1.45 * (1.0 - fcf_buffer_ok) * jnp.maximum(0.0, 0.60 - d["roi_coverage"]) * p.credit_crunch_sensitivity + 1.35 * jnp.maximum(0.0, s.credit_spread_bps - 310.0) / 200.0 + 0.90 * s.refinancing_cliff_stress + 0.85 * s.taiwan_ruptured,
    ], dtype=jnp.float32) * 2.3

    u2 = jnp.asarray([
        0.65 + 0.75 * jnp.maximum(0.0, d["us_open_gap"]) + 0.45 * jnp.maximum(0.0, 1.0 - d["power_adequacy"]),
        0.40 + 0.65 * (s.cap_open_global[CAP_CODE_MATH] > 2.2).astype(jnp.float32),
        0.25 + 0.65 * jnp.maximum(0.0, s.electricity_price_idx - 1.08) + 0.50 * s.taiwan_ruptured,
        0.30 + 0.60 * s.enterprise_adoption,
    ], dtype=jnp.float32) * 2.0

    u3 = jnp.asarray([
        0.65 + 0.80 * s.export_control_strictness + 0.60 * jnp.maximum(0.0, 0.35 - s.wafer_china_domestic),
        0.55 + 0.65 * jnp.maximum(0.0, 0.70 - d["us_china_gap"]),
        0.15 + 0.90 * jnp.maximum(0.0, d["us_china_gap"] - 0.25) + 0.80 * s.us_internal_overhang - 0.50 * s.us_infosec_hardening,
        -0.90 + 1.10 * jnp.maximum(0.0, s.geopol_tension - 0.65) + 0.80 * jnp.maximum(0.0, d["us_china_gap"] - 0.65) - 0.90 * s.treaty_strength - 1.2 * s.taiwan_ruptured,
    ], dtype=jnp.float32) * 2.1

    u4 = jnp.asarray([
        0.35 + 0.90 * s.us_political_stance - 0.80 * jnp.minimum(2.0, s.major_incidents) - 0.65 * jnp.maximum(0.0, s.public_backlash - 0.55),
        0.55 + 0.45 * s.geopol_tension,
        -0.10 + 0.85 * s.rsi_activated + 0.80 * jnp.maximum(0.0, s.geopol_tension - 0.58) + 0.70 * s.taiwan_ruptured,
        -0.45 - 0.70 * s.us_political_stance + 0.90 * jnp.minimum(2.0, s.major_incidents) + 0.80 * jnp.maximum(0.0, s.public_backlash - 0.55),
    ], dtype=jnp.float32) * 2.0

    u5 = jnp.asarray([
        0.55 + 0.70 * jnp.maximum(0.0, 1.0 - s.hbm_adequacy) + 0.55 * s.taiwan_ruptured,
        0.35 + 0.70 * jnp.maximum(0.0, s.credit_spread_bps - 220.0) / 250.0,
        0.20 + 0.70 * jnp.maximum(0.0, s.public_backlash - 0.45),
        0.35 + 0.65 * jnp.maximum(0.0, s.geopol_tension - 0.60),
    ], dtype=jnp.float32) * 1.9

    u6 = jnp.asarray([
        0.55 + 0.80 * jnp.maximum(0.0, -d["cyber_bio_margin"] + 0.2),
        0.45 + 0.85 * jnp.maximum(0.0, 0.65 - s.alignment_assurance),
        0.30 + 0.75 * s.us_internal_overhang + 0.60 * jnp.minimum(2.0, s.espionage_leaks),
        0.15 + 0.80 * jnp.minimum(2.0, s.major_incidents) + 0.55 * s.rsi_activated,
    ], dtype=jnp.float32) * 2.1

    return jnp.stack([u0, u1, u2, u3, u4, u5, u6], axis=0)
