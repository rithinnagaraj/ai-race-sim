"""
v4 Pure-JAX Stock-Flow Consistent (SFC) Quarterly Physics Engine.

100% JIT-compilable, vmap-able, and scan-able (zero Python branching on traced values).
Supports two mathematically consistent modes:
- `soft_jumps=False` (exact discrete Poisson/Hawkes jumps for SMC calibration, MARL, and Eval)
- `soft_jumps=True`  (smooth sigmoid/expected-jump relaxation for differentiable MAP/Laplace warm-start)

Also provides:
- Heuristic bounded-rationality QRE baseline policy (`qre_action_probs`) used during Stage 1
  2022–2026 historical calibration (and as a sanity anchor for MARL).
- Partial/sectoral observation builder (`build_agent_observations`) for bounded observability.
- Per-agent institutional reward computation (`compute_agent_rewards`) for Stage 2 MARL self-play.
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
)

# Capability aggregation weights across the 5 jagged axes
CAP_WEIGHTS = jnp.asarray([0.22, 0.24, 0.24, 0.12, 0.18], dtype=jnp.float32)


def mean_cap(vec: jnp.ndarray) -> jnp.ndarray:
    return jnp.sum(vec * CAP_WEIGHTS, axis=-1)


def sample_student_t4(key: jax.Array, shape: Tuple[int, ...] = ()) -> jnp.ndarray:
    """Heavy-tailed Student-t(df=4) draws using pure JAX normals (clipped for FP32 safety)."""
    k1, k2 = jax.random.split(key)
    z = jax.random.normal(k1, shape=shape, dtype=jnp.float32)
    g = jax.random.normal(k2, shape=shape + (4,), dtype=jnp.float32)
    chi2 = jnp.maximum(1e-4, jnp.sum(g * g, axis=-1))
    t_val = z / jnp.sqrt(chi2 / 4.0)
    return jnp.clip(t_val, -6.0, 6.0)


def compute_diagnostics(s: MacroState, p: Params) -> Dict[str, jnp.ndarray]:
    """Stock-flow balance sheet & physical diagnostics (pure JAX)."""
    total_fleet = jnp.sum(s.gpu_vintages)
    power_shortfall = jnp.maximum(0.0, s.gw_demand - s.gw_energized)
    power_adequacy = jnp.clip(s.gw_energized / jnp.maximum(1.0, s.gw_demand), 0.35, 1.35)

    # 12% capital recovery on 4-yr depreciating capex (~0.34 * capex) + power opex + interest
    annual_power_opex = s.gw_energized * 0.65 * s.electricity_price_idx
    debt_service = (0.045 + s.credit_spread_bps / 10000.0) * s.ai_debt_stock
    required_direct_rev = 0.34 * s.capex_annual + annual_power_opex + debt_service
    roi_coverage = s.ai_revenue_annual / jnp.maximum(25.0, required_direct_rev)

    hyperscaler_net_fcf = s.core_fcf_annual + 0.55 * s.ai_revenue_annual - s.capex_annual
    leverage_ratio = (s.ai_debt_stock + 0.45 * s.circular_financing_stock) / jnp.maximum(
        120.0, s.core_fcf_annual + s.ai_revenue_annual
    )

    us_mean = mean_cap(s.cap_us_closed)
    open_mean = mean_cap(s.cap_open_global)
    china_mean = mean_cap(s.cap_china_sovereign)

    cyber_bio_margin = s.cyber_bio_defense - jnp.maximum(
        s.cap_us_closed[CAP_CYBER_BIO], s.cap_open_global[CAP_CYBER_BIO] * 1.05
    )

    return {
        "total_fleet": total_fleet,
        "power_shortfall": power_shortfall,
        "power_adequacy": power_adequacy,
        "required_direct_rev": required_direct_rev,
        "roi_coverage": roi_coverage,
        "hyperscaler_net_fcf": hyperscaler_net_fcf,
        "leverage_ratio": leverage_ratio,
        "us_mean": us_mean,
        "open_mean": open_mean,
        "china_mean": china_mean,
        "us_open_gap": us_mean - open_mean,
        "us_china_gap": us_mean - china_mean,
        "cyber_bio_margin": cyber_bio_margin,
    }


def step_quarter(
    s: MacroState,
    actions: jnp.ndarray,  # int32 shape (7,) — one discrete action in {0,1,2,3} per agent
    p: Params,
    key: jax.Array,
    soft_jumps: bool = False,
    micro_feedback: Tuple[jnp.ndarray, jnp.ndarray] | None = None,
) -> MacroState:
    """
    Pure-JAX quarterly transition S_t -> S_{t+1}.
    `actions`: int32[7] indices into AGENT_ACTIONS for the 7 strategic actors.
    `micro_feedback`: optional (micro_default_rate, micro_gini_labor_stress) injected in Stage 3 eval.
    """
    keys = jax.random.split(key, 10)
    d = compute_diagnostics(s, p)
    dt = DT_YEARS

    # Unpack 7 actor actions as float one-hot indicators for branchless XLA execution
    a_oh = jax.nn.one_hot(actions, NUM_ACTIONS, dtype=jnp.float32)  # shape (7, 4)
    a_us   = a_oh[0]  # 0:rsi, 1:safety, 2:inference_pivot, 3:secret_hoard
    a_fin  = a_oh[1]  # 0:supercycle, 1:fcf_balance, 2:discipline_cut, 3:credit_freeze
    a_open = a_oh[2]  # 0:open_dump, 1:hybrid_flagship, 2:edge_local, 3:vertical_agent
    a_cn   = a_oh[3]  # 0:fab_blitz, 1:open_softpower, 2:espionage, 3:taiwan_coercion
    a_gov  = a_oh[4]  # 0:deregulate, 1:export_cyber, 2:natsec_coopt, 3:licensing_treaty
    a_mid  = a_oh[5]  # 0:allied_supply, 1:gulf_bridge, 2:eu_friction, 3:hedge_neutral
    a_saf  = a_oh[6]  # 0:cyber_bio_hard, 1:interp_evals, 2:infosec_lock, 3:treaty_verif

    micro_def = s.micro_default_rate if micro_feedback is None else micro_feedback[0]
    micro_gini = s.micro_gini_labor_stress if micro_feedback is None else micro_feedback[1]

    next_quarter = s.quarter + 1
    next_year = s.year + dt

    # =========================================================================
    # 1. MACROECONOMIC & ELECTORAL CLOCK
    # =========================================================================
    macro_shock = jnp.clip(sample_student_t4(keys[0]) * 0.0055, -0.032, 0.022)
    macro_gap = jnp.clip(
        0.84 * s.macro_output_gap + macro_shock + 0.002 * (s.gdp_ai_lift_pct - 0.4) - 0.008 * micro_def,
        -0.06,
        0.04,
    )
    target_rate = jnp.clip(
        0.018 + 0.35 * macro_gap + 0.025 * jnp.maximum(0.0, s.electricity_price_idx - 1.05),
        -0.005,
        0.055,
    )
    real_rate = jnp.clip(
        s.real_interest_rate + 0.22 * (target_rate - s.real_interest_rate) + jax.random.normal(keys[1]) * 0.002,
        -0.01,
        0.065,
    )
    demographic_pull = jnp.clip(s.demographic_pull + 0.011, 0.10, 0.85)

    # US Presidential Election every 16 quarters starting Q4 2024 (2024.75, 2028.75, 2032.75, ...)
    # Uses exact integer quarter arithmetic to avoid FP32 modulo wraparound bugs!
    election_q_offset = jnp.round((next_year - 2024.75) * 4.0).astype(jnp.int32)
    is_election = (election_q_offset >= 0) & ((election_q_offset % 16) == 0) & (next_year >= 2024.5)
    voter_shift = (
        -0.85 * jnp.maximum(0.0, s.displacement_rate - 0.06)
        - 0.50 * jnp.maximum(0.0, s.electricity_price_idx - 1.15)
        - 0.30 * jnp.minimum(2.0, s.major_incidents)
        - 0.45 * jnp.maximum(0.0, micro_gini - 0.35)
        + 0.40 * jnp.maximum(0.0, s.gdp_ai_lift_pct - 0.75)
        + jax.random.normal(keys[2]) * 0.30
    )
    us_political_stance = jnp.where(
        is_election,
        jnp.clip(0.45 * s.us_political_stance + voter_shift, -1.0, 1.0),
        s.us_political_stance,
    )

    # =========================================================================
    # 2. HAWKES SELF-EXCITING CRISIS JUMPS (Financial, Cyber/Bio, Geopol)
    # =========================================================================
    base_fin_haz = 0.005 + p.credit_crunch_sensitivity * (
        0.046 * jnp.maximum(0.0, 0.72 - d["roi_coverage"])
        + 0.032 * jnp.maximum(0.0, d["leverage_ratio"] - 0.85)
        + 0.020 * jnp.maximum(0.0, real_rate - 0.028)
        + 0.025 * jnp.maximum(0.0, -macro_gap * 25.0)
        + 0.25 * micro_def
    )
    base_cyber_haz = (
        0.004
        + 0.025 * jnp.maximum(0.0, s.cap_us_closed[CAP_CYBER_BIO] - 1.6) * p.cyber_offense_asymmetry
        + 0.022 * jnp.maximum(0.0, -d["cyber_bio_margin"] + 0.15) * p.cyber_offense_asymmetry
        + 0.015 * jnp.maximum(0.0, s.cap_open_global[CAP_CYBER_BIO] - 2.0)
        - 0.015 * s.governance_bindingness
        - 0.010 * a_saf[0]
    )
    coercion_mult = 1.0 + 1.15 * a_cn[3]
    treaty_damp = jnp.where(s.treaty_strength > 0.55, 0.35, 1.0)
    base_geo_haz = (
        (p.taiwan_base_hazard * dt)
        * (0.65 + 1.25 * s.geopol_tension)
        * coercion_mult
        * treaty_damp
        * (1.0 - 0.80 * s.taiwan_ruptured)
    )

    hawkes_fin = jnp.clip(0.70 * s.hawkes_financial + 0.30 * jnp.maximum(0.002, base_fin_haz), 0.002, 0.45)
    hawkes_cyb = jnp.clip(0.72 * s.hawkes_cyber_bio + 0.28 * jnp.maximum(0.002, base_cyber_haz), 0.002, 0.40)
    hawkes_geo = jnp.clip(0.78 * s.hawkes_geopol + 0.22 * jnp.maximum(0.001, base_geo_haz), 0.001, 0.25)

    p_fin = 1.0 - jnp.exp(-hawkes_fin)
    p_cyb = 1.0 - jnp.exp(-hawkes_cyb)
    p_geo = (1.0 - jnp.exp(-hawkes_geo)) * (1.0 - s.taiwan_ruptured)

    u_jumps = jax.random.uniform(keys[3], shape=(3,), dtype=jnp.float32)
    if soft_jumps:
        # Smooth differentiable expectation for MAP/Laplace warm-start
        fin_jump = p_fin
        cyb_jump = p_cyb
        taiwan_jump = p_geo
    else:
        fin_jump = (u_jumps[0] < p_fin).astype(jnp.float32)
        cyb_jump = (u_jumps[1] < p_cyb).astype(jnp.float32)
        taiwan_jump = (u_jumps[2] < p_geo).astype(jnp.float32)

    # Cross-excitation
    hawkes_fin = jnp.clip(hawkes_fin + 0.08 * fin_jump + 0.14 * taiwan_jump, 0.002, 0.45)
    hawkes_cyb = jnp.clip(hawkes_cyb + 0.06 * cyb_jump, 0.002, 0.40)
    hawkes_geo = jnp.clip(hawkes_geo + 0.015 * cyb_jump, 0.001, 0.25)

    taiwan_ruptured = jnp.clip(s.taiwan_ruptured + taiwan_jump, 0.0, 1.0)
    # Acute Taiwan supply shock decays with ~4-quarter half-life as non-Taiwan fabs & supply chains reroute
    taiwan_shock_intensity = jnp.clip(0.84 * s.taiwan_shock_intensity + taiwan_jump, 0.0, 1.0)
    capex_bust_count = s.capex_bust_count + fin_jump
    major_incidents = s.major_incidents + cyb_jump

    # =========================================================================
    # 3. PHYSICAL INFRASTRUCTURE FIFO PIPELINES & GPU VINTAGE DEPRECIATION
    # =========================================================================
    permitting_yield = jnp.clip(
        (1.0 / p.grid_fab_lead_friction)
        * (1.0 - 0.28 * jnp.maximum(0.0, s.public_backlash - 0.50))
        * (1.0 + 0.15 * a_gov[0] - 0.08 * a_mid[2] + 0.08 * a_mid[1]),
        0.45,
        1.35,
    )
    gw_completed = s.gw_pipeline[0] * permitting_yield
    gw_energized = jnp.maximum(20.0, s.gw_energized + gw_completed)

    capex_action_mult = 1.16 * a_fin[0] + 1.00 * a_fin[1] + 0.84 * a_fin[2] + 0.58 * a_fin[3]
    new_gw_commit = jnp.clip(
        (s.capex_annual / 85.0) * capex_action_mult * (1.0 - 0.45 * fin_jump), 1.5, 24.0
    )
    gw_pipeline = jnp.concatenate([s.gw_pipeline[1:], new_gw_commit[None]])

    # Wafer capacity & 20-quarter fab FIFO queues
    nontaiwan_fab_add = (
        s.fab_nontaiwan_pipeline[0]
        * (0.95 + 0.25 * a_mid[0])
        / jnp.sqrt(p.grid_fab_lead_friction)
    )
    china_fab_add = (
        s.fab_china_pipeline[0]
        * p.china_indigenization_rate
        * (0.95 + 0.40 * a_cn[0])
        * (1.0 - 0.24 * s.export_control_strictness)
    )
    wafer_allied = s.wafer_allied_nontaiwan + nontaiwan_fab_add
    wafer_china = s.wafer_china_domestic + china_fab_add

    # Taiwan supply suffers ~82% immediate loss on rupture, then slow rerouting recovery
    wafer_tsmc_normal = s.wafer_tsmc + 0.022
    wafer_tsmc_post = jnp.clip(s.wafer_tsmc + 0.015, 0.10, 0.55)
    wafer_tsmc = (
        (1.0 - taiwan_jump) * ((1.0 - s.taiwan_ruptured) * wafer_tsmc_normal + s.taiwan_ruptured * wafer_tsmc_post)
        + taiwan_jump * (s.wafer_tsmc * 0.18)
    )

    emergency_fab = 1.0 + 0.65 * taiwan_ruptured
    new_allied_fab = jnp.clip(0.022 * capex_action_mult * emergency_fab * (1.0 + 0.25 * a_mid[0]), 0.005, 0.08)
    new_china_fab = jnp.clip(0.020 * p.china_indigenization_rate * (1.0 + 0.40 * a_cn[0]), 0.005, 0.07)
    fab_nontaiwan_pipe = jnp.concatenate([s.fab_nontaiwan_pipeline[1:], new_allied_fab[None]])
    fab_china_pipe = jnp.concatenate([s.fab_china_pipeline[1:], new_china_fab[None]])

    # Endogenous HBM memory adequacy: surges in capex/GPU demand create shortages (like 2025-2027),
    # while allied memory fabs + SRAM/stacked-memory alternatives relieve the crunch over 2-4 years.
    hbm_supply_add = 0.032 + 0.022 * a_mid[0] + 0.018 * a_open[2]
    hbm_demand_drag = 0.068 * jnp.clip(s.capex_annual / 550.0, 0.25, 2.00)
    hbm_delta = hbm_supply_add - hbm_demand_drag - 0.35 * taiwan_jump - 0.04 * a_cn[3]
    hbm_adequacy = jnp.clip(s.hbm_adequacy + hbm_delta, 0.30, 1.15)

    # GPU fleet 16-quarter vintage depreciation & physically constrained shipment
    global_wafer = wafer_tsmc + wafer_allied + 0.55 * wafer_china
    physical_ceil = jnp.minimum(global_wafer * 24.0, (gw_energized / 4.5) * hbm_adequacy)
    financial_ship = (s.capex_annual / 42.0) * capex_action_mult
    new_gpu_ship = jnp.maximum(1.0, jnp.minimum(physical_ceil, financial_ship))
    gpu_vintages = jnp.concatenate([s.gpu_vintages[1:], new_gpu_ship[None]])

    # =========================================================================
    # 4. ENDOGENOUS BALANCE SHEET, CREDIT SPREADS & ENTERPRISE REVENUE
    # =========================================================================
    target_spread = jnp.clip(
        115.0
        + 240.0 * jnp.maximum(0.0, 0.85 - d["roi_coverage"]) * p.credit_crunch_sensitivity
        + 135.0 * jnp.maximum(0.0, d["leverage_ratio"] - 0.75)
        + 260.0 * fin_jump
        + 220.0 * taiwan_jump
        + 1400.0 * jnp.maximum(0.0, -macro_gap)
        + 220.0 * micro_def,
        80.0,
        980.0,
    )
    credit_spread = jnp.clip(0.62 * s.credit_spread_bps + 0.38 * target_spread, 75.0, 1000.0)

    # Logistic S-curve capex saturation: allows realistic 2023-2026 takeoff ($165B -> $800B at ~11%/qtr)
    # while naturally decelerating under GDP & balance-sheet gravity above $1T/yr!
    early_scurve_boost = 1.0 / (1.0 + jnp.power(s.capex_annual / 950.0, 1.4))
    capex_growth = (
        (0.045 + 0.115 * early_scurve_boost) * a_fin[0]
        + (0.015 + 0.060 * early_scurve_boost) * a_fin[1]
        - 0.025 * a_fin[2]
        - 0.095 * a_fin[3]
        - 0.14 * fin_jump
        - 0.12 * taiwan_jump
        + 0.028 * a_mid[1]
        + 0.030 * jnp.clip(d["roi_coverage"] - 1.0, 0.0, 1.0)
    )
    capex_annual = jnp.clip(s.capex_annual * (1.0 + capex_growth), 120.0, 3000.0)
    peak_capex = jnp.maximum(s.peak_capex_annual, capex_annual)
    curr_dd = (peak_capex - capex_annual) / jnp.maximum(1.0, peak_capex)
    max_capex_dd = jnp.maximum(s.max_capex_drawdown, curr_dd)

    q_fcf_gap = jnp.maximum(0.0, -d["hyperscaler_net_fcf"]) * dt
    debt_repay = jnp.maximum(0.0, d["hyperscaler_net_fcf"]) * dt * 0.35 + 0.18 * fin_jump * s.ai_debt_stock
    ai_debt = jnp.clip(s.ai_debt_stock + 0.85 * q_fcf_gap - debt_repay, 20.0, 3800.0)

    circ_delta = (
        (1.0 - fin_jump) * ((0.04 * a_fin[0] - 0.04 * (1.0 - a_fin[0])) * s.circular_financing_stock)
        - 0.35 * fin_jump * s.circular_financing_stock
    )
    circular_stock = jnp.clip(s.circular_financing_stock + circ_delta, 20.0, 2800.0)

    open_deflation = 0.055 + 0.065 * a_open[0] + 0.025 * a_open[2]
    token_price = jnp.maximum(0.03, s.token_price_index * (1.0 - open_deflation))

    # Enterprise adoption S-curve: CAN stall or reverse during failed pilots, regulatory moratoria, or recessions!
    net_ent_val = (
        0.45 * s.cap_us_closed[CAP_AGENCY]
        + 0.30 * s.cap_us_closed[CAP_CODE_MATH]
        + 0.25 * s.cap_open_global[CAP_CODE_MATH]
    ) / p.enterprise_overhead_mult
    moratorium_drag = jnp.maximum(0.0, s.public_backlash - 0.65) * 0.035 + jnp.maximum(0.0, s.governance_bindingness - 0.72) * 0.025
    recession_freeze = jnp.maximum(0.0, -macro_gap - 0.015) * 0.85 + jnp.maximum(0.0, s.credit_spread_bps - 420.0) / 12000.0
    trust_boost = 1.0 + 0.10 * a_us[1] + 0.12 * a_open[3] + 0.10 * a_us[2]
    gross_adopt = (
        0.044
        * jnp.maximum(0.0, net_ent_val - 0.22)
        * (1.0 + 0.45 * demographic_pull)
        * trust_boost
        * jnp.maximum(0.15, 1.0 - 0.45 * s.public_backlash - 0.10 * a_mid[2])
        * (1.0 - s.enterprise_adoption)
    )
    pilot_churn = (0.012 * jnp.maximum(0.0, 0.32 - net_ent_val) + moratorium_drag + recession_freeze) * s.enterprise_adoption
    enterprise_adoption = jnp.clip(s.enterprise_adoption + gross_adopt - pilot_churn, 0.01, 0.92)

    # Wire token_price_index into vendor revenue via Jevons-vs-Commoditization balance:
    # Baseline cost deflation expands volume; vendor margins compress specifically when open weights close the frontier moat!
    open_substitution = jax.nn.sigmoid((0.50 - d["us_open_gap"]) * 6.0) * (0.40 + 0.60 * a_open[0])
    price_rev_factor = jnp.power(jnp.clip(token_price, 0.14, 1.5), 0.42 * p.price_erosion_elasticity * open_substitution)
    monetization_margin = 1.0 + 0.14 * a_us[2]
    phys_rev = 58.0 * jnp.power(jnp.maximum(0.0, s.cap_us_closed[CAP_PHYS_WETLAB] - 1.25), 1.40)
    target_rev = (
        1240.0 * enterprise_adoption * (0.45 + 0.22 * d["us_mean"]) * price_rev_factor * monetization_margin + phys_rev
    ) * (1.0 + 3.0 * macro_gap) * (1.0 - 0.22 * taiwan_shock_intensity)
    ai_revenue = jnp.clip(0.72 * s.ai_revenue_annual + 0.28 * jnp.maximum(15.0, target_rev), 15.0, 6500.0)
    core_fcf = jnp.clip(s.core_fcf_annual * (1.0 + 0.010 + 0.45 * macro_gap - 0.02 * taiwan_shock_intensity), 200.0, 1900.0)

    # Power demand & electricity price
    inf_growth = 0.035 + 0.11 * enterprise_adoption + 0.04 * a_us[2]
    gw_demand = jnp.clip(s.gw_demand * (1.0 + 0.52 * inf_growth) + capex_annual / 165.0, 35.0, 800.0)
    power_tight = jnp.maximum(0.0, (gw_demand - gw_energized) / jnp.maximum(10.0, gw_energized))
    elec_price = jnp.clip(0.85 * s.electricity_price_idx + 0.15 * (1.0 + 0.85 * power_tight), 0.85, 1.90)

    # =========================================================================
    # 5. TRAINING VS. INFERENCE CANNIBALIZATION & 5-AXIS JAGGED CAPABILITIES
    # =========================================================================
    total_fleet = jnp.sum(gpu_vintages)
    target_inf_share = jnp.clip(
        0.32 + 0.52 * enterprise_adoption + 0.12 * a_us[2] - 0.08 * a_us[0], 0.25, 0.90
    )
    inference_share = jnp.clip(0.75 * s.inference_share + 0.25 * target_inf_share, 0.22, 0.92)
    next_power_adeq = jnp.clip(gw_energized / jnp.maximum(1.0, gw_demand), 0.35, 1.35)

    # Exact quarter-over-quarter effective training compute comparison
    prev_net_train = jnp.maximum(0.1, d["total_fleet"] * (1.0 - s.inference_share) * d["power_adequacy"])
    curr_net_train = jnp.maximum(0.1, total_fleet * (1.0 - inference_share) * next_power_adeq)

    # Sharp logistic Architectural Paradigm Ceiling: unconstrained well below ceiling, genuine hard wall at ceiling!
    # Worlds with low paradigm_ceiling (~3.0-4.3) plateau in Normal Tech; high ceiling (~6.0-9.5) can unlock AL5 RSI & AGI!
    ceiling_brake = 0.05 + 0.95 * jax.nn.sigmoid((p.paradigm_ceiling - d["us_mean"]) * 2.2)
    effective_ceiling_brake = jnp.where(s.rsi_activated > 0.5, jnp.maximum(0.50, ceiling_brake), ceiling_brake)

    # Algorithmic efficiency slows down near architectural ceiling unless RSI unlocks new paradigms
    rd_excess = jnp.maximum(0.0, s.cap_us_closed[CAP_AI_RD] - 3.2)
    rd_mult = 1.0 + 0.42 * p.rlvr_to_rd_generalization * rd_excess * effective_ceiling_brake
    open_algo_boost = 1.0 + 0.10 * a_open[0] + 0.05 * a_open[2]
    algo_noise = 0.85 + 0.30 * jax.random.uniform(keys[4], dtype=jnp.float32)
    q_algo_mult = jnp.power(p.algo_efficiency_rate, dt * rd_mult * open_algo_boost * algo_noise * (0.35 + 0.65 * effective_ceiling_brake))
    algo_eff_cum = jnp.minimum(1e6, s.algo_efficiency_cum * q_algo_mult)

    eff_compute_growth_bits = jnp.log2(1.0 + curr_net_train * algo_eff_cum) - jnp.log2(
        1.0 + prev_net_train * s.algo_efficiency_cum
    )
    train_avail_factor = jnp.clip((1.0 - inference_share) / 0.40, 0.22, 1.35)
    scale_delta = jnp.clip(0.16 * jnp.maximum(0.0, eff_compute_growth_bits) + 0.015, 0.005, 0.45) * train_avail_factor

    lab_effort = 1.20 * a_us[0] + 0.90 * a_us[1] + 0.88 * a_us[2] + 1.14 * a_us[3]
    gov_throttle = 1.0 - 0.28 * a_gov[3] * jax.nn.sigmoid((s.governance_bindingness - 0.55) * 10.0)
    tech_noise = jnp.clip(1.0 + sample_student_t4(keys[5]) * 0.24, 0.10, 1.95)

    # RSI activation (approaching AL5 autonomous AI researcher at ai_rd >= 4.4)
    if soft_jumps:
        rsi_now = jax.nn.sigmoid((s.cap_us_closed[CAP_AI_RD] - 4.4) * 5.0)
    else:
        rsi_now = (s.cap_us_closed[CAP_AI_RD] >= 4.4).astype(jnp.float32)
    rsi_activated = jnp.maximum(s.rsi_activated, rsi_now)
    rsi_boost = 1.0 + rsi_activated * 0.36 * p.rlvr_to_rd_generalization * jnp.clip(
        s.cap_us_closed[CAP_AI_RD] - 4.0, 0.0, 2.5
    )

    base_drive = scale_delta * lab_effort * gov_throttle * tech_noise * rsi_boost * effective_ceiling_brake

    # 5 jagged axis elasticities (vectorized)
    agency_damp = jnp.where(s.cap_us_closed[CAP_AGENCY] > 3.8, 0.70, 1.0)
    rd_bridge = 0.40 + 0.95 * p.rlvr_to_rd_generalization
    rd_damp = jnp.where((s.cap_us_closed[CAP_AI_RD] > 5.5) & (rsi_activated < 0.5), 0.60, 1.0)
    phys_damp = jnp.where(s.cap_us_closed[CAP_PHYS_WETLAB] > 2.8, 0.64, 0.80) * (0.85 + 0.30 * next_power_adeq)

    axis_gains = jnp.asarray([
        1.28,
        0.96 * agency_damp,
        rd_bridge * rd_damp,
        1.04,
        0.72 * phys_damp,
    ], dtype=jnp.float32)
    axis_caps = jnp.asarray([10.0, 10.0, 10.0, 10.0, 9.0], dtype=jnp.float32)
    cap_us_closed = jnp.clip(s.cap_us_closed + base_drive * axis_gains, 0.0, axis_caps)

    overhang_delta = (
        0.04 * a_us[0] + 0.02 * a_us[1] - 0.03 * a_us[2] + 0.08 * a_us[3]
        + 0.05 * rsi_activated
        - 0.04 * s.treaty_strength
    )
    us_overhang = jnp.clip(s.us_internal_overhang + overhang_delta, 0.05, 2.2)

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

    # Open-weight & China catch-up (SYMMETRIC — zero unconditional additive China handout!)
    open_rate = (0.14 + 0.10 * a_open[0] + 0.04 * a_open[2]) * (0.75 + 0.18 * p.algo_efficiency_rate)
    china_silicon_ratio = jnp.clip(
        (wafer_china * 3.8) / jnp.maximum(0.25, wafer_tsmc + wafer_allied), 0.12, 1.10
    )
    china_rate = (
        (0.11 + 0.15 * china_silicon_ratio)
        * (1.0 + 0.14 * a_cn[1] + 0.10 * a_cn[0])
        * (1.0 - 0.22 * s.export_control_strictness)
    )

    us_public = jnp.maximum(0.0, cap_us_closed - 0.45 * us_overhang)
    open_target = us_public * (0.86 + 0.09 * a_open[0])
    cap_open = jnp.clip(
        s.cap_open_global
        + jnp.maximum(0.0, (open_target - s.cap_open_global) * open_rate)
        + 0.25 * esp_leak * jnp.maximum(0.0, cap_us_closed - s.cap_open_global),
        0.0,
        9.8,
    )

    # Symmetric China target: trails US when silicon-starved (~0.78x), reaches parity only if domestic fabs succeed (~1.00x),
    # with only a modest 1.07x relative manufacturing multiplier on physical robotics (NO free +0.045/qtr gift!)
    china_axis_mult = jnp.asarray([1.0, 1.0, 1.0, 1.0, 1.07], dtype=jnp.float32)
    china_target = cap_us_closed * (0.76 + 0.24 * china_silicon_ratio) * china_axis_mult
    cap_china = jnp.clip(
        s.cap_china_sovereign
        + jnp.maximum(0.0, (china_target - s.cap_china_sovereign) * china_rate)
        + 0.55 * esp_leak * jnp.maximum(0.0, cap_us_closed - s.cap_china_sovereign),
        0.0,
        9.8,
    )

    # =========================================================================
    # 6. SAFETY, CYBER/BIO DEFENSE, LABOR, GOVERNANCE & CATASTROPHIC TAIL
    # =========================================================================
    safety_focus = (
        (0.75 * a_us[0] + 1.32 * a_us[1] + 0.98 * a_us[2] + 0.90 * a_us[3])
        * (1.0 + 0.20 * a_saf[0] + 0.18 * a_saf[1])
        * (1.0 + 0.14 * (a_gov[2] + a_gov[3]))
    )
    cyber_bio_defense = jnp.clip(
        s.cyber_bio_defense + base_drive * 0.94 * p.safety_defense_scaling * safety_focus,
        0.0,
        10.0,
    )
    # Alignment erosion scales directly with capability velocity & overhang (fixes optimistic safety drift!)
    align_gain = 0.015 * p.safety_defense_scaling * safety_focus * (1.0 + 0.22 * a_saf[1]) + 0.022 * a_gov[3]
    align_erosion = 0.010 + 0.045 * base_drive + 0.032 * rsi_activated + 0.012 * s.us_internal_overhang + 0.085 * cyb_jump
    alignment_assurance = jnp.clip(s.alignment_assurance + align_gain - align_erosion, 0.02, 0.96)

    us_infosec = jnp.clip(
        s.us_infosec_hardening + 0.008 + 0.12 * esp_leak + 0.06 * a_gov[2] + 0.05 * a_saf[2],
        0.15,
        0.96,
    )

    # Catastrophic tail trigger (requires BOTH high dual-use/RSI capability AND eroded safety)
    cat_cond_1 = cyb_jump * jax.nn.sigmoid((cap_us_closed[CAP_CYBER_BIO] - 4.8) * 4.0) * jax.nn.sigmoid(
        (0.28 - alignment_assurance) * 16.0
    )
    cat_cond_2 = rsi_activated * jax.nn.sigmoid((cap_us_closed[CAP_AI_RD] - 6.2) * 4.0) * jax.nn.sigmoid(
        (0.22 - alignment_assurance) * 16.0
    ) * 0.18
    if soft_jumps:
        cat_trig = jnp.clip(cat_cond_1 + cat_cond_2, 0.0, 1.0)
    else:
        c1 = (cyb_jump > 0.5) & (cap_us_closed[CAP_CYBER_BIO] >= 4.8) & (alignment_assurance <= 0.28)
        c2 = (
            (rsi_activated > 0.5)
            & (cap_us_closed[CAP_AI_RD] >= 6.2)
            & (alignment_assurance <= 0.22)
            & (jax.random.uniform(keys[7], dtype=jnp.float32) < 0.18)
        )
        cat_trig = (c1 | c2).astype(jnp.float32)
    catastrophic_failure = jnp.clip(s.catastrophic_failure + cat_trig, 0.0, 1.0)

    # Labor displacement with realistic dynamic re-absorption (prevents artificial saturation at 55%!)
    disp_delta = (
        0.024
        * jnp.maximum(0.0, enterprise_adoption - 0.03)
        * (0.70 + 0.28 * s.cap_us_closed[CAP_AGENCY])
        * (1.0 - 0.30 * demographic_pull)
    )
    reabsorb = 0.042 * (1.0 + 0.35 * jnp.maximum(0.0, s.gdp_ai_lift_pct)) * s.displacement_rate
    displacement_rate = jnp.clip(s.displacement_rate + disp_delta - reabsorb, 0.0, 0.45)

    # GDP lift includes real deflationary demand drag & credit-crunch recession penalty!
    target_gdp_lift = (
        0.15
        + 2.20 * enterprise_adoption * (0.40 + 0.14 * d["us_mean"])
        + 0.38 * jnp.maximum(0.0, cap_us_closed[CAP_PHYS_WETLAB] - 1.5)
        - 3.20 * jnp.maximum(0.0, displacement_rate - 0.10)
        - 1.05 * fin_jump
        - 1.65 * taiwan_shock_intensity
        - 1.40 * micro_def
        - 0.60 * jnp.maximum(0.0, s.public_backlash - 0.65)
    )
    gdp_lift = jnp.clip(0.75 * s.gdp_ai_lift_pct + 0.25 * target_gdp_lift, -3.0, 6.0)

    backlash_target = jnp.clip(
        0.12
        + 2.10 * displacement_rate
        + 0.70 * jnp.maximum(0.0, elec_price - 1.05)
        + 0.14 * jnp.minimum(3.0, major_incidents)
        + 0.45 * jnp.maximum(0.0, micro_gini - 0.26)
        - 0.14 * jnp.maximum(0.0, gdp_lift - 0.8),
        0.05,
        1.15,
    )
    public_backlash = jnp.clip(0.80 * s.public_backlash + 0.20 * backlash_target, 0.05, 1.15)

    # Mean-reverting Governance & Geopolitical Tension (prevents artificial saturation at 1.0/1.5!)
    gov_target = jnp.clip(
        0.30
        - 0.26 * us_political_stance
        + 0.32 * public_backlash
        + 0.14 * jnp.minimum(3.0, major_incidents)
        + 0.18 * a_gov[2]
        + 0.26 * a_gov[3]
        - 0.20 * a_gov[0],
        0.05,
        0.96,
    )
    governance_bindingness = jnp.clip(0.84 * s.governance_bindingness + 0.16 * gov_target, 0.05, 0.96)

    exp_delta = -0.020 * a_gov[0] + 0.030 * a_gov[1] + 0.055 * a_gov[2] + 0.010 * a_gov[3]
    export_strict = jnp.clip(s.export_control_strictness + exp_delta, 0.10, 1.0)

    treaty_prob = (
        (0.16 * a_gov[3] + 0.08 * a_saf[3])
        * (1.0 + 0.85 * jnp.minimum(2.0, major_incidents))
        * (1.0 - 0.75 * taiwan_ruptured)
        * (1.0 - 0.40 * jnp.maximum(0.0, s.geopol_tension - 0.70))
    )
    if soft_jumps:
        treaty_step = jnp.clip(treaty_prob, 0.0, 1.0) * 0.20
    else:
        treaty_step = (jax.random.uniform(keys[8], dtype=jnp.float32) < jnp.clip(treaty_prob, 0.0, 1.0)).astype(
            jnp.float32
        ) * 0.20
    treaty_strength = jnp.clip(0.985 * s.treaty_strength + treaty_step, 0.0, 1.0)

    geo_target = jnp.clip(
        0.34
        + 0.30 * export_strict
        + 0.35 * a_cn[3]
        + 0.20 * a_gov[2]
        + 0.35 * taiwan_shock_intensity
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
        token_price_index=token_price,
        core_fcf_annual=core_fcf,
        ai_debt_stock=ai_debt,
        circular_financing_stock=circular_stock,
        credit_spread_bps=credit_spread,
        enterprise_adoption=enterprise_adoption,
        displacement_rate=displacement_rate,
        electricity_price_idx=elec_price,
        gdp_ai_lift_pct=gdp_lift,
        cap_us_closed=cap_us_closed,
        cap_open_global=cap_open,
        cap_china_sovereign=cap_china,
        us_internal_overhang=us_overhang,
        us_infosec_hardening=us_infosec,
        cyber_bio_defense=cyber_bio_defense,
        alignment_assurance=alignment_assurance,
        geopol_tension=geopol_tension,
        export_control_strictness=export_strict,
        governance_bindingness=governance_bindingness,
        treaty_strength=treaty_strength,
        public_backlash=public_backlash,
        us_political_stance=us_political_stance,
        real_interest_rate=real_rate,
        macro_output_gap=macro_gap,
        demographic_pull=demographic_pull,
        hawkes_financial=hawkes_fin,
        hawkes_cyber_bio=hawkes_cyb,
        hawkes_geopol=hawkes_geo,
        taiwan_ruptured=taiwan_ruptured,
        taiwan_shock_intensity=taiwan_shock_intensity,
        capex_bust_count=capex_bust_count,
        peak_capex_annual=peak_capex,
        max_capex_drawdown=max_capex_dd,
        major_incidents=major_incidents,
        espionage_leaks=espionage_leaks,
        rsi_activated=rsi_activated,
        catastrophic_failure=catastrophic_failure,
        micro_default_rate=micro_def,
        micro_gini_labor_stress=micro_gini,
    )


# =============================================================================
# BOUNDED-OBSERVABILITY SECTORAL OBSERVATIONS & REWARDS FOR MARL SELF-PLAY
# =============================================================================

OBS_DIM: int = 24


def build_agent_observations(s: MacroState, p: Params, key: jax.Array) -> jnp.ndarray:
    """
    Construct shape (7, 24) sectoral observation matrix with realistic bounded observability!
    - Public/global features are shared across all actors.
    - Private features (e.g., `us_internal_overhang`, `us_infosec_hardening`) are masked/noisy
      for foreign actors (`china_state_stack`, `open_disruptors`, `middle_powers`)!
    """
    d = compute_diagnostics(s, p)
    noise = jax.random.normal(key, shape=(NUM_AGENTS, 4), dtype=jnp.float32) * 0.15

    # Normalized public state summary (20 dims)
    pub = jnp.asarray([
        (s.year - 2026.0) / 10.0,
        s.gw_energized / 200.0,
        d["power_shortfall"] / 50.0,
        s.hbm_adequacy,
        s.inference_share,
        s.capex_annual / 1000.0,
        s.ai_revenue_annual / 1000.0,
        jnp.clip(d["roi_coverage"], 0.0, 2.5) / 2.0,
        jnp.clip(d["leverage_ratio"], 0.0, 3.0) / 2.0,
        s.credit_spread_bps / 500.0,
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
    ], dtype=jnp.float32)

    pub_tiled = jnp.broadcast_to(pub[None, :], (NUM_AGENTS, 20))

    # 4 agent-specific private/sectoral channels
    priv_raw = jnp.asarray([
        s.us_internal_overhang / 2.0,
        s.alignment_assurance,
        s.us_infosec_hardening,
        s.us_political_stance,
    ], dtype=jnp.float32)

    # Visibility mask (1.0 = exact access, 0.25 = noisy intelligence estimate, 0.0 = blind)
    vis_mask = jnp.asarray([
        [1.0, 1.0, 1.0, 0.8],  # us_closed_labs: sees own overhang, alignment, infosec
        [0.2, 0.3, 0.2, 0.8],  # hyperscaler_finance: sees politics, noisy tech overhang
        [0.1, 0.3, 0.0, 0.6],  # open_disruptors: blind to internal US infosec
        [0.25, 0.2, 0.1, 0.6], # china_state_stack: noisy intel on US overhang
        [0.8, 0.7, 0.8, 1.0],  # us_regulators: strong domestic visibility
        [0.15, 0.3, 0.1, 0.6], # middle_powers: public + noisy intel
        [0.7, 1.0, 0.9, 0.7],  # safety_defenders: sees alignment/infosec/cyber defense
    ], dtype=jnp.float32)

    priv_obs = vis_mask * priv_raw[None, :] + (1.0 - vis_mask) * noise
    return jnp.concatenate([pub_tiled, priv_obs], axis=-1)  # (7, 24)


def compute_agent_rewards(
    prev_s: MacroState,
    next_s: MacroState,
    actions: jnp.ndarray,
    p: Params,
    archetype_w: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """
    Quarterly institutional reward vector shape (7,) for the 7 bounded-rationality MARL actors.
    `archetype_w`: shape (5,) relative trade-off multipliers [race_w, safety_w, fomo_w, hawk_w, populist_w]
    enabling genuine equilibrium multiplicity across MARL population seeds (NOT invariant scalar scaling!).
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

    # 0. US Closed Labs: genuine 4-way trade-off between racing, hoarding, monetizing, and safety gating!
    monetize_bonus = ((actions[0] == 2).astype(jnp.float32)) * (0.28 * jnp.maximum(0.0, 1.15 - d["roi_coverage"]))
    r_us = (
        0.42 * w_race * d["us_china_gap"]
        + 0.32 * w_race * d["us_open_gap"]
        + 0.45 * (next_s.ai_revenue_annual - prev_s.ai_revenue_annual) / 80.0
        + 0.25 * w_race * (d["us_mean"] - mean_cap(prev_s.cap_us_closed))
        + 0.30 * w_safe * next_s.alignment_assurance
        + monetize_bonus
        - 0.65 * new_bust
        - 0.85 * w_safe * new_inc
        - 5.0 * new_cat
    )

    # 1. Hyperscaler Finance & Credit Markets: FOMO platform capture vs solvency/credit discipline
    unnecessary_freeze = ((actions[1] == 3).astype(jnp.float32)) * jax.nn.sigmoid((280.0 - next_s.credit_spread_bps) / 40.0)
    r_fin = (
        0.65 * (2.0 - w_fomo) * jnp.clip(d["roi_coverage"] - 0.80, -0.9, 1.2)
        + 0.50 * w_fomo * jnp.log1p(next_s.ai_revenue_annual / 220.0)
        + 0.40 * w_fomo * (next_s.ai_revenue_annual - prev_s.ai_revenue_annual) / 70.0
        + 0.22 * (2.0 - w_fomo) * jnp.clip(d["hyperscaler_net_fcf"] / 450.0, -1.2, 1.0)
        - 0.30 * w_fomo * jnp.minimum(1.5, d["power_shortfall"] / 35.0)
        - 0.50 * unnecessary_freeze
        - 0.55 * jnp.maximum(0.0, next_s.credit_spread_bps - 250.0) / 220.0
        - 1.30 * new_bust
        - 1.50 * new_taiwan
        - 4.0 * new_cat
    )

    # 2. Open-Weight Disruptors: Close gap + monetization/edge vs pure dumping when governance tightens
    r_open = (
        0.55 * (d["open_mean"] - mean_cap(prev_s.cap_open_global))
        - 0.45 * jnp.maximum(0.0, d["us_open_gap"])
        + 0.45 * next_s.enterprise_adoption
        + 0.25 * ((actions[2] == 1).astype(jnp.float32)) * next_s.governance_bindingness
        - 0.45 * jnp.maximum(0.0, next_s.governance_bindingness - 0.62)
        - 3.0 * new_cat
    )

    # 3. China State + Tech Stack: Narrow gap + domestic sovereignty vs geopolitical hawkishness/war cost
    r_cn = (
        0.65 * (d["china_mean"] - mean_cap(prev_s.cap_china_sovereign))
        - 0.60 * w_hawk * jnp.maximum(0.0, d["us_china_gap"])
        + 0.50 * next_s.wafer_china_domestic
        - (1.45 / w_hawk) * new_taiwan
        - 0.40 * jnp.maximum(0.0, next_s.geopol_tension - 1.05)
        - 4.0 * new_cat
    )

    # 4. US Regulators: GDP + tech lead vs populist backlash/safety (modulated by w_pop & w_hawk)
    r_gov = (
        0.45 * (2.0 - w_pop) * next_s.gdp_ai_lift_pct * 0.25
        + 0.45 * w_hawk * jnp.clip(d["us_china_gap"], -1.0, 1.5)
        - 0.75 * w_pop * next_s.public_backlash
        - 0.95 * w_safe * new_inc
        - 1.80 * new_taiwan
        - 6.0 * new_cat
    )

    # 5. Middle Powers (Taiwan/ASML/Korea/Gulf/EU): Stable supply-chain rents + GDP lift - Taiwan rupture
    r_mid = (
        0.45 * next_s.gdp_ai_lift_pct * 0.25
        + 0.35 * (next_s.wafer_allied_nontaiwan + next_s.hbm_adequacy * 0.5)
        - 0.40 * next_s.geopol_tension
        - 2.80 * new_taiwan
        - 0.75 * new_bust
        - 4.0 * new_cat
    )

    # 6. Safety & Cyber Defenders: Alignment assurance + cyber/bio margin + treaties - incidents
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
    """
    Bounded-rationality QRE heuristic policy (returns int32[7] actions).
    Used during Stage 1 historical calibration (2022-2026) before MARL training and as a baseline reference.
    """
    d = compute_diagnostics(s, p)
    keys = jax.random.split(key, NUM_AGENTS)

    u0 = jnp.asarray([
        0.55 + 0.80 * jnp.maximum(0.0, 0.45 - d["us_china_gap"]) - 0.50 * s.governance_bindingness,
        0.20 + 0.85 * jnp.maximum(0.0, 0.55 - s.alignment_assurance) + 0.50 * jnp.minimum(2.0, s.major_incidents),
        0.30 + 1.10 * jnp.maximum(0.0, 0.78 - d["roi_coverage"]) + 0.40 * s.enterprise_adoption,
        -0.10 + 0.75 * s.rsi_activated + 0.55 * jnp.maximum(0.0, s.geopol_tension - 0.55),
    ], dtype=jnp.float32) * 2.2

    # Platform-shift FOMO: while core Big Tech FCF comfortably covers capex (e.g. 2023-2025),
    # hyperscalers invest aggressively ahead of direct AI ROI; credit discipline bites once FCF turns negative & leverage rises!
    fcf_buffer_ok = jax.nn.sigmoid((d["hyperscaler_net_fcf"] + 80.0) / 100.0)
    u1 = jnp.asarray([
        0.65 + 1.15 * fcf_buffer_ok + 1.05 * jnp.maximum(0.0, d["roi_coverage"] - 0.65) + 0.55 * s.rsi_activated - 1.15 * jnp.maximum(0.0, s.credit_spread_bps - 250.0) / 220.0,
        0.45 + 0.50 * jnp.clip(d["roi_coverage"], 0.0, 1.2),
        0.10 + 0.95 * (1.0 - fcf_buffer_ok) * jnp.maximum(0.0, 0.78 - d["roi_coverage"]) + 0.55 * jnp.maximum(0.0, d["leverage_ratio"] - 0.80),
        -0.85 + 1.45 * (1.0 - fcf_buffer_ok) * jnp.maximum(0.0, 0.60 - d["roi_coverage"]) * p.credit_crunch_sensitivity + 1.35 * jnp.maximum(0.0, s.credit_spread_bps - 310.0) / 200.0 + 0.85 * s.taiwan_ruptured,
    ], dtype=jnp.float32) * 2.3

    u2 = jnp.asarray([
        0.60 + 0.75 * jnp.maximum(0.0, d["us_open_gap"]) + 0.45 * jnp.maximum(0.0, 1.0 - d["power_adequacy"]),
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

    logits = jnp.stack([u0, u1, u2, u3, u4, u5, u6], axis=0)  # (7, 4)
    return jax.vmap(jax.random.categorical)(keys, logits).astype(jnp.int32)
