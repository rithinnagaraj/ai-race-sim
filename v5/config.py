"""
v5 GPU-Accelerated World Model Configuration (Target: NVIDIA L4 24 GB VRAM, JAX/CUDA 12).
Post-Red-Team v5.1:
- Standardized `EVAL_ACTION_TEMP = 1.0` across all stages (zero train/eval temperature mismatch).
- Added `max_credit_spread_bps` & `max_refinancing_cliff` to `MacroState` (68 fields) for path-max
  Au & Beck `systemic_credit_collapse` detection.
- Aligned `initial_state_2022_q4()` `gw_pipeline` & `core_fcf_annual` and `initial_state_2026_q4()`
  `micro_gini_labor_stress = 0.16` (eliminating Q0->Q1 micro-contagion discontinuity).
"""

from __future__ import annotations
from typing import NamedTuple, Dict, Tuple, Any
import jax.numpy as jnp

DT_YEARS: float = 0.25          # Quarterly resolution
EVAL_ACTION_TEMP: float = 1.0   # Unified action temperature across MARL, Eval, MCTS, Tails, Sobol, CF

# =============================================================================
# 1. STRUCTURAL PARAMETER PYTREE (14 PARAMS = 6 SMC-IDENTIFIABLE + 8 EXTERNAL)
# =============================================================================

SMC_PARAM_NAMES: Tuple[str, ...] = (
    "algo_efficiency_rate",          # 0: Annual algorithmic efficiency multiplier
    "enterprise_overhead_mult",      # 1: Full enterprise integration cost / token cost ratio
    "grid_fab_lead_friction",        # 2: Grid permitting & fab construction delay factor
    "price_erosion_elasticity",      # 3: Open-weight token deflation -> vendor revenue erosion
    "china_indigenization_rate",     # 4: Domestic Chinese silicon/packaging ramp speed
    "labor_displacement_elasticity", # 5: Task-exposure -> net workforce displacement elasticity
)

EXTERNAL_PARAM_NAMES: Tuple[str, ...] = (
    "rlvr_to_rd_generalization",     # 6: Verifiable RLVR -> autonomous AI R&D taste
    "paradigm_ceiling",              # 7: Latent Transformer/RLVR architectural ceiling before wall
    "paradigm_jump_hazard",          # 8: Annual hazard of discrete post-Transformer algorithmic jump
    "credit_crunch_sensitivity",     # 9: Credit-spread & rollover-cliff sensitivity to ROI stress
    "taiwan_base_hazard",            # 10: Annual baseline Taiwan kinetic/blockade rupture hazard
    "espionage_leak_rate",           # 11: Annual baseline frontier weight exfiltration hazard
    "cyber_offense_asymmetry",       # 12: Cyber/bio offense-vs-defense scaling asymmetry
    "safety_defense_scaling",        # 13: Effectiveness of AI-assisted safety & alignment defense
)

PARAM_NAMES: Tuple[str, ...] = SMC_PARAM_NAMES + EXTERNAL_PARAM_NAMES
NUM_SMC_PARAMS: int = len(SMC_PARAM_NAMES)
NUM_EXTERNAL_PARAMS: int = len(EXTERNAL_PARAM_NAMES)
NUM_PARAMS: int = len(PARAM_NAMES)

# Default Empirical Baseline prior specs: (low, high, prior_mean, prior_std)
PARAM_PRIOR_SPEC: Dict[str, Tuple[float, float, float, float]] = {
    # --- 6 SMC-Identifiable Historical Parameters ---
    "algo_efficiency_rate":          (1.35, 3.30, 2.15, 0.40),
    "enterprise_overhead_mult":      (1.50, 4.40, 2.75, 0.55),
    "grid_fab_lead_friction":        (0.65, 1.65, 1.05, 0.22),
    "price_erosion_elasticity":      (0.12, 0.72, 0.38, 0.15),
    "china_indigenization_rate":     (0.50, 1.65, 1.02, 0.25),
    "labor_displacement_elasticity": (0.45, 2.20, 1.05, 0.32),
    # --- 8 Externally Anchored Future / Regime Parameters ---
    "rlvr_to_rd_generalization":     (0.15, 0.92, 0.48, 0.19),
    "paradigm_ceiling":              (2.90, 9.50, 5.40, 1.85),
    "paradigm_jump_hazard":          (0.005, 0.22, 0.045, 0.035),
    "credit_crunch_sensitivity":     (0.55, 1.80, 1.05, 0.26),
    "taiwan_base_hazard":            (0.005, 0.055, 0.020, 0.009),
    "espionage_leak_rate":           (0.025, 0.220, 0.085, 0.038),
    "cyber_offense_asymmetry":       (0.75, 1.60, 1.10, 0.19),
    "safety_defense_scaling":        (0.45, 1.55, 0.96, 0.24),
}

PARAM_PROVENANCE: Dict[str, Dict[str, str]] = {
    "algo_efficiency_rate": {
        "tag": "SMC Calibrated",
        "source": "Epoch AI algorithmic progress series (2022-2026) + Stage 1 quarterly SMC",
    },
    "enterprise_overhead_mult": {
        "tag": "SMC Calibrated",
        "source": "EY/BCG 2025-2026 enterprise AI TCO studies + Stage 1 quarterly revenue SMC",
    },
    "grid_fab_lead_friction": {
        "tag": "SMC Calibrated",
        "source": "IEA/FERC datacenter interconnection queues (2023-2026) + Stage 1 GW SMC",
    },
    "price_erosion_elasticity": {
        "tag": "SMC Calibrated",
        "source": "API token deflation curve (2023-2026) + Stage 1 revenue/open-gap SMC",
    },
    "china_indigenization_rate": {
        "tag": "SMC Calibrated",
        "source": "SMIC/Huawei Ascend & open-weight lag series (2023-2026) + Stage 1 SMC",
    },
    "labor_displacement_elasticity": {
        "tag": "SMC Calibrated",
        "source": "Entry-level SWE/white-collar hiring & BLS task-exposure data (2023-2026) + SMC",
    },
    "rlvr_to_rd_generalization": {
        "tag": "Stylized Assumption",
        "source": "Anchored to Epoch GATE / METR task-horizon extrapolation; varied in Worldview Presets",
    },
    "paradigm_ceiling": {
        "tag": "Stylized Assumption",
        "source": "Epoch AI compute/data-wall prior range [2.9, 9.5]; varied across Worldview Presets",
    },
    "paradigm_jump_hazard": {
        "tag": "Stylized Assumption",
        "source": "Discrete post-Transformer algorithmic jump prior (4.5%/yr baseline); varied in Presets",
    },
    "credit_crunch_sensitivity": {
        "tag": "Empirical Data + Source Citation",
        "source": "Van Nieuwerburgh & Su (NBER 2026) & 2026 neocloud debt-rollover credit analyses",
    },
    "taiwan_base_hazard": {
        "tag": "Empirical Data + Source Citation",
        "source": "Metaculus/Polymarket multi-year Taiwan blockade/invasion odds (~2%/yr baseline)",
    },
    "espionage_leak_rate": {
        "tag": "Empirical Data + Source Citation",
        "source": "RAND (2024-2025) frontier model weight security & state exfiltration assessments",
    },
    "cyber_offense_asymmetry": {
        "tag": "Stylized Assumption",
        "source": "AISI / DARPA AIxCC cyber-offense vs defense scaling benchmarks",
    },
    "safety_defense_scaling": {
        "tag": "Stylized Assumption",
        "source": "Scalable oversight & mechanistic interpretability progress estimates",
    },
}

# =============================================================================
# 2. WORLDVIEW PRIOR PRESETS (1 EMPIRICAL BASELINE + 4 CONTRASTING WORLDVIEWS)
# =============================================================================

WORLDVIEW_NAMES: Tuple[str, ...] = (
    "empirical_baseline",
    "scaling_maximalist",
    "normal_tech_skeptic",
    "fast_takeoff",
    "geopolitical_decoupling",
)

WORLDVIEW_PRESETS: Dict[str, Dict[str, Any]] = {
    "empirical_baseline": {
        "label": "Empirical Baseline (Late-2026 Anchored)",
        "description": "Default external empirical & market-anchored priors paired with Stage 1 SMC posterior.",
        "overrides": {},
    },
    "scaling_maximalist": {
        "label": "Scaling Maximalist",
        "description": "High architectural ceiling, strong RLVR->R&D transfer, elevated algorithmic paradigm-jump hazard.",
        "overrides": {
            "paradigm_ceiling":          (7.60, 1.25),
            "rlvr_to_rd_generalization": (0.68, 0.14),
            "paradigm_jump_hazard":      (0.110, 0.045),
            "algo_efficiency_rate":      (2.50, 0.35),
        },
    },
    "normal_tech_skeptic": {
        "label": "Normal Tech / Skeptic",
        "description": "Tight Transformer ceiling, high enterprise integration overhead, rare paradigm jumps, slower R&D feedback.",
        "overrides": {
            "paradigm_ceiling":          (3.65, 0.65),
            "rlvr_to_rd_generalization": (0.28, 0.10),
            "paradigm_jump_hazard":      (0.015, 0.010),
            "enterprise_overhead_mult":  (3.35, 0.45),
        },
    },
    "fast_takeoff": {
        "label": "Fast Takeoff / Alignment Stress",
        "description": "Strong recursive AI R&D compounding, frequent paradigm jumps, lagging safety defense scaling.",
        "overrides": {
            "paradigm_ceiling":          (8.10, 1.15),
            "rlvr_to_rd_generalization": (0.76, 0.11),
            "paradigm_jump_hazard":      (0.130, 0.045),
            "safety_defense_scaling":    (0.68, 0.16),
            "cyber_offense_asymmetry":   (1.30, 0.15),
        },
    },
    "geopolitical_decoupling": {
        "label": "Geopolitical Decoupling Hawk",
        "description": "Elevated Taiwan kinetic/blockade risk, rapid Chinese fab indigenization, high weight espionage.",
        "overrides": {
            "taiwan_base_hazard":        (0.036, 0.010),
            "china_indigenization_rate": (1.32, 0.20),
            "espionage_leak_rate":       (0.140, 0.038),
            "grid_fab_lead_friction":    (1.22, 0.20),
        },
    },
}


class Params(NamedTuple):
    algo_efficiency_rate: jnp.ndarray
    enterprise_overhead_mult: jnp.ndarray
    grid_fab_lead_friction: jnp.ndarray
    price_erosion_elasticity: jnp.ndarray
    china_indigenization_rate: jnp.ndarray
    labor_displacement_elasticity: jnp.ndarray
    rlvr_to_rd_generalization: jnp.ndarray
    paradigm_ceiling: jnp.ndarray
    paradigm_jump_hazard: jnp.ndarray
    credit_crunch_sensitivity: jnp.ndarray
    taiwan_base_hazard: jnp.ndarray
    espionage_leak_rate: jnp.ndarray
    cyber_offense_asymmetry: jnp.ndarray
    safety_defense_scaling: jnp.ndarray


def worldview_prior_arrays(
    worldview: str = "empirical_baseline",
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    if worldview not in WORLDVIEW_PRESETS:
        raise ValueError(f"Unknown worldview '{worldview}'. Valid: {WORLDVIEW_NAMES}")
    ov = WORLDVIEW_PRESETS[worldview]["overrides"]
    lows, highs, means, stds = [], [], [], []
    for k in PARAM_NAMES:
        lo, hi, mu, sd = PARAM_PRIOR_SPEC[k]
        if k in ov:
            mu, sd = ov[k]
        lows.append(lo)
        highs.append(hi)
        means.append(mu)
        stds.append(sd)
    return (
        jnp.asarray(lows, dtype=jnp.float32),
        jnp.asarray(highs, dtype=jnp.float32),
        jnp.asarray(means, dtype=jnp.float32),
        jnp.asarray(stds, dtype=jnp.float32),
    )


def prior_bounds_arrays() -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    return worldview_prior_arrays("empirical_baseline")


def smc_prior_bounds_arrays() -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    lows, highs, means, stds = prior_bounds_arrays()
    return (
        lows[:NUM_SMC_PARAMS],
        highs[:NUM_SMC_PARAMS],
        means[:NUM_SMC_PARAMS],
        stds[:NUM_SMC_PARAMS],
    )


def baseline_params(worldview: str = "empirical_baseline") -> Params:
    _, _, means, _ = worldview_prior_arrays(worldview)
    return params_from_vector(means)


def params_from_vector(vec: jnp.ndarray) -> Params:
    return Params(*[vec[..., i] for i in range(NUM_PARAMS)])


def params_to_vector(p: Params) -> jnp.ndarray:
    return jnp.stack(list(p), axis=-1)


# =============================================================================
# 3. STRATEGIC ACTORS (7 BOUNDED-RATIONALITY MARL AGENTS)
# =============================================================================

AGENT_NAMES: Tuple[str, ...] = (
    "us_closed_labs",
    "hyperscaler_finance",
    "open_disruptors",
    "china_state_stack",
    "us_regulators",
    "middle_powers",
    "safety_defenders",
)

AGENT_ACTIONS: Dict[str, Tuple[str, str, str, str]] = {
    "us_closed_labs": (
        "aggressive_rsi_scale",
        "safety_gated_scale",
        "inference_monetization_pivot",
        "secret_internal_hoard",
    ),
    "hyperscaler_finance": (
        "supercycle_leverage",
        "measured_fcf_balance",
        "capex_discipline_cut",
        "credit_freeze_deleveraging",
    ),
    "open_disruptors": (
        "efficiency_open_dump",
        "hybrid_closed_flagship",
        "edge_local_optimize",
        "vertical_agent_focus",
    ),
    "china_state_stack": (
        "domestic_fab_blitz",
        "open_weight_softpower",
        "espionage_and_arbitrage",
        "rare_earth_or_taiwan_coercion",
    ),
    "us_regulators": (
        "deregulate_accelerate",
        "targeted_export_cyber_rules",
        "national_security_cooption",
        "binding_licensing_and_treaty",
    ),
    "middle_powers": (
        "allied_supply_expansion",
        "gulf_sovereign_capital_bridge",
        "eu_regulatory_friction",
        "hedge_neutrality",
    ),
    "safety_defenders": (
        "cyber_bio_hardening",
        "interpretability_evals",
        "infosec_weight_lockdown",
        "multilateral_verification",
    ),
}

NUM_AGENTS: int = len(AGENT_NAMES)
NUM_ACTIONS: int = 4

# =============================================================================
# 4. POLICY INTERVENTION CONFIG FOR EQUILIBRIUM do()-CALCULUS COUNTERFACTUALS
# =============================================================================


class PolicyIntervention(NamedTuple):
    export_control_floor: jnp.ndarray
    allied_fab_subsidy_boost: jnp.ndarray
    compute_licensing_cap: jnp.ndarray
    safety_eval_gate_level: jnp.ndarray


def no_intervention() -> PolicyIntervention:
    z = jnp.asarray(0.0, dtype=jnp.float32)
    return PolicyIntervention(
        export_control_floor=z,
        allied_fab_subsidy_boost=z,
        compute_licensing_cap=z,
        safety_eval_gate_level=z,
    )


DO_INTERVENTIONS: Dict[str, Dict[str, Any]] = {
    "do_strict_export_controls": {
        "label": "do(Strict Export Controls)",
        "description": "Enforce watertight multilateral EUV/HBM/cloud-diversion controls (floor=0.92).",
        "policy": PolicyIntervention(
            export_control_floor=jnp.asarray(0.92, dtype=jnp.float32),
            allied_fab_subsidy_boost=jnp.asarray(0.0, dtype=jnp.float32),
            compute_licensing_cap=jnp.asarray(0.0, dtype=jnp.float32),
            safety_eval_gate_level=jnp.asarray(0.0, dtype=jnp.float32),
        ),
    },
    "do_allied_fab_subsidy": {
        "label": "do(Allied Fab & Grid Subsidy)",
        "description": "CHIPS-2 + allied HBM/packaging & BTM energy permitting surge (+0.65 buildout boost).",
        "policy": PolicyIntervention(
            export_control_floor=jnp.asarray(0.0, dtype=jnp.float32),
            allied_fab_subsidy_boost=jnp.asarray(0.65, dtype=jnp.float32),
            compute_licensing_cap=jnp.asarray(0.0, dtype=jnp.float32),
            safety_eval_gate_level=jnp.asarray(0.0, dtype=jnp.float32),
        ),
    },
    "do_compute_licensing_cap": {
        "label": "do(Compute Licensing Cap)",
        "description": "Statutory frontier training-run licensing & FLOP cap (strength=0.75).",
        "policy": PolicyIntervention(
            export_control_floor=jnp.asarray(0.0, dtype=jnp.float32),
            allied_fab_subsidy_boost=jnp.asarray(0.0, dtype=jnp.float32),
            compute_licensing_cap=jnp.asarray(0.75, dtype=jnp.float32),
            safety_eval_gate_level=jnp.asarray(0.0, dtype=jnp.float32),
        ),
    },
    "do_mandatory_safety_eval_gate": {
        "label": "do(Mandatory Safety Eval Gate)",
        "description": "Binding third-party alignment/cyber/bio pre-deployment eval gate (strength=0.80).",
        "policy": PolicyIntervention(
            export_control_floor=jnp.asarray(0.0, dtype=jnp.float32),
            allied_fab_subsidy_boost=jnp.asarray(0.0, dtype=jnp.float32),
            compute_licensing_cap=jnp.asarray(0.0, dtype=jnp.float32),
            safety_eval_gate_level=jnp.asarray(0.80, dtype=jnp.float32),
        ),
    },
}

# =============================================================================
# 5. STOCK-FLOW CONSISTENT MACRO STATE PYTREE (v5.1, 68 FIELDS)
# =============================================================================

CAP_CODE_MATH = 0
CAP_AGENCY = 1
CAP_AI_RD = 2
CAP_CYBER_BIO = 3
CAP_PHYS_WETLAB = 4
CAP_AXIS_NAMES: Tuple[str, ...] = (
    "code_math",
    "long_horizon_agency",
    "ai_rd",
    "cyber_bio",
    "physical_wetlab",
)


class MacroState(NamedTuple):
    quarter: jnp.ndarray
    year: jnp.ndarray

    # Physical infrastructure stocks & fixed-length FIFO queues
    gw_energized: jnp.ndarray
    gw_demand: jnp.ndarray
    gw_pipeline: jnp.ndarray
    grid_regime_state: jnp.ndarray
    wafer_tsmc: jnp.ndarray
    wafer_allied_nontaiwan: jnp.ndarray
    wafer_china_domestic: jnp.ndarray
    fab_nontaiwan_pipeline: jnp.ndarray
    fab_china_pipeline: jnp.ndarray
    hbm_adequacy: jnp.ndarray
    gpu_vintages: jnp.ndarray
    algo_efficiency_cum: jnp.ndarray
    inference_share: jnp.ndarray

    # Financial & economic balance sheet
    capex_annual: jnp.ndarray
    ai_revenue_annual: jnp.ndarray
    token_price_index: jnp.ndarray
    core_fcf_annual: jnp.ndarray
    ai_debt_stock: jnp.ndarray
    circular_financing_stock: jnp.ndarray
    credit_spread_bps: jnp.ndarray
    refinancing_cliff_stress: jnp.ndarray
    max_credit_spread_bps: jnp.ndarray     # Path-max spread for Au & Beck systemic_credit_collapse
    max_refinancing_cliff: jnp.ndarray     # Path-max rollover cliff for Au & Beck systemic_credit_collapse
    enterprise_adoption: jnp.ndarray
    displacement_rate: jnp.ndarray
    electricity_price_idx: jnp.ndarray
    gdp_ai_lift_pct: jnp.ndarray
    china_gdp_shock_pct: jnp.ndarray
    gdp_energy_drag_pct: jnp.ndarray
    gdp_taiwan_drag_pct: jnp.ndarray

    # 5-axis jagged capability vectors
    cap_us_closed: jnp.ndarray
    cap_open_global: jnp.ndarray
    cap_china_sovereign: jnp.ndarray
    us_internal_overhang: jnp.ndarray
    us_infosec_hardening: jnp.ndarray
    cyber_bio_defense: jnp.ndarray
    alignment_assurance: jnp.ndarray
    paradigm_jumps: jnp.ndarray
    org_embodiment_readiness: jnp.ndarray

    # Geopolitics, governance & lightweight endogenous macro block
    geopol_tension: jnp.ndarray
    export_control_strictness: jnp.ndarray
    governance_bindingness: jnp.ndarray
    treaty_strength: jnp.ndarray
    public_backlash: jnp.ndarray
    us_political_stance: jnp.ndarray
    inflation_rate: jnp.ndarray
    real_interest_rate: jnp.ndarray
    sovereign_term_premium: jnp.ndarray
    macro_output_gap: jnp.ndarray
    demographic_pull: jnp.ndarray

    # Hawkes self-exciting jump intensities
    hawkes_financial: jnp.ndarray
    hawkes_cyber_bio: jnp.ndarray
    hawkes_geopol: jnp.ndarray

    # Path-memory, Dual-Channel Taiwan Shock & event accumulators
    taiwan_ruptured: jnp.ndarray
    taiwan_frontier_shock: jnp.ndarray
    taiwan_trade_shock: jnp.ndarray
    capex_bust_count: jnp.ndarray
    peak_capex_annual: jnp.ndarray
    max_capex_drawdown: jnp.ndarray
    major_incidents: jnp.ndarray
    espionage_leaks: jnp.ndarray
    rsi_activated: jnp.ndarray
    broad_agi_activated: jnp.ndarray
    catastrophic_failure: jnp.ndarray

    # Micro-contagion feedback slots
    micro_default_rate: jnp.ndarray
    micro_gini_labor_stress: jnp.ndarray


def initial_state_2026_q4() -> MacroState:
    f = lambda x: jnp.asarray(x, dtype=jnp.float32)
    return MacroState(
        quarter=jnp.asarray(0, dtype=jnp.int32),
        year=f(2026.75),
        gw_energized=f(105.0),
        gw_demand=f(118.0),
        gw_pipeline=f([6.5, 7.0, 7.4, 7.8, 8.2, 8.5, 8.8, 9.0, 9.2, 9.4, 9.5, 9.6, 9.8, 9.8, 10.0, 10.0]),
        grid_regime_state=f(0.0),
        wafer_tsmc=f(0.74),
        wafer_allied_nontaiwan=f(0.19),
        wafer_china_domestic=f(0.07),
        fab_nontaiwan_pipeline=f([
            0.008, 0.008, 0.010, 0.010, 0.012, 0.012, 0.014, 0.015, 0.016, 0.018,
            0.018, 0.020, 0.020, 0.022, 0.022, 0.024, 0.024, 0.025, 0.025, 0.025,
        ]),
        fab_china_pipeline=f([
            0.005, 0.006, 0.006, 0.007, 0.008, 0.009, 0.010, 0.011, 0.012, 0.013,
            0.014, 0.015, 0.016, 0.017, 0.018, 0.019, 0.020, 0.021, 0.022, 0.023,
        ]),
        hbm_adequacy=f(0.76),
        gpu_vintages=f([2.2, 2.5, 2.9, 3.4, 4.0, 4.6, 5.4, 6.2, 7.2, 8.3, 9.6, 11.0, 12.6, 14.5, 16.5, 18.8]),
        algo_efficiency_cum=f(1.0),
        inference_share=f(0.56),
        capex_annual=f(800.0),
        ai_revenue_annual=f(245.0),
        token_price_index=f(1.0),
        core_fcf_annual=f(510.0),
        ai_debt_stock=f(320.0),
        circular_financing_stock=f(260.0),
        credit_spread_bps=f(148.0),
        refinancing_cliff_stress=f(0.02),
        max_credit_spread_bps=f(148.0),
        max_refinancing_cliff=f(0.02),
        enterprise_adoption=f(0.14),
        displacement_rate=f(0.035),
        electricity_price_idx=f(1.12),
        gdp_ai_lift_pct=f(0.55),
        china_gdp_shock_pct=f(0.0),
        gdp_energy_drag_pct=f(0.04),
        gdp_taiwan_drag_pct=f(0.0),
        cap_us_closed=f([2.35, 1.85, 1.65, 2.15, 1.40]),
        cap_open_global=f([1.95, 1.45, 1.25, 1.55, 1.30]),
        cap_china_sovereign=f([2.00, 1.50, 1.30, 1.65, 1.45]),
        us_internal_overhang=f(0.25),
        us_infosec_hardening=f(0.45),
        cyber_bio_defense=f(1.95),
        alignment_assurance=f(0.66),
        paradigm_jumps=f(0.0),
        org_embodiment_readiness=f(0.12),
        geopol_tension=f(0.52),
        export_control_strictness=f(0.72),
        governance_bindingness=f(0.26),
        treaty_strength=f(0.05),
        public_backlash=f(0.30),
        us_political_stance=f(0.15),
        inflation_rate=f(0.024),
        real_interest_rate=f(0.017),
        sovereign_term_premium=f(0.006),
        macro_output_gap=f(0.005),
        demographic_pull=f(0.20),
        hawkes_financial=f(0.018),
        hawkes_cyber_bio=f(0.025),
        hawkes_geopol=f(0.005),
        taiwan_ruptured=f(0.0),
        taiwan_frontier_shock=f(0.0),
        taiwan_trade_shock=f(0.0),
        capex_bust_count=f(0.0),
        peak_capex_annual=f(800.0),
        max_capex_drawdown=f(0.0),
        major_incidents=f(0.0),
        espionage_leaks=f(0.0),
        rsi_activated=f(0.0),
        broad_agi_activated=f(0.0),
        catastrophic_failure=f(0.0),
        micro_default_rate=f(0.01),
        micro_gini_labor_stress=f(0.16),
    )


def initial_state_2022_q4() -> MacroState:
    """Historical anchor at Q4 2022 (ChatGPT launch) for Stage 1 Time-Series SMC & Holdout."""
    f = lambda x: jnp.asarray(x, dtype=jnp.float32)
    return MacroState(
        quarter=jnp.asarray(0, dtype=jnp.int32),
        year=f(2022.75),
        gw_energized=f(42.0),
        gw_demand=f(43.0),
        gw_pipeline=f([2.4, 2.8, 3.1, 3.4, 3.7, 4.0, 4.2, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5.0, 5.1, 5.2]),
        grid_regime_state=f(0.0),
        wafer_tsmc=f(0.42),
        wafer_allied_nontaiwan=f(0.11),
        wafer_china_domestic=f(0.025),
        fab_nontaiwan_pipeline=jnp.full((20,), 0.005, dtype=jnp.float32),
        fab_china_pipeline=jnp.full((20,), 0.003, dtype=jnp.float32),
        hbm_adequacy=f(0.92),
        gpu_vintages=f([0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.65, 0.75, 0.85, 0.95, 1.10, 1.25, 1.40, 1.60, 1.80, 2.00]),
        algo_efficiency_cum=f(0.06),
        inference_share=f(0.35),
        capex_annual=f(165.0),
        ai_revenue_annual=f(18.0),
        token_price_index=f(12.0),
        core_fcf_annual=f(415.0),
        ai_debt_stock=f(40.0),
        circular_financing_stock=f(30.0),
        credit_spread_bps=f(145.0),
        refinancing_cliff_stress=f(0.005),
        max_credit_spread_bps=f(145.0),
        max_refinancing_cliff=f(0.005),
        enterprise_adoption=f(0.015),
        displacement_rate=f(0.002),
        electricity_price_idx=f(1.00),
        gdp_ai_lift_pct=f(0.05),
        china_gdp_shock_pct=f(0.0),
        gdp_energy_drag_pct=f(0.0),
        gdp_taiwan_drag_pct=f(0.0),
        cap_us_closed=f([0.25, 0.10, 0.08, 0.15, 0.10]),
        cap_open_global=f([0.05, 0.02, 0.02, 0.05, 0.05]),
        cap_china_sovereign=f([0.08, 0.03, 0.03, 0.06, 0.08]),
        us_internal_overhang=f(0.12),
        us_infosec_hardening=f(0.25),
        cyber_bio_defense=f(0.30),
        alignment_assurance=f(0.78),
        paradigm_jumps=f(0.0),
        org_embodiment_readiness=f(0.03),
        geopol_tension=f(0.34),
        export_control_strictness=f(0.42),
        governance_bindingness=f(0.08),
        treaty_strength=f(0.01),
        public_backlash=f(0.10),
        us_political_stance=f(0.10),
        inflation_rate=f(0.048),
        real_interest_rate=f(0.018),
        sovereign_term_premium=f(0.004),
        macro_output_gap=f(0.002),
        demographic_pull=f(0.12),
        hawkes_financial=f(0.012),
        hawkes_cyber_bio=f(0.008),
        hawkes_geopol=f(0.006),
        taiwan_ruptured=f(0.0),
        taiwan_frontier_shock=f(0.0),
        taiwan_trade_shock=f(0.0),
        capex_bust_count=f(0.0),
        peak_capex_annual=f(165.0),
        max_capex_drawdown=f(0.0),
        major_incidents=f(0.0),
        espionage_leaks=f(0.0),
        rsi_activated=f(0.0),
        broad_agi_activated=f(0.0),
        catastrophic_failure=f(0.0),
        micro_default_rate=f(0.005),
        micro_gini_labor_stress=f(0.05),
    )


# =============================================================================
# 6. QUARTERLY TIME-SERIES EMPIRICAL DATASET (Q1 2023 -> Q4 2026, 16 QUARTERS)
# =============================================================================

HISTORICAL_QUARTERLY_SERIES: Dict[str, Dict[str, Any]] = {
    "capex_annual": {
        "values": (
            182.0, 200.0, 222.0, 248.0,
            275.0, 302.0, 330.0, 360.0,
            415.0, 475.0, 535.0, 600.0,
            655.0, 710.0, 755.0, 800.0,
        ),
        "sigma": 75.0,
    },
    "gw_energized": {
        "values": (
            44.5, 47.5, 51.0, 54.5,
            58.5, 63.0, 67.5, 72.0,
            76.0, 80.0, 84.0, 88.5,
            92.5, 96.5, 100.8, 105.0,
        ),
        "sigma": 10.5,
    },
    "ai_revenue_annual": {
        "values": (
            24.0, 31.0, 40.0, 50.0,
            60.0, 71.0, 83.0, 95.0,
            112.0, 130.0, 148.0, 168.0,
            186.0, 205.0, 225.0, 245.0,
        ),
        "sigma": 38.0,
    },
    "log_token_price": {
        "values": (
            2.30, 2.12, 1.94, 1.76,
            1.58, 1.42, 1.28, 1.15,
            0.98, 0.82, 0.66, 0.50,
            0.36, 0.24, 0.12, 0.00,
        ),
        "sigma": 0.40,
    },
    "us_code_math": {
        "values": (
            0.40, 0.52, 0.65, 0.78,
            0.90, 1.02, 1.14, 1.25,
            1.40, 1.54, 1.68, 1.82,
            1.96, 2.09, 2.22, 2.35,
        ),
        "sigma": 0.28,
    },
    "hbm_adequacy": {
        "values": (
            0.91, 0.90, 0.89, 0.88,
            0.87, 0.86, 0.85, 0.84,
            0.83, 0.82, 0.80, 0.79,
            0.78, 0.77, 0.76, 0.76,
        ),
        "sigma": 0.085,
    },
    "us_open_gap": {
        "values": (
            0.28, 0.36, 0.44, 0.52,
            0.58, 0.62, 0.60, 0.56,
            0.52, 0.49, 0.47, 0.45,
            0.44, 0.42, 0.41, 0.40,
        ),
        "sigma": 0.14,
    },
    "displacement_rate": {
        "values": (
            0.003, 0.004, 0.005, 0.006,
            0.008, 0.009, 0.011, 0.012,
            0.015, 0.018, 0.021, 0.024,
            0.027, 0.030, 0.032, 0.035,
        ),
        "sigma": 0.012,
    },
}

HISTORICAL_PPC_TARGETS: Dict[str, Tuple[float, float]] = {
    "q8_capex":      (360.0, 90.0),
    "q8_gw":         (72.0, 12.0),
    "q16_capex":     (800.0, 140.0),
    "q16_gw":        (105.0, 14.0),
    "q16_shortfall": (13.0, 6.0),
    "q16_rev":       (245.0, 65.0),
    "q16_code":      (2.35, 0.35),
    "q16_open_gap":  (0.40, 0.18),
    "q16_hbm":       (0.76, 0.10),
    "q16_disp":      (0.035, 0.018),
}

# =============================================================================
# 7. HORIZONS & L4 (24 GB VRAM) COMPUTE PRESETS
# =============================================================================

HORIZONS_V5: Dict[str, Dict] = {
    "3yr":  {"key": "3yr",  "label": "3-Year Horizon (Q4 2026 → Q4 2029)",  "quarters": 12, "end_year": 2029},
    "5yr":  {"key": "5yr",  "label": "5-Year Horizon (Q4 2026 → Q4 2031)",  "quarters": 20, "end_year": 2031},
    "10yr": {"key": "10yr", "label": "10-Year Horizon (Q4 2026 → Q4 2036)", "quarters": 40, "end_year": 2036},
}

RUN_PRESETS: Dict[str, Dict] = {
    "smoke": {
        "smc_particles": 512,
        "smc_chains": 2,
        "smc_max_steps": 6,
        "map_steps": 50,
        "marl_seeds": 2,
        "marl_num_envs": 128,
        "marl_updates": 20,
        "nashconv_br_updates": 12,
        "nashconv_num_envs": 128,
        "cf_finetune_updates": 10,
        "cf_eval_rollouts": 256,
        "eval_rollouts": 1024,
        "eval_batch_size": 256,
        "contagion_nodes": 2000,
        "mcts_rollouts_per_fork": 256,
        "subset_n_per_level": 500,   # Divisible by n_keep=100 (p0=0.20 => exact 5 steps/chain!)
        "sobol_n_base": 64,
        "sobol_replicates": 4,
        "sobol_bootstraps": 200,
    },
    "fast": {
        "smc_particles": 2048,
        "smc_chains": 4,
        "smc_max_steps": 10,
        "map_steps": 120,
        "marl_seeds": 3,
        "marl_num_envs": 1024,
        "marl_updates": 80,
        "nashconv_br_updates": 30,
        "nashconv_num_envs": 512,
        "cf_finetune_updates": 25,
        "cf_eval_rollouts": 1024,
        "eval_rollouts": 16384,
        "eval_batch_size": 512,
        "contagion_nodes": 10000,
        "mcts_rollouts_per_fork": 1024,
        "subset_n_per_level": 2000,  # Exact multiple of n_keep=400
        "sobol_n_base": 192,
        "sobol_replicates": 8,
        "sobol_bootstraps": 500,
    },
    "full": {
        "smc_particles": 4096,
        "smc_chains": 4,
        "smc_max_steps": 14,
        "map_steps": 250,
        "marl_seeds": 5,
        "marl_num_envs": 2048,
        "marl_updates": 220,
        "nashconv_br_updates": 50,
        "nashconv_num_envs": 1024,
        "cf_finetune_updates": 40,
        "cf_eval_rollouts": 4096,
        "eval_rollouts": 65536,
        "eval_batch_size": 512,
        "contagion_nodes": 20000,
        "mcts_rollouts_per_fork": 4096,
        "subset_n_per_level": 4000,  # Exact multiple of n_keep=800
        "sobol_n_base": 512,
        "sobol_replicates": 16,
        "sobol_bootstraps": 1000,
    },
}
