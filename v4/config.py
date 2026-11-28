"""
v4 "Lean+" GPU-Accelerated Configuration (Target: NVIDIA L4 24 GB VRAM, JAX/CUDA 12).

Defines native JAX PyTree structures (NamedTuple) for:
- Structural parameters & empirical prior distributions (10 core uncertainties)
- Quarterly Stock-Flow Consistent (SFC) macro state (Q4 2022 & Q4 2026 anchors)
- Historical multi-checkpoint targets (Q4 2024 + Q4 2026) for Bayesian posterior calibration
- 7 bounded-rationality strategic actors & discrete action spaces
- L4 VRAM / compute presets (--smoke, --fast, --full)
"""

from __future__ import annotations
from typing import NamedTuple, Dict, Tuple, List
import jax.numpy as jnp

DT_YEARS: float = 0.25  # Quarterly resolution

# =============================================================================
# 1. STRUCTURAL PARAMETER PYTREE & EMPIRICAL PRIORS
# =============================================================================

PARAM_NAMES: Tuple[str, ...] = (
    "rlvr_to_rd_generalization",   # [0.15, 0.90] Verifiable RLVR -> autonomous AI R&D taste
    "algo_efficiency_rate",        # [1.35, 3.30] Annual algorithmic efficiency multiplier
    "enterprise_overhead_mult",    # [1.80, 4.40] EY full enterprise cost / token cost ratio
    "grid_fab_lead_friction",      # [0.65, 1.60] Grid permitting & fab construction delay factor
    "credit_crunch_sensitivity",   # [0.55, 1.75] Credit-spread sensitivity to ROI/leverage stress
    "china_indigenization_rate",   # [0.50, 1.65] Domestic Chinese silicon/packaging ramp speed
    "taiwan_base_hazard",          # [0.006, 0.042] Annual baseline Taiwan/rare-earth rupture hazard
    "espionage_leak_rate",         # [0.025, 0.200] Annual baseline weight exfiltration hazard
    "cyber_offense_asymmetry",     # [0.75, 1.55] Cyber/bio offense-vs-defense scaling asymmetry
    "safety_defense_scaling",      # [0.50, 1.50] Effectiveness of AI-assisted safety/defense
    "paradigm_ceiling",            # [2.90, 9.50] Latent Transformer/RLVR architectural ceiling before wall
    "price_erosion_elasticity",    # [0.15, 0.72] Open-weight token deflation -> vendor revenue erosion
)

# Prior bounds [low, high] and weakly-informative Gaussian prior centers (mean, std)
# Post-2026 untested unknowns (paradigm_ceiling, price_erosion_elasticity, rlvr_to_rd) carry wide diffuse priors!
PARAM_PRIOR_SPEC: Dict[str, Tuple[float, float, float, float]] = {
    # name: (low, high, prior_mean, prior_std)
    "rlvr_to_rd_generalization": (0.15, 0.90, 0.48, 0.20),
    "algo_efficiency_rate":      (1.35, 3.30, 2.05, 0.42),
    "enterprise_overhead_mult":  (1.80, 4.40, 3.05, 0.55),
    "grid_fab_lead_friction":    (0.65, 1.60, 1.02, 0.22),
    "credit_crunch_sensitivity": (0.55, 1.75, 1.05, 0.28),
    "china_indigenization_rate": (0.50, 1.65, 0.98, 0.26),
    "taiwan_base_hazard":        (0.006, 0.042, 0.019, 0.009),
    "espionage_leak_rate":       (0.025, 0.200, 0.085, 0.040),
    "cyber_offense_asymmetry":   (0.75, 1.55, 1.10, 0.20),
    "safety_defense_scaling":    (0.50, 1.50, 0.96, 0.24),
    "paradigm_ceiling":          (2.90, 9.50, 5.40, 1.95),
    "price_erosion_elasticity":  (0.15, 0.72, 0.42, 0.16),
}


class Params(NamedTuple):
    rlvr_to_rd_generalization: jnp.ndarray
    algo_efficiency_rate: jnp.ndarray
    enterprise_overhead_mult: jnp.ndarray
    grid_fab_lead_friction: jnp.ndarray
    credit_crunch_sensitivity: jnp.ndarray
    china_indigenization_rate: jnp.ndarray
    taiwan_base_hazard: jnp.ndarray
    espionage_leak_rate: jnp.ndarray
    cyber_offense_asymmetry: jnp.ndarray
    safety_defense_scaling: jnp.ndarray
    paradigm_ceiling: jnp.ndarray
    price_erosion_elasticity: jnp.ndarray


def baseline_params() -> Params:
    return Params(
        *[jnp.asarray(PARAM_PRIOR_SPEC[k][2], dtype=jnp.float32) for k in PARAM_NAMES]
    )


def params_from_vector(vec: jnp.ndarray) -> Params:
    """Convert shape (..., 10) array to Params PyTree."""
    return Params(*[vec[..., i] for i in range(len(PARAM_NAMES))])


def params_to_vector(p: Params) -> jnp.ndarray:
    """Convert Params PyTree to shape (..., 10) array."""
    return jnp.stack(list(p), axis=-1)


def prior_bounds_arrays() -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    lows = jnp.asarray([PARAM_PRIOR_SPEC[k][0] for k in PARAM_NAMES], dtype=jnp.float32)
    highs = jnp.asarray([PARAM_PRIOR_SPEC[k][1] for k in PARAM_NAMES], dtype=jnp.float32)
    means = jnp.asarray([PARAM_PRIOR_SPEC[k][2] for k in PARAM_NAMES], dtype=jnp.float32)
    stds = jnp.asarray([PARAM_PRIOR_SPEC[k][3] for k in PARAM_NAMES], dtype=jnp.float32)
    return lows, highs, means, stds


# =============================================================================
# 2. STRATEGIC ACTORS (7 BOUNDED-RATIONALITY MARL AGENTS)
# =============================================================================

AGENT_NAMES: Tuple[str, ...] = (
    "us_closed_labs",       # Anthropic / OpenAI / Google DeepMind
    "hyperscaler_finance",  # Cloud CFOs + Bond/Equity Markets + Neocloud Credit
    "open_disruptors",      # DeepSeek / Moonshot Kimi / Meta / Mistral / OSS
    "china_state_stack",    # Beijing + Huawei + SMIC + Domestic AI Ecosystem
    "us_regulators",        # White House + Congress + DoD/BIS + State AGs
    "middle_powers",        # Taiwan/TSMC + Netherlands/ASML + Korea/Japan HBM + Gulf SWFs + EU/India
    "safety_defenders",     # AISI + Cyber Defenders (Fairwind/Mythos) + Biosecurity + Standards
)

# Uniform 4-action discrete space per actor enables single batched vmap/scan across all 7 agents!
AGENT_ACTIONS: Dict[str, Tuple[str, str, str, str]] = {
    "us_closed_labs": (
        "aggressive_rsi_scale",        # 0: Max pre-training/RSI capex, rapid releases
        "safety_gated_scale",          # 1: Heavier eval/alignment spend, moderate release pace
        "inference_monetization_pivot",# 2: Shift fleet to high-margin enterprise agents
        "secret_internal_hoard",       # 3: Retain top R&D/cyber models internally
    ),
    "hyperscaler_finance": (
        "supercycle_leverage",         # 0: Expand debt & circular vendor commitments
        "measured_fcf_balance",        # 1: Pace capex near operating cash flow
        "capex_discipline_cut",        # 2: Freeze new DC starts, demand ROI proof
        "credit_freeze_deleveraging",  # 3: Pull credit lines, force neocloud consolidation
    ),
    "open_disruptors": (
        "efficiency_open_dump",        # 0: Aggressive open-weight release & distillation
        "hybrid_closed_flagship",      # 1: Monetize top flagship, open smaller tiers (Qwen4/Muse)
        "edge_local_optimize",         # 2: Optimize for cheap local/non-Nvidia hardware
        "vertical_agent_focus",        # 3: Compete on enterprise/robotics vertical stacks
    ),
    "china_state_stack": (
        "domestic_fab_blitz",          # 0: Massive subsidy into domestic lithography/HBM/Ascend
        "open_weight_softpower",       # 1: Global South open-stack & compute-hub diplomacy
        "espionage_and_arbitrage",     # 2: Target US frontier weights & third-country cloud diversion
        "rare_earth_or_taiwan_coercion", # 3: Escalate critical-mineral curbs or Taiwan pressure
    ),
    "us_regulators": (
        "deregulate_accelerate",       # 0: Fast-track power permitting & voluntary pledges
        "targeted_export_cyber_rules", # 1: Tighten BIS diversion rules & cyber early access
        "national_security_cooption",  # 2: Ring-fence frontier clusters under DoD/IC umbrella
        "binding_licensing_and_treaty",# 3: Statutory compute caps, audits, push US-China red lines
    ),
    "middle_powers": (
        "allied_supply_expansion",     # 0: Accelerate US/JP/KR/EU fabs & HBM capacity
        "gulf_sovereign_capital_bridge", # 1: Gulf SWFs co-fund multi-GW clusters & debt relief
        "eu_regulatory_friction",      # 2: Enforce strict AI Act/DSA/antitrust compliance
        "hedge_neutrality",            # 3: Trade with both US and China stacks to avoid decoupling
    ),
    "safety_defenders": (
        "cyber_bio_hardening",         # 0: Prioritize automated patching, bio-screening & Fairwind
        "interpretability_evals",      # 1: Push mechanistic alignment & pre-deployment red-teaming
        "infosec_weight_lockdown",     # 2: Harden frontier lab security against state exfiltration
        "multilateral_verification",   # 3: Build technical compute-verification protocols for treaties
    ),
}

NUM_AGENTS: int = len(AGENT_NAMES)
NUM_ACTIONS: int = 4

# =============================================================================
# 3. STOCK-FLOW CONSISTENT MACRO STATE PYTREE (JAX-NATIVE)
# =============================================================================

# Capability axis indices for shape (5,) arrays:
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
    quarter: jnp.ndarray                 # int32 scalar
    year: jnp.ndarray                    # float32 scalar (e.g., 2026.75)

    # Physical infrastructure stocks & fixed-length FIFO queues
    gw_energized: jnp.ndarray            # float32 (GW)
    gw_demand: jnp.ndarray               # float32 (GW)
    gw_pipeline: jnp.ndarray             # float32 shape (16,) 4-year quarterly FIFO
    wafer_tsmc: jnp.ndarray              # float32 (leading-edge share index)
    wafer_allied_nontaiwan: jnp.ndarray  # float32
    wafer_china_domestic: jnp.ndarray    # float32
    fab_nontaiwan_pipeline: jnp.ndarray  # float32 shape (20,) 5-year quarterly FIFO
    fab_china_pipeline: jnp.ndarray      # float32 shape (20,) 5-year quarterly FIFO
    hbm_adequacy: jnp.ndarray            # float32 (1.0 = balanced, <1.0 = shortage)
    gpu_vintages: jnp.ndarray            # float32 shape (16,) 4-year depreciation FIFO
    algo_efficiency_cum: jnp.ndarray     # float32 cumulative algorithmic efficiency
    inference_share: jnp.ndarray         # float32 fraction of compute used by inference

    # Financial & economic balance sheet ($B annualized flows & $B stocks)
    capex_annual: jnp.ndarray            # float32 ($B/yr)
    ai_revenue_annual: jnp.ndarray       # float32 ($B/yr)
    token_price_index: jnp.ndarray       # float32
    core_fcf_annual: jnp.ndarray         # float32 ($B/yr non-AI Big Tech cash flow)
    ai_debt_stock: jnp.ndarray           # float32 ($B)
    circular_financing_stock: jnp.ndarray  # float32 ($B)
    credit_spread_bps: jnp.ndarray       # float32 (bps)
    enterprise_adoption: jnp.ndarray     # float32 [0, 1]
    displacement_rate: jnp.ndarray       # float32 [0, 0.55]
    electricity_price_idx: jnp.ndarray   # float32
    gdp_ai_lift_pct: jnp.ndarray         # float32 (% pts annualized)

    # 5-axis jagged capability vectors: shape (5,) each
    cap_us_closed: jnp.ndarray           # float32 shape (5,)
    cap_open_global: jnp.ndarray         # float32 shape (5,)
    cap_china_sovereign: jnp.ndarray     # float32 shape (5,)
    us_internal_overhang: jnp.ndarray    # float32
    us_infosec_hardening: jnp.ndarray    # float32 [0, 1]
    cyber_bio_defense: jnp.ndarray       # float32
    alignment_assurance: jnp.ndarray     # float32 [0, 1]

    # Geopolitics, governance & macro/election clock
    geopol_tension: jnp.ndarray          # float32 [0, 1.5]
    export_control_strictness: jnp.ndarray  # float32 [0, 1]
    governance_bindingness: jnp.ndarray  # float32 [0, 1]
    treaty_strength: jnp.ndarray         # float32 [0, 1]
    public_backlash: jnp.ndarray         # float32 [0, 1.25]
    us_political_stance: jnp.ndarray     # float32 [-1, 1]
    real_interest_rate: jnp.ndarray      # float32
    macro_output_gap: jnp.ndarray        # float32
    demographic_pull: jnp.ndarray        # float32

    # Hawkes self-exciting jump intensities (quarterly hazard rates)
    hawkes_financial: jnp.ndarray        # float32
    hawkes_cyber_bio: jnp.ndarray        # float32
    hawkes_geopol: jnp.ndarray           # float32

    # Path-memory & event accumulators (float32 for seamless soft/hard mode & vmap)
    taiwan_ruptured: jnp.ndarray         # float32 in {0, 1} (ever ruptured)
    taiwan_shock_intensity: jnp.ndarray  # float32 decaying shock severity (1.0 at rupture -> decays over 3-4 yrs)
    capex_bust_count: jnp.ndarray        # float32
    peak_capex_annual: jnp.ndarray       # float32
    max_capex_drawdown: jnp.ndarray      # float32
    major_incidents: jnp.ndarray         # float32
    espionage_leaks: jnp.ndarray         # float32
    rsi_activated: jnp.ndarray           # float32 in [0, 1]
    catastrophic_failure: jnp.ndarray    # float32 in [0, 1]
    # Micro-contagion feedback slots (0.0 during sectoral MARL, populated during Stage 3 Eval!)
    micro_default_rate: jnp.ndarray      # float32 fraction of neoclouds/lenders defaulted
    micro_gini_labor_stress: jnp.ndarray # float32 K-shaped labor inequality index


def initial_state_2026_q4() -> MacroState:
    f = lambda x: jnp.asarray(x, dtype=jnp.float32)
    return MacroState(
        quarter=jnp.asarray(0, dtype=jnp.int32),
        year=f(2026.75),
        gw_energized=f(105.0),
        gw_demand=f(118.0),
        gw_pipeline=f([6.5, 7.0, 7.4, 7.8, 8.2, 8.5, 8.8, 9.0, 9.2, 9.4, 9.5, 9.6, 9.8, 9.8, 10.0, 10.0]),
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
        ai_debt_stock=f(420.0),
        circular_financing_stock=f(900.0),
        credit_spread_bps=f(165.0),
        enterprise_adoption=f(0.14),
        displacement_rate=f(0.035),
        electricity_price_idx=f(1.12),
        gdp_ai_lift_pct=f(0.55),
        cap_us_closed=f([2.35, 1.85, 1.65, 2.15, 1.40]),
        cap_open_global=f([1.95, 1.45, 1.25, 1.55, 1.30]),
        cap_china_sovereign=f([2.00, 1.50, 1.30, 1.65, 1.45]),
        us_internal_overhang=f(0.25),
        us_infosec_hardening=f(0.45),
        cyber_bio_defense=f(1.95),
        alignment_assurance=f(0.66),
        geopol_tension=f(0.52),
        export_control_strictness=f(0.72),
        governance_bindingness=f(0.26),
        treaty_strength=f(0.05),
        public_backlash=f(0.30),
        us_political_stance=f(0.15),
        real_interest_rate=f(0.022),
        macro_output_gap=f(0.005),
        demographic_pull=f(0.20),
        hawkes_financial=f(0.025),
        hawkes_cyber_bio=f(0.035),
        hawkes_geopol=f(0.010),
        taiwan_ruptured=f(0.0),
        taiwan_shock_intensity=f(0.0),
        capex_bust_count=f(0.0),
        peak_capex_annual=f(800.0),
        max_capex_drawdown=f(0.0),
        major_incidents=f(0.0),
        espionage_leaks=f(0.0),
        rsi_activated=f(0.0),
        catastrophic_failure=f(0.0),
        micro_default_rate=f(0.01),
        micro_gini_labor_stress=f(0.22),
    )


def initial_state_2022_q4() -> MacroState:
    """Historical anchor at Q4 2022 (ChatGPT launch) for Bayesian calibration & hindcast."""
    f = lambda x: jnp.asarray(x, dtype=jnp.float32)
    return MacroState(
        quarter=jnp.asarray(0, dtype=jnp.int32),
        year=f(2022.75),
        gw_energized=f(42.0),
        gw_demand=f(43.0),
        gw_pipeline=f([2.2, 2.5, 2.8, 3.0, 3.4, 3.8, 4.2, 4.5, 4.8, 5.2, 5.5, 5.8, 6.0, 6.2, 6.4, 6.5]),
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
        core_fcf_annual=f(340.0),
        ai_debt_stock=f(40.0),
        circular_financing_stock=f(30.0),
        credit_spread_bps=f(145.0),
        enterprise_adoption=f(0.015),
        displacement_rate=f(0.002),
        electricity_price_idx=f(1.00),
        gdp_ai_lift_pct=f(0.05),
        cap_us_closed=f([0.25, 0.10, 0.08, 0.15, 0.10]),
        cap_open_global=f([0.05, 0.02, 0.02, 0.05, 0.05]),
        cap_china_sovereign=f([0.08, 0.03, 0.03, 0.06, 0.08]),
        us_internal_overhang=f(0.12),
        us_infosec_hardening=f(0.25),
        cyber_bio_defense=f(0.30),
        alignment_assurance=f(0.78),
        geopol_tension=f(0.34),
        export_control_strictness=f(0.42),
        governance_bindingness=f(0.08),
        treaty_strength=f(0.01),
        public_backlash=f(0.10),
        us_political_stance=f(0.10),
        real_interest_rate=f(0.018),
        macro_output_gap=f(0.002),
        demographic_pull=f(0.12),
        hawkes_financial=f(0.012),
        hawkes_cyber_bio=f(0.008),
        hawkes_geopol=f(0.006),
        taiwan_ruptured=f(0.0),
        taiwan_shock_intensity=f(0.0),
        capex_bust_count=f(0.0),
        peak_capex_annual=f(165.0),
        max_capex_drawdown=f(0.0),
        major_incidents=f(0.0),
        espionage_leaks=f(0.0),
        rsi_activated=f(0.0),
        catastrophic_failure=f(0.0),
        micro_default_rate=f(0.005),
        micro_gini_labor_stress=f(0.05),
    )


# =============================================================================
# 4. EMPIRICAL HISTORICAL TARGETS FOR BAYESIAN CALIBRATION (Q4 2024 & Q4 2026)
# =============================================================================

# Tuple: (observed_value, observation_sigma)
HISTORICAL_OBSERVATIONS = {
    # Midpoint Q4 2024 (quarter 8): IEA/Stanford HAI 2024-2025 empirical anchor
    "q8_2024": {
        "capex_annual":      (360.0, 90.0),   # ~$350-400B Big-5 capex entering 2025
        "gw_energized":      (72.0, 12.0),    # ~70-75 GW global DC power
        "ai_revenue_annual": (95.0, 35.0),    # ~$85-110B direct AI revenue
        "us_code_math":      (1.25, 0.35),    # Early o1 / Claude 3.5 Sonnet era
    },
    # Terminal Q4 2026 (quarter 16): BCG/IEA/CFR/EY/PostCutoff/FRI Nov 2026 anchor
    "q16_2026": {
        "capex_annual":      (800.0, 140.0),  # >$800B Big-5 capex (BCG Nov 2026)
        "gw_energized":      (105.0, 14.0),   # 100-110 GW end-2026 (BCG Nov 2026)
        "power_shortfall":   (13.0, 6.0),     # 13 GW shortfall (BCG Nov 2026)
        "ai_revenue_annual": (245.0, 65.0),   # Direct AI ecosystem revenue
        "us_code_math":      (2.35, 0.35),    # Fable 5.2 / GPT-6.2 / Gemini 4 Neon
        "us_open_gap":       (0.40, 0.18),    # ~9 mo gap (Kimi K3.1 / DeepSeek V4.1)
        "hbm_adequacy":      (0.76, 0.10),    # HBM3/4 crunch through end-2027
        "displacement_rate": (0.035, 0.018),  # Entry SWE -20%, aggregate early-stage
        "rsi_not_yet_active":(0.0, 0.25),     # AL5 = 0% as of Nov 2026 (FRI)
        "taiwan_intact":     (0.0, 0.15),     # No Taiwan kinetic rupture through Nov 2026
    },
}

# =============================================================================
# 5. HORIZONS & L4 (24 GB VRAM) COMPUTE PRESETS
# =============================================================================

HORIZONS_V4: Dict[str, Dict] = {
    "3yr":  {"key": "3yr",  "label": "3-Year Horizon (Q4 2026 → Q4 2029)",  "quarters": 12, "end_year": 2029},
    "5yr":  {"key": "5yr",  "label": "5-Year Horizon (Q4 2026 → Q4 2031)",  "quarters": 20, "end_year": 2031},
    "10yr": {"key": "10yr", "label": "10-Year Horizon (Q4 2026 → Q4 2036)", "quarters": 40, "end_year": 2036},
}

RUN_PRESETS: Dict[str, Dict] = {
    # Tiny CPU/GPU smoke test (~30s)
    "smoke": {
        "smc_particles": 512,
        "smc_max_steps": 6,
        "map_steps": 60,
        "marl_seeds": 2,
        "marl_num_envs": 128,
        "marl_updates": 20,
        "eval_rollouts": 1024,
        "eval_batch_size": 256,
        "contagion_nodes": 2000,
        "mcts_rollouts_per_fork": 256,
        "subset_n_per_level": 512,
        "sobol_n_base": 64,
        "sobol_replicates": 4,
    },
    # Fast L4 run (~6-8 min)
    "fast": {
        "smc_particles": 2048,
        "smc_max_steps": 10,
        "map_steps": 150,
        "marl_seeds": 3,
        "marl_num_envs": 1024,
        "marl_updates": 80,
        "eval_rollouts": 16384,
        "eval_batch_size": 512,
        "contagion_nodes": 10000,
        "mcts_rollouts_per_fork": 1024,
        "subset_n_per_level": 2048,
        "sobol_n_base": 192,
        "sobol_replicates": 8,
    },
    # Full L4 "Lean+" Production Sweep (~25-30 min, peak VRAM < 4 GB of 24 GB)
    "full": {
        "smc_particles": 8192,
        "smc_max_steps": 14,
        "map_steps": 300,
        "marl_seeds": 5,
        "marl_num_envs": 2048,
        "marl_updates": 220,
        "eval_rollouts": 65536,
        "eval_batch_size": 512,
        "contagion_nodes": 20000,
        "mcts_rollouts_per_fork": 4096,
        "subset_n_per_level": 4096,
        "sobol_n_base": 512,
        "sobol_replicates": 16,
    },
}
