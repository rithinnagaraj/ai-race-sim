"""
Stage 3A: Eval-Only 20,000-Node Heterogeneous Micro-Contagion Network (Pure XLA-Friendly JAX).

Couples directly to the quarterly SFC macro state + converged MARL population policies during
final evaluation sweeps, WITHOUT slowing down Stage 1 calibration or Stage 2 MARL training!

Architecture (scaled proportionally by `total_nodes`, default 20,000 on L4):
  1. Credit & Circular-Financing Core (280 nodes: 80 Neoclouds/AI Labs + 200 Lenders/SWFs):
     - Explicit fixed-degree bipartite & inter-lender circular exposure graph `credit_nbr_idx[280, 12]`.
     - Runs a 3-round DebtRank / Eisenberg-Noe clearing cascade every quarter so a single
       overleveraged neocloud default propagates endogenously through circular vendor financing
       and lender equity cushions!
  2. Heterogeneous Enterprise Layer (4,720 firms across 8 economic sectors):
     - Software/IT, Finance, Healthcare/Bio, Manufacturing/Robotics, Legal/Admin, Energy/Grid,
       Media/Marketing, Retail/Logistics.
     - Firm-specific EY deployment overhead, balance-sheet resilience, and neocloud vendor link.
  3. Heterogeneous Labor Cohort Layer (15,000 cohorts across 8 sectors x 4 skill/seniority tiers):
     - Entry-Level Junior (high automation exposure, matching 2026 -20% entry SWE drop),
       Mid-Skill Clerical/Routine, Senior Technical/AI-Complemented, and Physical/Care Services.
     - Computes exact emergent Gini / K-shaped labor stress feeding back into macro voter backlash,
       credit spreads, and GDP demand!

L4 VRAM footprint: Fixed-degree gather tensors keep peak memory < 0.7 GB for B=1024 parallel worlds.
"""

from __future__ import annotations
from typing import NamedTuple, Tuple
import jax
import jax.numpy as jnp

from config import MacroState, Params, CAP_CODE_MATH, CAP_AGENCY, CAP_PHYS_WETLAB
from sfc_physics import compute_diagnostics

NUM_SECTORS = 8
SECTOR_NAMES = (
    "software_it",
    "finance",
    "healthcare_bio",
    "manufacturing_robotics",
    "legal_admin",
    "energy_grid",
    "media_marketing",
    "retail_logistics",
)

# Sectoral baseline AI exposure & EY integration overhead multipliers
SECTOR_AI_EXPOSURE = jnp.asarray([0.92, 0.80, 0.62, 0.55, 0.84, 0.45, 0.88, 0.58], dtype=jnp.float32)
SECTOR_OVERHEAD_MULT = jnp.asarray([0.70, 1.05, 1.45, 1.30, 1.15, 1.35, 0.75, 1.10], dtype=jnp.float32)
# Physical-AI vs digital-AI blend per sector (1.0 = purely physical/wetlab, 0.0 = purely digital)
SECTOR_PHYS_WEIGHT = jnp.asarray([0.05, 0.05, 0.48, 0.72, 0.05, 0.45, 0.05, 0.55], dtype=jnp.float32)

# 4 labor skill/seniority tiers: 0=Entry-Junior, 1=Mid-Routine, 2=Senior-Complemented, 3=Physical-Service
TIER_DISPLACEMENT_SENS = jnp.asarray([1.55, 1.25, 0.40, 0.35], dtype=jnp.float32)
TIER_WAGE_BASE = jnp.asarray([0.75, 0.95, 1.85, 0.65], dtype=jnp.float32)


class StaticMicroGraph(NamedTuple):
    """Static heterogeneous graph topology shared across ALL batched parallel worlds (zero per-batch duplication!)."""
    # Layer 1: Credit & Circular-Financing Core (N_credit = 280: first 80 neoclouds/labs, next 200 lenders)
    n_credit: int
    n_neocloud: int
    credit_nbr_idx: jnp.ndarray       # int32 (N_credit, K_nbr)
    credit_nbr_weight: jnp.ndarray    # float32 (N_credit, K_nbr) exposure share of equity
    credit_init_equity: jnp.ndarray   # float32 (N_credit,)
    credit_leverage: jnp.ndarray      # float32 (N_credit,)
    credit_circular_beta: jnp.ndarray # float32 (N_credit,) exposure to circular vendor deals

    # Layer 2: Enterprises (N_ent)
    ent_sector: jnp.ndarray           # int32 (N_ent,) in 0..7
    ent_neocloud_link: jnp.ndarray    # int32 (N_ent,) in 0..79
    ent_overhead_factor: jnp.ndarray  # float32 (N_ent,)
    ent_balance_resil: jnp.ndarray    # float32 (N_ent,)

    # Layer 3: Labor Cohorts (N_labor)
    labor_sector: jnp.ndarray         # int32 (N_labor,) in 0..7
    labor_tier: jnp.ndarray           # int32 (N_labor,) in 0..3
    labor_ai_skill: jnp.ndarray       # float32 (N_labor,) in [0, 1]


class MicroState(NamedTuple):
    """Per-world dynamic state of the 20,000-node micro economy."""
    credit_equity: jnp.ndarray        # float32 (N_credit,) remaining solvency buffer [0, 2.0]
    credit_defaulted: jnp.ndarray     # float32 (N_credit,) in {0, 1}
    ent_adopted: jnp.ndarray          # float32 (N_ent,) in [0, 1]
    ent_distressed: jnp.ndarray       # float32 (N_ent,) in [0, 1]
    labor_employed: jnp.ndarray       # float32 (N_labor,) in [0, 1]
    labor_wage_rate: jnp.ndarray      # float32 (N_labor,) persistent full-time wage rate (NOT compounded by employment!)


def build_static_micro_graph(key: jax.Array, total_nodes: int = 20000) -> StaticMicroGraph:
    """
    Construct the shared static heterogeneous graph topology once on GPU.
    Proportions: ~280 credit core nodes, ~23.6% enterprises, ~75% labor cohorts.
    """
    n_neocloud = max(24, min(80, int(total_nodes * 0.004)))
    n_lender = max(60, min(200, int(total_nodes * 0.010)))
    n_credit = n_neocloud + n_lender
    rem = max(200, total_nodes - n_credit)
    n_ent = int(rem * 0.24)
    n_labor = rem - n_ent
    k_nbr = 12

    keys = jax.random.split(key, 10)

    # Power-law-like hub attachment in circular credit graph (few giant hyperscalers/chip vendors + many peripheral neoclouds)
    hub_logits = -0.8 * jnp.log(jnp.arange(1, n_credit + 1, dtype=jnp.float32))
    nbr_idx = jax.random.categorical(keys[0], hub_logits, shape=(n_credit, k_nbr)).astype(jnp.int32)
    # Prevent trivial self-loops by shifting self-matches by +1 mod n_credit
    self_ids = jnp.arange(n_credit, dtype=jnp.int32)[:, None]
    nbr_idx = jnp.where(nbr_idx == self_ids, (nbr_idx + 1) % n_credit, nbr_idx)

    # Exposure weights: neoclouds have heavier circular-financing exposure than traditional banks
    raw_w = jax.random.uniform(keys[1], shape=(n_credit, k_nbr), minval=0.02, maxval=0.14, dtype=jnp.float32)
    is_neo = (jnp.arange(n_credit) < n_neocloud).astype(jnp.float32)
    # Normalize total counterparty exposure to ~0.65-1.35x equity for neoclouds, ~0.35-0.75x for lenders
    row_sum = jnp.sum(raw_w, axis=-1, keepdims=True)
    target_exp = (0.45 + 0.65 * is_neo)[:, None] * jax.random.uniform(
        keys[2], shape=(n_credit, 1), minval=0.75, maxval=1.25, dtype=jnp.float32
    )
    nbr_weight = (raw_w / jnp.maximum(1e-5, row_sum)) * target_exp

    init_equity = jnp.clip(
        (0.85 - 0.28 * is_neo) + jax.random.normal(keys[3], shape=(n_credit,), dtype=jnp.float32) * 0.18,
        0.25,
        1.60,
    )
    leverage = jnp.clip(
        (0.75 + 0.65 * is_neo) + jax.random.normal(keys[4], shape=(n_credit,), dtype=jnp.float32) * 0.20,
        0.30,
        2.20,
    )
    circular_beta = jnp.clip(
        (0.35 + 0.55 * is_neo) * jax.random.uniform(keys[5], shape=(n_credit,), minval=0.6, maxval=1.4),
        0.10,
        1.30,
    )

    # Layer 2: Enterprises
    ent_sector = jax.random.randint(keys[6], shape=(n_ent,), minval=0, maxval=NUM_SECTORS, dtype=jnp.int32)
    ent_neo_link = jax.random.randint(keys[7], shape=(n_ent,), minval=0, maxval=n_neocloud, dtype=jnp.int32)
    ent_overhead = SECTOR_OVERHEAD_MULT[ent_sector] * jnp.exp(
        jax.random.normal(keys[8], shape=(n_ent,), dtype=jnp.float32) * 0.25
    )
    ent_resil = jnp.clip(1.0 + jax.random.normal(keys[9], shape=(n_ent,), dtype=jnp.float32) * 0.25, 0.35, 1.80)

    # Layer 3: Labor Cohorts
    k_l1, k_l2, k_l3 = jax.random.split(jax.random.fold_in(key, 77), 3)
    labor_sector = jax.random.randint(k_l1, shape=(n_labor,), minval=0, maxval=NUM_SECTORS, dtype=jnp.int32)
    # Tier mix: 18% Entry-Junior, 37% Mid-Routine, 20% Senior-AI-Complemented, 25% Physical-Service
    tier_probs = jnp.asarray([0.18, 0.37, 0.20, 0.25], dtype=jnp.float32)
    labor_tier = jax.random.categorical(k_l2, jnp.log(tier_probs), shape=(n_labor,)).astype(jnp.int32)
    labor_ai_skill = jnp.clip(
        0.25 + 0.45 * (labor_tier == 2).astype(jnp.float32) + jax.random.uniform(k_l3, shape=(n_labor,)) * 0.35,
        0.05,
        0.98,
    )

    return StaticMicroGraph(
        n_credit=n_credit,
        n_neocloud=n_neocloud,
        credit_nbr_idx=nbr_idx,
        credit_nbr_weight=nbr_weight,
        credit_init_equity=init_equity,
        credit_leverage=leverage,
        credit_circular_beta=circular_beta,
        ent_sector=ent_sector,
        ent_neocloud_link=ent_neo_link,
        ent_overhead_factor=ent_overhead,
        ent_balance_resil=ent_resil,
        labor_sector=labor_sector,
        labor_tier=labor_tier,
        labor_ai_skill=labor_ai_skill,
    )


def init_micro_state(graph: StaticMicroGraph) -> MicroState:
    n_ent = graph.ent_sector.shape[0]
    n_labor = graph.labor_sector.shape[0]
    return MicroState(
        credit_equity=graph.credit_init_equity,
        credit_defaulted=jnp.zeros((graph.n_credit,), dtype=jnp.float32),
        ent_adopted=jnp.full((n_ent,), 0.12, dtype=jnp.float32),
        ent_distressed=jnp.zeros((n_ent,), dtype=jnp.float32),
        labor_employed=jnp.full((n_labor,), 0.96, dtype=jnp.float32),
        labor_wage_rate=TIER_WAGE_BASE[graph.labor_tier],
    )


def _approx_gini(incomes: jnp.ndarray) -> jnp.ndarray:
    """Fast differentiable-friendly O(N log N) exact Gini coefficient on GPU."""
    x = jnp.sort(jnp.maximum(1e-4, incomes))
    n = x.shape[0]
    idx = jnp.arange(1, n + 1, dtype=jnp.float32)
    return (2.0 * jnp.sum(idx * x) / (n * jnp.sum(x))) - (n + 1.0) / n


def step_micro_contagion(
    micro: MicroState,
    graph: StaticMicroGraph,
    macro: MacroState,
    p: Params,
    key: jax.Array,
) -> Tuple[MicroState, Tuple[jnp.ndarray, jnp.ndarray]]:
    """
    Advance all 20,000 heterogeneous micro-nodes by 1 quarter given macro conditions,
    returning updated `MicroState` and macro feedback `(micro_default_rate, micro_gini_labor_stress)`.
    """
    k1, k2, k3 = jax.random.split(key, 3)
    d = compute_diagnostics(macro, p)

    # =========================================================================
    # LAYER 1: CREDIT & CIRCULAR-FINANCING DEBT-RANK CASCADE (3 Clearing Rounds)
    # =========================================================================
    # Quarterly P&L shock uses decaying `taiwan_shock_intensity` (severe 2-4 yr disruption, NOT eternal drain!)
    # Calibrated so healthy worlds stay at ~3-8% defaults, ROI busts hit ~20-40%, and Taiwan cascades hit ~55-80%.
    roi_deficit = jnp.maximum(0.0, 0.78 - d["roi_coverage"])
    spread_stress = jnp.maximum(0.0, macro.credit_spread_bps - 220.0) / 400.0
    circ_stress = (macro.circular_financing_stock / 1200.0) * roi_deficit
    idiosync = jax.random.normal(k1, shape=(graph.n_credit,), dtype=jnp.float32) * 0.042

    pnl = (
        0.045 * jnp.clip(d["roi_coverage"] - 0.72, -0.5, 0.7)
        - 0.14 * graph.credit_leverage * (roi_deficit + spread_stress * 0.45)
        - 0.12 * graph.credit_circular_beta * circ_stress
        - 0.24 * macro.taiwan_shock_intensity * graph.credit_circular_beta
        + idiosync
    )
    eq = jnp.clip(micro.credit_equity + pnl * (1.0 - micro.credit_defaulted), 0.0, 2.0)
    prev_def = micro.credit_defaulted
    curr_def = jnp.maximum(prev_def, (eq <= 0.02).astype(jnp.float32))

    # 3-round DebtRank contagion propagation along fixed-degree neighbor gather [N_credit, 12]
    def cascade_round(carry, _):
        c_eq, c_def, prev_round_def = carry
        newly_def = jnp.maximum(0.0, c_def - prev_round_def)
        # Gather newly defaulted neighbors -> loss = sum_k w_ik * newly_def[nbr_ik]
        nbr_new_def = newly_def[graph.credit_nbr_idx]  # (N_credit, 12)
        contagion_loss = jnp.sum(graph.credit_nbr_weight * nbr_new_def, axis=-1)
        next_eq = jnp.maximum(0.0, c_eq - contagion_loss * (1.0 - c_def))
        next_def = jnp.maximum(c_def, (next_eq <= 0.02).astype(jnp.float32))
        return (next_eq, next_def, c_def), None

    (eq_after, def_after, _), _ = jax.lax.scan(cascade_round, (eq, curr_def, prev_def), None, length=3)

    # Bankruptcy workout / recapitalization: faster once acute Taiwan shock decays (avoids permanent 100% deadlock!)
    recap_prob = jnp.where(macro.taiwan_shock_intensity < 0.35, 0.14, 0.04) * jnp.where(spread_stress < 1.2, 1.0, 0.4)
    recap_mask = (jax.random.uniform(k2, shape=(graph.n_credit,)) < recap_prob) & (def_after > 0.5)
    credit_defaulted = jnp.where(recap_mask, 0.0, def_after)
    credit_equity = jnp.where(recap_mask, 0.50 * graph.credit_init_equity, eq_after)

    micro_default_rate = jnp.mean(credit_defaulted)
    neocloud_def_flags = credit_defaulted[: graph.n_neocloud]

    # =========================================================================
    # LAYER 2: HETEROGENEOUS ENTERPRISE ADOPTION & VENDOR DISRUPTION
    # =========================================================================
    sec_exp = SECTOR_AI_EXPOSURE[graph.ent_sector]
    sec_phys = SECTOR_PHYS_WEIGHT[graph.ent_sector]
    dig_cap = 0.55 * macro.cap_us_closed[CAP_AGENCY] + 0.45 * macro.cap_us_closed[CAP_CODE_MATH]
    phys_cap = macro.cap_us_closed[CAP_PHYS_WETLAB]
    firm_cap_val = (1.0 - sec_phys) * dig_cap + sec_phys * phys_cap

    # Firm ROI clears hurdle when capability utility exceeds firm-specific EY overhead
    firm_roi = (firm_cap_val * sec_exp) / jnp.maximum(0.6, p.enterprise_overhead_mult * graph.ent_overhead_factor * 0.40)
    vendor_down = neocloud_def_flags[graph.ent_neocloud_link]

    adopt_step = (
        0.055
        * jax.nn.sigmoid((firm_roi - 0.85) * 3.0)
        * (1.0 - 0.45 * vendor_down)
        * (1.0 - 0.25 * macro.public_backlash)
        * (1.0 - micro.ent_adopted)
    )
    ent_adopted = jnp.clip(micro.ent_adopted + adopt_step, 0.01, 0.98)

    # Firm distress from high credit spreads, vendor collapse, or falling behind AI-adopting sector peers
    sector_mean_adopt = jax.ops.segment_sum(ent_adopted, graph.ent_sector, NUM_SECTORS) / jnp.maximum(
        1.0, jax.ops.segment_sum(jnp.ones_like(ent_adopted), graph.ent_sector, NUM_SECTORS)
    )
    laggard_gap = jnp.maximum(0.0, sector_mean_adopt[graph.ent_sector] - ent_adopted)
    ent_distressed = jnp.clip(
        0.65 * micro.ent_distressed
        + 0.35 * (0.40 * vendor_down + 0.35 * laggard_gap + 0.25 * spread_stress / graph.ent_balance_resil),
        0.0,
        1.0,
    )

    # =========================================================================
    # LAYER 3: HETEROGENEOUS LABOR COHORTS & K-SHAPED GINI INEQUALITY
    # =========================================================================
    cohort_sec_adopt = sector_mean_adopt[graph.labor_sector]
    tier_sens = TIER_DISPLACEMENT_SENS[graph.labor_tier]
    # Entry-level & mid-routine face sharp displacement; senior AI-complemented workers gain wages!
    is_senior = (graph.labor_tier == 2).astype(jnp.float32)

    disp_pressure = (
        0.032
        * cohort_sec_adopt
        * tier_sens
        * (1.0 - 0.55 * graph.labor_ai_skill)
        * (1.0 - 0.35 * macro.demographic_pull)
    )
    rehire_rate = 0.025 * (1.0 + 0.35 * jnp.maximum(0.0, macro.gdp_ai_lift_pct)) * (1.0 - micro.labor_employed)
    labor_noise = jax.random.normal(k3, shape=micro.labor_employed.shape, dtype=jnp.float32) * 0.008
    labor_employed = jnp.clip(micro.labor_employed - disp_pressure + rehire_rate + labor_noise, 0.35, 0.99)

    # Real wage rate evolves smoothly (K-shaped): AI-complemented seniors gain productivity share,
    # displaced routine cohorts face wage compression; realized income scales linearly with current employment!
    wage_mult = (
        1.0
        + 0.018 * is_senior * cohort_sec_adopt * graph.labor_ai_skill
        - 0.015 * (1.0 - is_senior) * jnp.minimum(0.15, disp_pressure * 5.0)
        + 0.004 * jnp.clip(macro.gdp_ai_lift_pct, -1.5, 4.0)
    )
    labor_wage_rate = jnp.clip(micro.labor_wage_rate * wage_mult, 0.25, 6.0)
    # Instantaneous realized income (includes ~35% safety-net/part-time floor when unemployed)
    realized_income = labor_wage_rate * (0.35 + 0.65 * labor_employed)

    # K-shaped inequality stress = Gini coefficient + junior unemployment stress
    gini = _approx_gini(realized_income)
    junior_mask = (graph.labor_tier == 0).astype(jnp.float32)
    junior_unemp = jnp.sum((1.0 - labor_employed) * junior_mask) / jnp.maximum(1.0, jnp.sum(junior_mask))
    micro_gini_labor_stress = jnp.clip(0.65 * gini + 0.35 * junior_unemp, 0.0, 1.0)

    next_micro = MicroState(
        credit_equity=credit_equity,
        credit_defaulted=credit_defaulted,
        ent_adopted=ent_adopted,
        ent_distressed=ent_distressed,
        labor_employed=labor_employed,
        labor_wage_rate=labor_wage_rate,
    )
    return next_micro, (micro_default_rate, micro_gini_labor_stress)
