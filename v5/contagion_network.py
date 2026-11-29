"""
Stage 3A: Eval-Only 20,000-Node Heterogeneous Micro-Contagion Network (v5.1 Post-Red-Team).

Red-Team Fixes Applied:
1. Heterogeneous Debt-Rollover Cliff: weights `macro.refinancing_cliff_stress` by node leverage
   and `credit_is_neocloud` so weak overleveraged neoclouds fail first and cascade via DebtRank
   into lenders, instead of tripping 100% of safe low-leverage lenders in lockstep!
2. Layer 2 Enterprise Churn: adds macro `recession_freeze` and `moratorium_drag` churn to
   `ent_adopted` (matching `sfc_physics.py` so Capex Bust does not grow monotonically!).
3. Layer 3 Proportional Employment Displacement: multiplies `disp_pressure` by `micro.labor_employed`
   so Capex Bust separates cleanly from Oligopoly Boom instead of aliasing junior unemployment at 59%!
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

SECTOR_AI_EXPOSURE = jnp.asarray([0.92, 0.80, 0.62, 0.55, 0.84, 0.45, 0.88, 0.58], dtype=jnp.float32)
SECTOR_OVERHEAD_MULT = jnp.asarray([0.70, 1.05, 1.45, 1.30, 1.15, 1.35, 0.75, 1.10], dtype=jnp.float32)
SECTOR_PHYS_WEIGHT = jnp.asarray([0.05, 0.05, 0.48, 0.72, 0.05, 0.45, 0.05, 0.55], dtype=jnp.float32)

TIER_DISPLACEMENT_SENS = jnp.asarray([1.55, 1.25, 0.40, 0.35], dtype=jnp.float32)
TIER_WAGE_BASE = jnp.asarray([0.75, 0.95, 1.85, 0.65], dtype=jnp.float32)


class StaticMicroGraph(NamedTuple):
    n_credit: int
    n_neocloud: int
    credit_nbr_idx: jnp.ndarray
    credit_nbr_weight: jnp.ndarray
    credit_init_equity: jnp.ndarray
    credit_leverage: jnp.ndarray
    credit_circular_beta: jnp.ndarray
    credit_is_neocloud: jnp.ndarray

    ent_sector: jnp.ndarray
    ent_neocloud_link: jnp.ndarray
    ent_overhead_factor: jnp.ndarray
    ent_balance_resil: jnp.ndarray

    labor_sector: jnp.ndarray
    labor_tier: jnp.ndarray
    labor_ai_skill: jnp.ndarray


class MicroState(NamedTuple):
    credit_equity: jnp.ndarray
    credit_defaulted: jnp.ndarray
    ent_adopted: jnp.ndarray
    ent_distressed: jnp.ndarray
    labor_employed: jnp.ndarray
    labor_wage_rate: jnp.ndarray


def build_static_micro_graph(key: jax.Array, total_nodes: int = 20000) -> StaticMicroGraph:
    n_neocloud = max(24, min(80, int(total_nodes * 0.004)))
    n_lender = max(60, min(200, int(total_nodes * 0.010)))
    n_credit = n_neocloud + n_lender
    rem = max(200, total_nodes - n_credit)
    n_ent = int(rem * 0.24)
    n_labor = rem - n_ent
    k_nbr = 12

    keys = jax.random.split(key, 10)

    # Systemic lenders (indices n_neocloud..n_credit-1) are the high-degree credit hubs;
    # fragile neoclouds (indices 0..n_neocloud-1) sit on the periphery. Sample WITHOUT replacement via Gumbel top-k!
    is_neo = (jnp.arange(n_credit) < n_neocloud).astype(jnp.float32)
    hub_rank = jnp.concatenate([
        jnp.arange(n_lender + 1, n_credit + 1, dtype=jnp.float32),
        jnp.arange(1, n_lender + 1, dtype=jnp.float32),
    ])
    hub_logits = -0.8 * jnp.log(hub_rank)
    u_g = jnp.clip(jax.random.uniform(keys[0], shape=(n_credit, n_credit), dtype=jnp.float32), 1e-6, 1.0 - 1e-6)
    gumbel = -jnp.log(-jnp.log(u_g))
    scores = jnp.where(jnp.eye(n_credit, dtype=jnp.bool_), -1e9, hub_logits[None, :] + gumbel)
    _, nbr_idx = jax.lax.top_k(scores, k_nbr)
    nbr_idx = nbr_idx.astype(jnp.int32)

    raw_w = jax.random.uniform(keys[1], shape=(n_credit, k_nbr), minval=0.02, maxval=0.14, dtype=jnp.float32)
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

    ent_sector = jax.random.randint(keys[6], shape=(n_ent,), minval=0, maxval=NUM_SECTORS, dtype=jnp.int32)
    ent_neo_link = jax.random.randint(keys[7], shape=(n_ent,), minval=0, maxval=n_neocloud, dtype=jnp.int32)
    ent_overhead = SECTOR_OVERHEAD_MULT[ent_sector] * jnp.exp(
        jax.random.normal(keys[8], shape=(n_ent,), dtype=jnp.float32) * 0.25
    )
    ent_resil = jnp.clip(1.0 + jax.random.normal(keys[9], shape=(n_ent,), dtype=jnp.float32) * 0.25, 0.35, 1.80)

    k_l1, k_l2, k_l3 = jax.random.split(jax.random.fold_in(key, 77), 3)
    labor_sector = jax.random.randint(k_l1, shape=(n_labor,), minval=0, maxval=NUM_SECTORS, dtype=jnp.int32)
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
        credit_is_neocloud=is_neo,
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
        ent_adopted=jnp.full((n_ent,), 0.14, dtype=jnp.float32),
        ent_distressed=jnp.zeros((n_ent,), dtype=jnp.float32),
        labor_employed=jnp.full((n_labor,), 0.96, dtype=jnp.float32),
        labor_wage_rate=TIER_WAGE_BASE[graph.labor_tier],
    )


def _approx_gini(incomes: jnp.ndarray) -> jnp.ndarray:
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
    k1, k2, k3 = jax.random.split(key, 3)
    d = compute_diagnostics(macro, p)

    # =========================================================================
    # LAYER 1: HETEROGENEOUS ROLLOVER CLIFF + 3-ROUND DEBT-RANK CASCADE
    # =========================================================================
    roi_deficit = jnp.maximum(0.0, 0.78 - d["roi_coverage"])
    spread_stress = jnp.maximum(0.0, macro.credit_spread_bps - 210.0) / 380.0
    rate_carry_drag = jnp.maximum(0.0, d["nominal_rf"] - 0.048) * 2.5
    circ_stress = (macro.circular_financing_stock / 1150.0) * roi_deficit
    idiosync = jax.random.normal(k1, shape=(graph.n_credit,), dtype=jnp.float32) * 0.040

    # Heterogeneous leverage- & neocloud-weighted rollover pressure:
    # Weak neoclouds hit the 0.36 cliff first and cascade into lenders; safe lenders stay insulated until contagion!
    node_rollover_pressure = (
        0.34 * macro.refinancing_cliff_stress * (0.48 + 0.72 * graph.credit_is_neocloud) * (graph.credit_leverage / 1.15)
        + 0.32 * (graph.credit_leverage / 1.35) * (roi_deficit + rate_carry_drag)
        + 0.24 * graph.credit_circular_beta * spread_stress
    )
    node_cliff_hit = jax.nn.sigmoid((node_rollover_pressure - 0.36) / 0.025)
    contract_void_loss = (0.16 + 0.18 * graph.credit_is_neocloud) * node_cliff_hit * graph.credit_circular_beta

    taiwan_credit_hit = (
        0.24 * macro.taiwan_frontier_shock * graph.credit_is_neocloud * graph.credit_circular_beta
        + 0.16 * macro.taiwan_trade_shock * (1.0 - 0.35 * graph.credit_is_neocloud) * graph.credit_leverage
    )

    pnl = (
        0.045 * jnp.clip(d["roi_coverage"] - 0.72, -0.5, 0.7)
        - 0.12 * graph.credit_leverage * (roi_deficit + spread_stress * 0.42 + rate_carry_drag * 0.35)
        - 0.10 * graph.credit_circular_beta * circ_stress
        - contract_void_loss
        - taiwan_credit_hit
        + idiosync
    )
    eq = jnp.clip(micro.credit_equity + pnl * (1.0 - micro.credit_defaulted), 0.0, 2.0)
    prev_def = micro.credit_defaulted
    curr_def = jnp.maximum(prev_def, (eq <= 0.02).astype(jnp.float32))

    def cascade_round(carry, _):
        c_eq, c_def, prev_round_def = carry
        newly_def = jnp.maximum(0.0, c_def - prev_round_def)
        nbr_new_def = newly_def[graph.credit_nbr_idx]
        firesale_mult = 1.0 + 0.30 * macro.refinancing_cliff_stress
        contagion_loss = firesale_mult * jnp.sum(graph.credit_nbr_weight * nbr_new_def, axis=-1)
        next_eq = jnp.maximum(0.0, c_eq - contagion_loss * (1.0 - c_def))
        next_def = jnp.maximum(c_def, (next_eq <= 0.02).astype(jnp.float32))
        return (next_eq, next_def, c_def), None

    (eq_after, def_after, _), _ = jax.lax.scan(cascade_round, (eq, curr_def, prev_def), None, length=3)

    acute_taiwan = jnp.maximum(macro.taiwan_frontier_shock, macro.taiwan_trade_shock)
    recap_prob = (
        jnp.where(acute_taiwan < 0.35, 0.14, 0.04)
        * jnp.where(spread_stress < 1.2, 1.0, 0.45)
        * (1.0 - 0.55 * macro.refinancing_cliff_stress)
    )
    recap_mask = (jax.random.uniform(k2, shape=(graph.n_credit,)) < recap_prob) & (def_after > 0.5)
    credit_defaulted = jnp.where(recap_mask, 0.0, def_after)
    credit_equity = jnp.where(recap_mask, 0.50 * graph.credit_init_equity, eq_after)

    micro_default_rate = jnp.mean(credit_defaulted)
    neocloud_def_flags = credit_defaulted[: graph.n_neocloud]

    # =========================================================================
    # LAYER 2: HETEROGENEOUS ENTERPRISE ADOPTION + RECESSION/MORATORIUM CHURN
    # =========================================================================
    sec_exp = SECTOR_AI_EXPOSURE[graph.ent_sector]
    sec_phys = SECTOR_PHYS_WEIGHT[graph.ent_sector]
    dig_cap = 0.55 * macro.cap_us_closed[CAP_AGENCY] + 0.45 * macro.cap_us_closed[CAP_CODE_MATH]
    phys_cap = macro.cap_us_closed[CAP_PHYS_WETLAB]
    firm_cap_val = (1.0 - sec_phys) * dig_cap + sec_phys * phys_cap

    open_diffusion_relief = 1.0 - 0.18 * jax.nn.sigmoid((0.45 - d["us_open_gap"]) * 5.0)
    firm_roi = (firm_cap_val * sec_exp) / jnp.maximum(
        0.55, p.enterprise_overhead_mult * graph.ent_overhead_factor * 0.38 * open_diffusion_relief
    )
    vendor_down = neocloud_def_flags[graph.ent_neocloud_link]

    adopt_step = (
        0.048
        * jax.nn.sigmoid((firm_roi - 0.85) * 3.0)
        * (1.0 - 0.45 * vendor_down)
        * (1.0 - 0.25 * macro.public_backlash)
        * (1.0 - micro.ent_adopted)
    )
    # Symmetrical Layer 2 pilot churn under recession / credit freeze / regulatory moratorium
    # (matches macro `sfc_physics.py` recession_freeze + moratorium_drag!)
    recession_freeze = (
        jnp.maximum(0.0, -macro.macro_output_gap - 0.015) * 0.85
        + jnp.maximum(0.0, macro.credit_spread_bps - 420.0) / 12000.0
    )
    ent_churn = (
        0.012 * jnp.maximum(0.0, 0.72 - firm_roi)
        + 0.030 * jnp.maximum(0.0, macro.public_backlash - 0.65)
        + 0.025 * jnp.maximum(0.0, macro.governance_bindingness - 0.72)
        + 0.025 * vendor_down
        + 0.018 * macro.refinancing_cliff_stress
        + recession_freeze
    ) * micro.ent_adopted
    ent_adopted = jnp.clip(micro.ent_adopted + adopt_step - ent_churn, 0.01, 0.98)

    sector_mean_adopt = jax.ops.segment_sum(ent_adopted, graph.ent_sector, NUM_SECTORS) / jnp.maximum(
        1.0, jax.ops.segment_sum(jnp.ones_like(ent_adopted), graph.ent_sector, NUM_SECTORS)
    )
    laggard_gap = jnp.maximum(0.0, sector_mean_adopt[graph.ent_sector] - ent_adopted)
    ent_distressed = jnp.clip(
        0.65 * micro.ent_distressed
        + 0.35 * (0.40 * vendor_down + 0.35 * laggard_gap + 0.25 * (spread_stress + 0.4 * macro.taiwan_trade_shock) / graph.ent_balance_resil),
        0.0,
        1.0,
    )

    # =========================================================================
    # LAYER 3: PROPORTIONAL LABOR DISPLACEMENT & MARKET-STRUCTURE K-GINI
    # =========================================================================
    cohort_sec_adopt = sector_mean_adopt[graph.labor_sector]
    tier_sens = TIER_DISPLACEMENT_SENS[graph.labor_tier]
    is_senior = (graph.labor_tier == 2).astype(jnp.float32)
    is_junior = (graph.labor_tier == 0).astype(jnp.float32)

    oligopoly_rent_idx = jax.nn.sigmoid((d["us_open_gap"] - 0.38) * 5.0) * jnp.clip(macro.ai_revenue_annual / 650.0, 0.2, 2.0)
    open_broad_idx = jax.nn.sigmoid((0.35 - d["us_open_gap"]) * 5.0)
    bust_stress_idx = jnp.clip(macro.refinancing_cliff_stress + 1.4 * micro_default_rate, 0.0, 1.5)
    transfer_floor = jnp.clip(0.32 + 0.26 * macro.governance_bindingness + 0.12 * macro.public_backlash, 0.30, 0.65)

    # Proportional to `micro.labor_employed` so CapexBust doesn't saturate junior unemployment at 59%!
    disp_pressure = (
        0.022
        * p.labor_displacement_elasticity
        * cohort_sec_adopt
        * tier_sens
        * (1.0 - 0.55 * graph.labor_ai_skill)
        * (1.0 - 0.32 * macro.demographic_pull)
        * (1.0 + 0.22 * bust_stress_idx * is_junior - 0.15 * open_broad_idx)
        * micro.labor_employed
    )
    rehire_rate = (
        0.036
        * (1.0 + 0.38 * jnp.maximum(0.0, macro.gdp_ai_lift_pct) + 0.25 * open_broad_idx - 0.35 * jnp.minimum(1.0, bust_stress_idx))
        * (1.0 - micro.labor_employed)
    )
    labor_noise = jax.random.normal(k3, shape=micro.labor_employed.shape, dtype=jnp.float32) * 0.008
    labor_employed = jnp.clip(micro.labor_employed - disp_pressure + rehire_rate + labor_noise, 0.40, 0.99)

    senior_gain = (0.014 + 0.024 * oligopoly_rent_idx - 0.018 * bust_stress_idx) * cohort_sec_adopt * graph.labor_ai_skill
    nonsenior_shift = (
        0.010 * open_broad_idx * cohort_sec_adopt
        - (0.012 + 0.012 * oligopoly_rent_idx) * jnp.minimum(0.16, disp_pressure * 5.0)
    )
    wage_mult = (
        1.0
        + is_senior * senior_gain
        + (1.0 - is_senior) * nonsenior_shift
        + 0.004 * jnp.clip(macro.gdp_ai_lift_pct, -1.5, 4.0)
    )
    labor_wage_rate = jnp.clip(micro.labor_wage_rate * wage_mult, 0.25, 6.5)

    realized_income = labor_wage_rate * (transfer_floor + (1.0 - transfer_floor) * labor_employed)

    gini = _approx_gini(realized_income)
    junior_unemp = jnp.sum((1.0 - labor_employed) * is_junior) / jnp.maximum(1.0, jnp.sum(is_junior))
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
