# v5.4 Change Log

Branch: `v5.4-hardening` (from `main` at `6732b0c`, v5.3). Version string: `ENGINE_VERSION = "v5.4"` in `config.py`.

## Status

- **The code has not been executed.** The machine these changes were made on has no Python or JAX. All edits were made by reading the code and checked with the static verifier only.
- `node scripts/verify_v5_static.mjs` passes (0 errors).
- The new pytest suite (`v5/tests/`), the updated `scripts/test_v5_physics.py`, the parameter-recovery harness and the full preset all still need to be run on the GPU VM. Commands are in the last section.
- **`v5/results/` still holds v5.3 outputs.** They are stale until the full preset is re-run. The README carries a warning to that effect.
- Line numbers below refer to this branch and are approximate.

## Why these changes

The review of v5.3 left one major problem and several smaller ones:

1. **The trained agents did not reproduce history.** When the agents were rolled over 2022–2026, Q4-2026 capex came out at about $92B against an actual $800B, and revenue at $84B against $245B. Every forecast was driven by agents whose behaviour contradicts history.
2. **Catastrophe effects were permanent and compounding.** After a catastrophe, capex kept falling 28% per quarter, training stayed 72% lower, and spreads stayed 420 bps higher, forever.
3. **Leftover issues claimed as fixed:**
   - Choosing a credit freeze cut revenue by 10% directly.
   - The regulator's reward still contained action-specific terms.
   - A $20B debt floor created money.
   - Initial-state spread was shrunk by an arbitrary 0.65 factor, and capital stocks didn't match the sampled capex.
   - Counterfactual confidence intervals mixed behaviour-type differences with training noise.
4. **Missing validation:** no parameter-recovery test, no ablations, no simple baselines, and no cross-check of the rare-event estimates.
5. **Overstated documentation:** the calibration data were described as "cited", but carry no per-value citations.

---

## 1. Physics and rewards (`sfc_physics.py`)

| # | Change | Why | Where |
|---|---|---|---|
| 1.1 | **New state `catastrophe_shock`.** It jumps to 1 when a catastrophe triggers and decays by `CATASTROPHE_SHOCK_DECAY` (0.88) each quarter. All economic and training effects now scale with this decaying shock, not with the permanent flag: output gap, refinancing index, construction completion, DC retirements, new GW commitments, allied fab starts, credit spread, capex growth, revenue, training moratorium, GDP and backlash. `catastrophic_failure` stays an absorbing "ever happened" flag, used for counting and for two small permanent effects (1.2, 1.3). | v5.3 applied every post-catastrophe penalty forever, so capex fell 28% per quarter indefinitely and the economy never recovered. A recovering shock is the standard way to model a disaster impulse. Setting decay to 1.0 reproduces v5.3. | Shock update at ~line 847; uses at lines 158, 240, 350, 357, 363, 412, 435, 458, 561, 659, 904, 914, 927 |
| 1.2 | **Capex pullback during a catastrophe reduced from −28% to −10% per quarter at peak shock.** Cumulative impact is now about −57%, versus near-total collapse before. | With a decaying shock, −28% per quarter would still cut capex about 93%. −10% gives a severe but recoverable contraction. This is a judgement value. | line 458 |
| 1.3 | **Training moratorium split** into −72% × shock (transient) and −15% × flag (permanent). Governance tightening split into +0.25 × shock and +0.20 × flag. | A catastrophe should leave lasting oversight even after the acute response fades. | lines 659–661, 927–928 |
| 1.4 | **Removed the direct revenue hit from a credit freeze** (`× (1 − 0.10·a_fin[3])`). | A hyperscaler deleveraging doesn't change what customers pay. A freeze still affects revenue through lower capex, a smaller fleet and lower serving capacity. The +110 bps spread signal and the −2% take-or-pay write-down remain; they are documented, physically motivated costs. | line 562 |
| 1.5 | **Removed the $20B debt floor.** Debt is now clipped at 0, and repayment is capped at debt plus new borrowing, so `Δdebt = gap − repayment` holds exactly. | The floor injected money whenever repayments exceeded the stock, breaking stock-flow consistency. | line 499 |
| 1.6 | **Regulator reward no longer depends on actions.** The two action-specific political terms are replaced by a state-based cost: −0.30 × \|governance bindingness − preferred level\|, where the preferred level is 0.35 − 0.30 × political stance. | v5.3 claimed rewards were functions of state only, but the regulator's reward still checked which action was chosen. All seven rewards now depend only on (previous state, next state). | line 1218 |
| 1.7 | **Ablation switches** (`MODEL_SWITCHES` in config): `rsi_boost`, `paradigm_jumps`, `rsi_ceiling_floor`. | Shows whether the headline AGI, RSI and catastrophe numbers come from these built-in mechanisms (the titotal / Thorstad critique). | lines 619, 630, 673 |
| 1.8 | **`qre_heuristic_logits()` split out** from `qre_heuristic_policy()`, with identical behaviour. | Agent training needs the heuristic's action probabilities to use it as a behaviour prior (section 3). | line 1261 |

## 2. Configuration (`config.py`)

| # | Change | Why | Where |
|---|---|---|---|
| 2.1 | `ENGINE_VERSION = "v5.4"` | Version labelling | line 17 |
| 2.2 | `MODEL_SWITCHES` dictionary | Ablation study (1.7) | line 26 |
| 2.3 | `CATASTROPHE_SHOCK_DECAY = 0.88` (half-life about 5.4 quarters) | 1.1; judgement value, documented as such | line 34 |
| 2.4 | `INIT_STATE_DISPERSION_SCALE = 1.0` (was a hard-coded 0.65) | The 0.65 shrink of calibrated spread had no justification (4.1) | line 38 |
| 2.5 | `BEHAVIOR_PRIOR_KL_START = 0.30`, `BEHAVIOR_PRIOR_KL_END = 0.05` | Strength of the behaviour prior (section 3) | line 45 |
| 2.6 | `CONTINUITY_MIN_TARGETS_IN_BAND = 6`, `CONTINUITY_MAX_ABS_LOG_RATIO = 0.35` | Pass/fail gate for the history-consistency check (4.3) | line 50 |
| 2.7 | `MARL_HISTORICAL_EPISODE_EVERY = 4` | Agents also train on 2022–2026 episodes (3.3) | line 55 |
| 2.8 | New `MacroState` field `catastrophe_shock`, set to 0 in both initial states. `MacroState` now has 69 fields. | 1.1 | line 517 |
| 2.9 | Preset key `marl_seeds_per_archetype`: smoke 1, fast 1, **full 2** | Separates training noise from behaviour-type differences in counterfactual intervals (5.1) | ~lines 742, 764, 790 |

## 3. Agent training (`marl_selfplay.py`): fixing history consistency

| # | Change | Why | Where |
|---|---|---|---|
| 3.1 | `RolloutBatch.prior_logits`. Each rollout step also records the QRE heuristic's logits at the visited states. | Inputs for the behaviour prior | lines 135, 394 |
| 3.2 | **Behaviour-prior KL in the PPO loss:** `loss += coef × KL(π ‖ π_heuristic)`. The coefficient anneals linearly from 0.30 to 0.05 over training. PPO returns the measured prior KL as a sixth diagnostic. | Main fix for the continuity failure. Stage 1 calibrates the world under the heuristic's behaviour. The prior starts the agents close to that historically consistent behaviour, and they move away only where their rewards justify it. This regularisation is standard in practice (e.g. KL to a reference policy in RLHF). | lines 445, 501 |
| 3.3 | **Historical training episodes.** Every 4 PPO updates, one extra update runs on Q4-2022 → Q4-2026 episodes in `historical_mode`, with a quarter of the environments. | In v5.3 the agents never saw 2022–2026 states during training, yet were checked against them. | line 588 |
| 3.4 | `_collect_marl_rollouts_jit` takes a static `historical_mode` flag. | Needed for 3.3 | line 365 |
| 3.5 | **Several training seeds per behaviour type:** `train_marl_population(..., seeds_per_archetype)`. Population member *i* has behaviour type `i % n_archetypes` and replicate `i // n_archetypes`. Logs record both. | In v5.3 each "seed" was a different behaviour type, so seed-clustered intervals mixed behaviour differences with training noise. | line 649 |
| 3.6 | Fine-tuning for counterfactuals uses a fixed prior at its end value (0.05), no historical episodes, and the correct behaviour type per member (`n_archetypes`). | Restarting the prior at 0.30 would pull trained policies back toward the heuristic and inflate placebo drift. The behaviour-type mapping must match the new population layout. | line 724 |

**Not guaranteed:** whether 3.2–3.3 bring the agents within the continuity gate (4.3) has to be checked on the VM. If the gate still fails, raise `BEHAVIOR_PRIOR_KL_END` (e.g. 0.10–0.15) or lower `MARL_HISTORICAL_EPISODE_EVERY` (e.g. 2). The gate status is printed and written to the report either way.

## 4. Calibration and diagnostics (`calibration.py`)

| # | Change | Why | Where |
|---|---|---|---|
| 4.1 | The initial-state sampler uses `INIT_STATE_DISPERSION_SCALE` instead of 0.65. It also **scales GPU vintages and the GW construction pipeline with each sampled capex level.** | Sampled states previously combined, say, $1,000B capex with the fleet and pipeline built for $800B. | lines 768, 787 |
| 4.2 | `log_likelihood_timeseries` and `_run_single_smc_chain` accept optional `obs_targets`. Default behaviour is unchanged. | Lets the parameter-recovery harness calibrate against synthetic data. | line 208 |
| 4.3 | **History-consistency gate.** The 2022–2026 check now also reports log(median/target) for capex, revenue and GW. It gives `CONSISTENT` only if at least 6 of 7 targets are inside the band **and** capex and revenue medians are within e^±0.35 of target. Otherwise it reports `INCONSISTENT_WITH_HISTORY`. | v5.3 reported "4/7 inside the 90% band", which hid a 9x capex miss. | line 882 |
| 4.4 | **Extra backtest baselines:** CRPS skill against a no-change random walk and a random walk with drift (step SD from training differences), alongside the existing linear trend. Adds `_gaussian_crps()`. | A model should beat simple baselines, not just a straight line (FRI / Metaculus practice). | lines 642, 718 |

## 5. Counterfactuals (`counterfactuals.py`)

| # | Change | Why | Where |
|---|---|---|---|
| 5.1 | With more than one seed per behaviour type, `_seed_clustered_bootstrap_ci90` **resamples seeds within each behaviour type** and averages types with fixed equal weights. With one seed per type it falls back to the v5.3 behaviour and says so in the docstring. | Intervals now reflect training noise and rollout noise, not differences between behaviour types, which are a modelling choice. | line 106 |
| 5.2 | `run_equilibrium_do_counterfactuals(..., n_archetypes)` passes the behaviour-type count through to fine-tuning and the bootstrap. | Supports 3.5 and 5.1 | line 209 |

## 6. Orchestration and reporting (`run_v5.py`, `ledger_and_explorer.py`)

| # | Change | Why | Where |
|---|---|---|---|
| 6.1 | **`--ablate rsi_boost,paradigm_jumps,rsi_ceiling_floor`** and **`--heuristic-agents`** flags. Switches are applied before anything is compiled. Ablation runs write to `results/<worldview>__ablate_<tags>/`, reuse the full-model run's calibration outputs, and, with `--stage eval`, reuse its trained policies (a fixed-policy ablation, recorded in the report). | Ablation study | line 497 |
| 6.2 | `use_heuristic_agents` option in the main forecast sweep. | Tests whether the learned strategic layer changes the headlines | line 117 |
| 6.3 | **Rare-event cross-check:** subset-simulation estimates for catastrophe and Taiwan are compared with the direct Monte Carlo rate from the main sweep (z-score, AGREE/DISAGREE). It's added to the JSON and the report. | Validates the subset-simulation estimator (Au & Beck practice) | line 285 |
| 6.4 | The report shows the continuity gate and an ablation banner. The CLI description no longer says "Decision-Grade". | Honest reporting | line 386 |
| 6.5 | Training uses `seeds_per_archetype` from the preset; counterfactuals receive `n_archetypes`. | 3.5, 5.1 | lines 636, 790 |
| 6.6 | The ledger's git SHA reads the `GIT_SHA` environment variable first. | VM runs from a copied directory recorded `unknown` | `ledger_and_explorer.py` line 58 |

## 7. Validation tooling (new files)

| File | What it does |
|---|---|
| `v5/validation/param_recovery.py` | Parameter-recovery test (Platt 2020). Draws a known parameter set, simulates 2022–2026 with process noise plus observation noise, re-runs the SMC, and reports per-parameter 90% coverage, bias and posterior/prior SD ratio. Flags `NOT_IDENTIFIED` if coverage < 0.70 or SD ratio > 0.90. Writes `results/validation/param_recovery.{json,md}`. |
| `scripts/compare_ablations.py` | Collects the full-model and every ablation run for a worldview into `results/<worldview>__ablation_table.md`. |
| `v5/tests/conftest.py`, `v5/tests/test_v54_invariants.py` | 14 pytest test cases on CPU: exact debt identity over 32 random parameter draws × 6 quarters; queue conservation; catastrophe shock decay and bounded capex damage; rewards independent of actions; no direct freeze revenue penalty; both ablation switches; heuristic logits; behaviour-prior KL lowers divergence from the heuristic; stratified bootstrap excludes behaviour-type spread; known CRPS value; initial-state stock consistency; recovery data generator. |
| `scripts/test_v5_physics.py` (updated) | The catastrophe test now sets `catastrophe_shock`, and its capex assertion matches the new −10% coefficient. |
| `scripts/verify_v5_static.mjs` (updated) | Expects 69 `MacroState` fields. Adds guards for the prior logits, action-free rewards and the presence of the test suite. Also syntax-checks `v5/tests`, `v5/validation` and `compare_ablations.py`. |
| `v5/requirements.txt` | Adds `pytest>=7.4`. |

## 8. Documentation

- `v5/data/SOURCES.md`: warning that the CSV values are the author's estimates, identical to the old hard-coded series, with **no per-value citations yet**.
- `README.md`: warning that the code is v5.4 but the results are v5.3 and stale. "Cited 2022–2026 historical dataset" corrected to "documented (not yet per-value cited)".

## 9. Known limitations not addressed in v5.4

- **Data sourcing.** The calibration values still need real per-quarter citations. That needs actual filings and reports; values were not invented.
- **Several hand-tuned v5.3 values remain:** refinancing-cliff centre and width, leverage gate, serving-capacity coefficient 3.9, `core_fcf` anchors, fine-tuning learning rate 1.2e-4. They are judgement values to document or source, not bugs.
- **Fork tree, subset simulation and Sobol still start from the fixed Q4-2026 anchor**, not the sampled initial-state pool, so they are slightly inconsistent with the main sweep. The rare-event cross-check makes this visible.
- **The exploitability check is still an RL lower bound** with a pass/fail gate. No PSRO or benchmark-game reductions yet.
- **Capability indices are not yet mapped to external benchmarks** (METR, SWE-bench, ECI).
- **Behaviour-type mixture weights** are still a fixed equal 20% each, not treated as uncertain.
- **Compute cost:** the full preset now trains 10 population members instead of 5, adds historical updates, and fine-tunes 10 members per counterfactual arm. Expect roughly twice the previous ~11-minute runtime on an L4.

---

## How to run on the VM

From the repo root, with the environment active:

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export GIT_SHA=$(git rev-parse --short HEAD)

# 1. Static and unit checks
node scripts/verify_v5_static.mjs
JAX_PLATFORMS=cpu pytest v5/tests -q
JAX_PLATFORMS=cpu python scripts/test_v5_physics.py

# 2. Smoke run end to end (catches integration errors fast)
cd v5 && python -u run_v5.py --preset smoke && cd ..

# 3. Full production run (full model)
cd v5 && python -u run_v5.py --preset full --worldview empirical_baseline && cd ..

# 4. Ablations (reuse the full run's calibration and policies)
cd v5
python -u run_v5.py --preset full --stage eval --ablate rsi_boost
python -u run_v5.py --preset full --stage eval --ablate paradigm_jumps
python -u run_v5.py --preset full --stage eval --ablate rsi_ceiling_floor
python -u run_v5.py --preset full --stage eval --heuristic-agents
cd ..
python scripts/compare_ablations.py --worldview empirical_baseline

# 5. Parameter recovery (about 20 SMC calibrations; takes a while on GPU)
cd v5 && python -u validation/param_recovery.py --trials 20 --particles 1024 --smc-steps 10 && cd ..
```

**Outputs to check:**
- The Stage 2B line in the console and report: gate status and log-ratios.
- `v5/results/empirical_baseline/v5_emergent_report.md`
- `v5/results/empirical_baseline__ablation_table.md`
- `v5/results/validation/param_recovery.md`
- Any test failures.
