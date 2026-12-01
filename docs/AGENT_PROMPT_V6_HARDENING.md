# Agent Prompt: v6 Hardening of the AI Race Simulator

Copy everything below the line into a fresh coding agent session started at the repository root.

---

## Role and goal

You are working on `future-pred-mcts`, a JAX/GPU simulator of the global AI race. The flagship engine is `v5/`. An adversarial review and a literature review found that the engine is architecturally novel but not yet defensible. It has accounting leaks, results that are artifacts of how the model is built, error bars that leave out sources of uncertainty, and no tests of its dynamics.

Your goal is to produce **`v6/`**: a corrected, tested and honestly documented version of the engine that could support a methods or software paper (for example JOSS or JASSS).

You are **not** asked to make the forecasts "better" or more dramatic. You are asked to make them **correct, tested and transparent**. If a fix changes a headline number, that is expected. Report the change; do not tune it back.

## Ground rules

1. **Work on a new branch** `v6-hardening`. Copy `v5/` to `v6/` in your first commit and make every change in `v6/`. Leave `v5/` and `v5/results/` untouched as the historical baseline.
2. **Commit per task**, with a message that names the task ID (e.g. `T1.3: add DC power retirements`). Do not push, and do not open a PR unless asked.
3. **Every behaviour change needs a test** in `v6/tests/` (pytest). The tests must run on CPU (`JAX_PLATFORMS=cpu`) in under 5 minutes in total, using small presets (e.g. 64 envs, 8 rollouts, 4 quarters, where possible).
4. **Do not tune coefficients to recover old headline results.** Where a fix needs a new coefficient, choose a defensible value, document why in a comment and in `v6/CHANGES.md`, and expose it in `config.py`.
5. **Language discipline.** In code comments, docstrings, README and reports, remove marketing language ("decision-grade", "exact", "zero bias", "guarantees", "!"). Describe what the code does and its limits.
6. If Python, JAX or a GPU is unavailable, say so. Write the code and tests anyway, mark them as not executed in `v6/CHANGES.md`, and never claim a test passed without running it.
7. Keep a running log in `v6/CHANGES.md`. For each task record: what changed, why, the files and lines involved, tests added, and any effect on outputs observed in a smoke run.

## Context: key locations in v5 (line numbers approximate)

- Physics step: `v5/sfc_physics.py` `step_quarter` (from about line 112). Rewards are in `compute_agent_rewards` (about line 1078).
- Config, priors, initial states and historical data: `v5/config.py`. The Q4 2026 initial state is at about line 485; the hand-typed history is at about line 644.
- Calibration: `v5/calibration.py`. Agent training and NashConv: `v5/marl_selfplay.py`. Counterfactuals: `v5/counterfactuals.py`. Tails and fork tree: `v5/mcts_and_tails.py`. Sobol, GMM, PRIM and worldview IS: `v5/clustering_and_sobol.py`. Orchestration: `v5/run_v5.py`.
- Review findings: the adversarial review is summarised in this prompt. The literature review is in `exa-results/ai-race-sim-literature-2026-11-29.md`.

---

## Phase 1: Correctness fixes (do first, in order)

| ID | Problem (v5) | Required fix | Acceptance test |
|---|---|---|---|
| T1.1 | Debt only absorbs 85% of each funding gap (`ai_debt += 0.85 * q_fcf_gap`, about line 470). The rest disappears, and the $20B debt floor creates money. | Route 100% of the gap to debt, or to an explicit new equity/vendor-financing stock. Remove the floor or turn it into a tracked injection. | Identity test: change in liabilities equals funding gap minus repayments, to within 1e-4 relative error, every quarter. |
| T1.2 | `capex_action_mult` scales GPU shipments, GW commits and fab starts separately from capex (lines 343, 345, 389, 461). So spending can be decoupled from deliveries. | Physical outputs derive only from capex actually spent, divided by unit costs. Actions affect capex, not deliveries directly. | Test: at equal `capex_annual`, shipments do not depend on the finance agent's action. |
| T1.3 | `gw_energized` can never decrease. There are no retirements or cancellations, and new commits have a floor of 1.5 GW per quarter (lines 340–348). | Add retirements, with a configurable lifetime. Allow negative net additions under moratorium, credit freeze or war. Lower the commit floor to about 0, or justify the value you keep. | Test: under a sustained credit freeze plus moratorium, energized GW can fall. Under baseline conditions, GW grows. |
| T1.4 | Power opex is used in ROI but is missing from `hyperscaler_net_fcf` (line 69). | Make FCF, ROI and debt service use one consistent cost set. | Identity test across `compute_diagnostics` outputs. |
| T1.5 | The Taiwan frontier shock is counted more than once. `curr_net_train` includes `us_compute_avail` but `prev_net_train` does not, which creates a repeated growth penalty, and `base_drive` multiplies by it again (lines 574–576, 626). | Apply the compute loss once, as a level effect on effective compute. Compute previous and current values on a consistent basis. | Test: a constant compute-availability factor of 0.8 lowers capability growth only in the quarter it starts, not every quarter. |
| T1.6 | Action-specific reward terms remain, contrary to the "zero bribes" claim (lines 1098, 1112, 1130, 1156–1157). | Remove them, or replace each with a physical or economic mechanism in `step_quarter`. Document every remaining action-conditional term. | Grep-free test: rewards are a function of `(prev_state, next_state)` only, verified by passing permuted actions with identical states. |
| T1.7 | The end of the 40-quarter training horizon is treated as a true ending (`dones[-1]=1`, no bootstrap; `marl_selfplay.py` about line 377). | Treat it as a truncation and bootstrap from the critic value. Optionally train on randomized start quarters. | Test: GAE at the final step uses `gamma * V(s_T)`. |
| T1.8 | `catastrophic_failure` and `broad_agi_activated` change nothing in the world. They are read only by rewards. | Add explicit consequences, configurable and documented: catastrophe hits GDP, revenue, governance and backlash; AGI deployment boosts productivity and adoption. Also add a config switch to treat catastrophe as terminal. | Test: after a forced catastrophe, GDP lift and revenue fall relative to a paired run without it. |
| T1.9 | The policy what-if metrics omit catastrophe (`counterfactuals.py` about line 83). | Add `catastrophic_failure`, `capex_bust`, `treaty_strength` and `displacement_rate` to the counterfactual and fork-tree metrics. | The report table includes a catastrophe effect for every intervention. |
| T1.10 | Counterfactual error bars ignore training variance: intervention and control are fine-tuned once each, from different seeds. | Fine-tune both arms with K ≥ 3 paired seeds. Combine rollout bootstrap with between-seed variance. Report the placebo distribution and flag an effect as significant only if it exceeds the placebo spread. | Test with a no-op intervention: effects are not flagged significant in more than 10% of metrics. |
| T1.11 | The catastrophe trigger is a hard threshold (cyber ≥ 4.8 and alignment ≤ 0.28 means any cyber incident is catastrophic), and alignment erodes at a fixed rate every quarter. | Replace with a smooth hazard `h = f(capability margin over defense, alignment, governance)`. Make erosion depend on deployment rate, not a fixed 0.010 per quarter. Keep the old rule behind a flag for comparison. | Test: catastrophe probability is continuous in alignment, with no jump of more than 5x across a 0.02 change. Report the 5- vs 10-year catastrophe rate under both rules. |
| T1.12 | Small issues: the readiness threshold is 0.48 in code but 0.50 in the docs; the `rd_damp` branch is dead in hard mode; crisis hazards are active during 2023–26 calibration; `git_sha` is hardcoded to "uncommitted"; version labels mix v5.1 and v5.2. | Fix or document each. Record the real `git rev-parse HEAD` in all outputs. | Covered by small unit tests where applicable. |

## Phase 2: Validation infrastructure

| ID | Task | Details | Done when |
|---|---|---|---|
| T2.1 | **Accounting identity suite** | `v6/tests/test_sfc_identities.py`. Over 256 random parameter draws × 40 quarters × random actions, assert that every stock change equals its flows (debt, circular financing, GW pipeline conservation, GPU vintages, fab pipelines). | Passes on CPU. |
| T2.2 | **Parameter-recovery harness** | `v6/validation/param_recovery.py`. Draw a known θ from the prior, simulate the 16-quarter observable series with noise at the stated sigmas, run the SMC, and record coverage and bias per parameter. Repeat for N ≥ 20 true θ (a smaller N is allowed in a CPU smoke mode). | Writes `results/validation/param_recovery.json` with per-parameter 90% coverage, bias and shrinkage. Parameters with coverage below 70% or shrinkage above 0.9 are flagged `NOT_IDENTIFIED` and moved to the external/judgment group in config. |
| T2.3 | **Ablation switches** | Add flags to `config.py` and the CLI: `--no-rsi-boost`, `--no-paradigm-jumps`, `--no-ceiling-floor`, `--heuristic-agents` (replaces multi-agent RL with `qre_heuristic_policy`), `--no-micro`, `--legacy-catastrophe`. | The run produces `ablation_table.md`, with headline metrics per horizon for the full model and each ablation. |
| T2.4 | **Baseline forecasters** | `v6/validation/baselines.py`: no-change, linear trend, log-linear trend and AR(1) for each ledger series. | Backtest and ledger reports show model CRPS next to every baseline. |
| T2.5 | **Rare-event cross-check** | For each tail with a brute-force estimate between 0.5% and 5%, compare subset simulation with plain Monte Carlo (n ≥ 50k on GPU, smaller on CPU). | Discrepancy is reported. Flag if it exceeds 2 combined standard errors. |
| T2.6 | **Behavioural tests** | Replace the string-matching `scripts/verify_v5_static.mjs` with pytest checks: Taiwan rupture lowers US capability growth and raises the GDP drag; higher grid friction lowers GW; an export-control floor lowers China fab additions; a safety eval gate lowers capability growth. | All directional tests pass. Keep the JS verifier only for schema and line-ending checks. |
| T2.7 | **Regression snapshot** | A smoke-preset run with fixed seeds writes `v6/tests/snapshots/smoke.json`. A test fails when a headline metric moves by more than a tolerance, unless the snapshot is deliberately updated. | Present and passing. |

## Phase 3: Model improvements

| ID | Task | Details |
|---|---|---|
| T3.1 | **Sourced data layer** | Create `v6/data/` with CSVs plus `SOURCES.md`, one row per series per quarter with a citation URL, and a loader that replaces `HISTORICAL_QUARTERLY_SERIES`. Pin down units: AI-only vs total data-centre GW, IT vs facility power, Big-5 total vs AI capex. Anchors to reconcile: Epoch AI-only DC power (about 30 GW in Q4 2025); SemiAnalysis or LBNL build rates; IEA TWh; BIS Bulletin 140 and the IMF GFSR (Oct 2026) for capex and FCF. **Do not invent numbers.** Where a source cannot be retrieved, leave a clearly marked `TODO_SOURCE` with the current hand value. |
| T3.2 | **Measurable capability axes** | Add a documented mapping from each capability axis to an observable (e.g. code/math to SWE-bench Verified or the Epoch Capabilities Index; agency to METR 50% time horizon; cyber to Cybench), with a monotone transform in config. Restate the RSI and AGI thresholds in observable units in the docs and report. Add capability observables to the ledger. |
| T3.3 | **Initial-state uncertainty** | Start forecasts from the calibrated runs' Q16 end states, resampled per particle, instead of the single hand-set `initial_state_2026_q4()`. Keep the old mode behind a flag. |
| T3.4 | **Training-seed ensembles** | Train ≥ 3 seeds per behaviour type. Every forecast samples (behaviour type, seed). Report the between-seed spread for the headline metrics. |
| T3.5 | **Behaviour-type weights as an uncertain input** | Make the mixture weights a Dirichlet-distributed input. Include them in Sobol and PRIM. Report how much the headlines depend on them. |
| T3.6 | **Finance realism** | Add off-balance-sheet lease commitments and circular-financing contracts as stocks with maturity schedules. Replace the capex S-curve with an investment rule based on expected ROI, cost of capital and financing capacity, so continued growth is possible and not ruled out by construction. Document the calibration targets (BIS, IMF and LSEG paths about $1T in 2027). |
| T3.7 | **Structural variants** | Provide at least 2 alternative specifications for the most influential components: capability growth (no RSI boost vs RSI), the ceiling brake (logistic vs hard), and catastrophe (hazard vs threshold). Report results per variant and a model-averaged summary. |

## Phase 4: Strategic layer

| ID | Task | Details |
|---|---|---|
| T4.1 | **Stronger exploitability check** | Increase the best-response budget and use ≥ 3 restarts. Report the exploitability as a lower bound, with the BR method and budget stated. Remove the "PASS" wording; report the number and its normalisation. Normalise by a reward scale that does not depend on arbitrary constant offsets (e.g. the per-agent return range across random policies). |
| T4.2 | **PSRO option** | Implement policy-space response oracles (a meta-game over policy populations, solved by replicator dynamics or Nash) as an alternative to independent PPO, behind `--strategy-solver psro`. Compare the headlines with the IPPO results. |
| T4.3 | **Analytic benchmark reductions** | Build reduced 2-agent configurations whose equilibria are known. (a) Armstrong–Bostrom–Shulman: more teams or enmity means lower safety. (b) Stafford–Trager–Dafoe risk compensation. Test that the learning pipeline reproduces the directional results. |
| T4.4 | **Policy temperature** | Evaluate at the trained temperature and at a near-greedy temperature. Report how much of the outcome spread comes from action sampling noise. |

## Phase 5: Reporting and documentation

1. Rewrite `v6/README.md` and the auto-generated report template:
   - Separate **calibrated near-term outputs** (with backtest skill against the baselines) from **assumption-conditional scenarios** (long-horizon AGI, RSI, catastrophe), and label the latter as conditional.
   - Lead with the PRIM and CART conditional rules ("if X and Y, then outcome Z in N% of runs"), not unconditional percentages.
   - Show a parameter provenance table (fitted, anchored or judgment) and the parameter-recovery results.
   - Show the ablation table and the structural-variant table.
2. Produce `v6/CHANGES.md` (from the running log) and `v6/LIMITATIONS.md`, a frank list including what cannot be validated.
3. Update the top-level `README.md` to point to `v6/` as current, while keeping the v5 results as history.

## Final deliverable checklist (report back with this)

- [ ] Branch `v6-hardening` with one commit per task ID; nothing pushed.
- [ ] `pytest v6/tests` result (pass/fail counts, runtime), or an explicit "not executed: reason".
- [ ] Parameter-recovery summary: which of the 6 SMC parameters are identified.
- [ ] Ablation table: which headline results survive with the RSI boost, paradigm jumps, ceiling floor and multi-agent RL each switched off.
- [ ] Old (v5) vs new (v6) headline comparison, at least on the smoke preset, with an explanation of every change larger than 20%.
- [ ] A list of tasks not completed or only partly completed, with reasons.

Prioritise in this order: Phase 1, then T2.1–T2.3, then T2.4–T2.7, then Phase 3, then Phase 4. If time or compute runs out, stop at a phase boundary with everything committed and the checklist filled in honestly.
