# Literature review: is there anything like the AI race simulator?

Date: 2026-11-29. Method: 7 parallel Exa research agents, 542 search results reviewed, plus full-text fetches of the key sources.

**Reading-depth caveat.** Exa's fetch tool truncated pages at about 6,000–14,000 characters. These sources were read in full or almost in full: Armstrong et al. 2013, Emery-Xu et al. 2024, Stafford et al. 2022, Han et al. 2021, Pindyck 2017, Lempert et al. 2008, Fagiolo et al. 2017, ten Broeke et al. 2016, the AI Economist (Zheng et al. 2022), Epoch/EPRI 2025 and RAND RRA3572-1. Everything else was read in part (methods sections and early chapters), and some only through search excerpts; this is marked per source below.

**Verification caveat.** Many 2025–2026 sources (arXiv 2610/2611 preprints, SemiAnalysis Oct 2026, BIS Bulletin 140, IMF GFSR Oct 2026, the RAND 2026 reports, the AI Futures Nov 2026 update) postdate my training data. I could not check them independently. Verify any figure before citing it.

---

## 1. Verdict

No public project integrates everything this engine does:

- (a) a quarterly macro, finance, compute, power and chip model;
- (b) strategic actors with learned or searched policies;
- (c) Bayesian calibration to recent data;
- (d) Monte Carlo forecasts of AGI, Taiwan and catastrophe;
- (e) policy counterfactuals.

The integration is novel. Every component exists elsewhere, usually in a more mature and better-validated form.

| Component | Best existing reference | Maturity versus the simulator |
|---|---|---|
| (a) Compute and growth macro | Epoch **GATE** (arXiv 2503.04941); Davidson **Full Takeoff Model** (takeoffspeeds.com) | More theoretically grounded. GATE is uncalibrated; the FTM calibrates only its R&D elasticities |
| (a) Power and DC supply | Epoch/EPRI 2025; RAND RRA3572-1; LBNL 2024; IEA Energy & AI; SemiAnalysis DC model | Far better data grounding |
| (a) AI financing and credit | BIS Bulletin 140 and WP 1367; IMF GFSR Oct 2026 | Empirical, no simulator |
| (b) Strategic actors | Game theory: Armstrong 2013, Emery-Xu 2024, Stafford 2022, Han 2021, Jensen 2023. Search/LLM actors: Scenario Lab (MCTS), GovSim, the FAccT 2024 escalation study, the EA Forum AGI multi-agent sim | Analytic results are far more interpretable. Nobody uses MARL over a compute-economy state |
| (c) Calibration | Essentially absent across the field | The simulator is ahead in ambition, but see Platt 2020 below |
| (d) Monte Carlo milestone forecasts | **AI Futures Model** (AI 2027), Davidson FTM, Metaculus, FRI XPT | Comparable structure; they are explicit about which parameters are guesses |
| (e) Policy counterfactuals | AI Policy Simulator (ai-policy-simulator.vercel.app), SimuGov, RAND Breakwater, the AI Economist | Similar, and similarly hard to validate |

**Nearest neighbours** (closeness on a 1–5 scale):

| Project | Closeness | What it has | What it lacks |
|---|---:|---|---|
| AI Policy Simulator (jaebooker, 2026) | 4 | Rule-based quarterly actors, Monte Carlo, policy levers | Real macro and calibration |
| AI Futures Model (github.com/AI-Futures-Project/aifm-public) | 3 | Monte Carlo milestones with partial calibration | Actors and macro finance |
| GATE | 3 | — | — |
| Scenario Lab (YSLAB-ai, MIT) | 3 | Closest to the MCTS-over-actors idea | Applied to interstate crises, not AI compute |
| arXiv 2611.04266, "Prizes, Shared Hazard, and the Speed of Frontier AI" (2026) | — | Three racing labs, a hazard externality, calibrated to an AI Futures timeline | Only snippets were read |

---

## 2. Sources by area

### 2.1 Takeoff and growth models

| Source | Method | Calibration and validation | Headline | Read |
|---|---|---|---|---|
| GATE, Epoch 2025 | Semi-endogenous growth, CES tasks, social-planner optimal control | None to data; "predictions conditional/qualitative" | Explosive growth near full automation | partial |
| Davidson FTM, Open Phil 2023 | Semi-endogenous growth plus 10k Monte Carlo over judgment ranges | R&D elasticities fitted; the rest is judgment | 20%→100% automation takes median about 3 yr (P10–P90 0.8–11 yr) | partial |
| Erdil & Besiroglu 2023 | Analytic review | Bloom et al. elasticities | About 50% chance of explosive growth this century, conditional on automation | partial |
| Korinek & Suh, NBER 2024 | Task-complexity scenarios | Business-as-usual fitted to the past century | Wages collapse before full automation | partial |
| Trammell & Korinek, ARE 2026 | Synthesis | No probabilities given | Full production automation robustly raises growth | partial |
| AI Futures Model (Dec 2025, Nov 2026) | Monte Carlo over parameters plus manual adjustment | "Some empirically grounded, rest intuitive guesses" | SAR median about 2032 (Dec 2025); Nov 2026: authors expect SAR in 2027 | partial |
| RAND "Decisive Economic Advantage" (RRA4444-1) | Two-economy race, stratified Monte Carlo over about 4k trajectories | — | Closest to the simulator's geopolitics | snippet |

### 2.2 Game-theoretic, evolutionary and agent-based race models

| Source | Model | Key finding relevant to the simulator | Read |
|---|---|---|---|
| Armstrong, Bostrom, Shulman 2013 | n teams, safety-vs-capability Nash, 3 information regimes | More teams and enmity mean more risk; public information can raise risk | full |
| Emery-Xu, Park, Trager, JCR 2024 | 2-state contest, decisiveness m | Risk rises with decisiveness; no information is safest | full |
| Stafford, Trager, Dafoe 2022 | Stochastic knowledge-gap game | **Risk compensation:** safety investment can *raise* risk; desperate laggards are dangerous | full |
| Han et al., PLOS One 2021 (and 2021/2022 follow-ups) | Evolutionary game theory with punishment or reward | Punishment over-regulates; rewards or commitments avoid it | full |
| Jensen, Emery-Xu, Trager 2023 | Compute split between safety and performance | Compute-price policy is safety-promoting only if performance scales faster than safety | abstract |
| Naudé & Dimitri 2020 | All-pay contest | Only the strongest team enters | snippet |
| GovSim, NeurIPS 2024 | LLM commons benchmark | 43 of 45 runs collapse the resource | partial |
| FAccT 2024 LLM escalation | 8 LLM nation agents | All models escalate | partial |
| MTAIR 2022 | Qualitative crux map | — | abstract |

None of these models is calibrated to data.

### 2.3 Scenarios, wargames and structured forecasts

| Source | Type | Numbers | Read |
|---|---|---|---|
| AI 2027 plus supplements | Narrative plus quantitative timelines and takeoff | SC Mar 2027; ASI Dec 2027 in the racing ending | partial |
| FRI XPT (Karger et al. 2023) | Elicitation tournament | AI extinction by 2100: 0.38% (superforecasters) vs 3% (experts); catastrophe 9% vs 20% | partial |
| Intelligence Rising (arXiv 2410.03092) | 43 human-played games | Qualitative; weight theft near-universal; Taiwan "not determinative" | partial |
| RAND Day-After-AGI series; Breakwater; RRA4692-1 state of the field | Wargames and review | "Forecasts function like scenarios"; definitions shift AGI dates by decades | partial |
| Epoch "AI in 2030" | Trend plus bottleneck analysis | 2e29 FLOP feasible by 2030 | partial |
| Situational Awareness | Count-the-OOMs | AGI by 2027 | snippet |
| Metaculus Q5121 | Crowd | Strong-AGI median about 2030 (IQR about 2028–2036); check the live page | snippet |
| GOV.UK AI Scenarios 2030; CNAS; CSIS Red Kraken | Scenario sets and tabletop exercises | Explicitly "not predictive" | snippet |

### 2.4 Compute, power, chips and financing: checks on the simulator's anchors

| Anchor in the simulator | Literature | Assessment |
|---|---|---|
| 105 GW energized, Q4 2026 | Epoch: AI-only DC power about 30 GW in Q4 2025; SemiAnalysis: about +25 GW added ex-China in 2026; IEA 485 TWh (2025) means about 55 GW average load | Plausible only as **total** DC capacity, not AI-only. The code bills "AI-attributable" power as GW − 40, which is consistent with a total figure. The README calls it AI/DC power, so the definition needs to be pinned down |
| 130 GW (Q4 2027) and 160 GW (Q4 2028) | SemiAnalysis: about 51 GW of ex-China additions in 2027 (bear case about 25 GW); RAND: 68 GW of AI-only demand by 2027 | The 2027 figure sits at the **bear case**. Defensible as a digestion scenario, low as a base case |
| $800B Big-5 capex in 2026 | BIS Bulletin 140: top-5 above $800B; IMF/LSEG: about $1T in 2027 | Corroborated. The model's median falls to $681B by Q4 2027, while IMF/LSEG expect growth to about $1T. **This is a major divergence** |
| Negative hyperscaler FCF | IMF GFSR Oct 2026: hyperscaler FCF turned negative in 2026; LSEG: capex/CFO about 115% in 2027 | **Corrects my earlier review (H2):** negative FCF is real. The magnitude (about −$168B) and the model's response (capex cuts) are still worth checking |
| $245B direct AI revenue | Not verified; OpenAI annualized about $50B (Sep 2026, secondary source) | Unverified; needs a sourced definition |
| Taiwan shock | Bloomberg: war about −9.6% of global GDP; blockade about −5% (Chatham House, HCSS); fab replacement 2–5 yr (Baker) | Use these to calibrate the shock size |
| Export controls | CSET/CFR: Huawei output limited by HBM; equipment controls bite more than chip controls | HBM as the binding constraint matches the simulator's design |

### 2.5 Methods literature: pitfalls that apply directly

| Source | Lesson | Read |
|---|---|---|
| Pindyck 2017, "Use and misuse of models" (climate IAMs) | Monte Carlo over ad hoc priors does not cure structural ignorance and gives a "veneer of scientific legitimacy." Use simple, transparent sensitivity analysis plus elicited scenario probabilities | full |
| Platt 2020, JEDC | Even a perfectly specified ABM recovered only 11 of 19 parameters. Bayesian estimation beats simulated-moment methods. Run **parameter-recovery tests first** | partial |
| Fagiolo et al. 2017 | Stylised-fact replication is the minimum standard; flat likelihoods plus priors create spurious curvature | full |
| Caiani et al. 2016 (AB-SFC benchmark) | Assert transaction-flow identities every period; leaks appear in large models | partial |
| Lempert et al. 2008 (PRIM/CART) | Report coverage and density, bootstrap the boxes, and use 3–4 boxes of 2–3 dimensions each | full |
| ten Broeke et al. 2016; Puy 2021 | Sobol on ABMs gives wide and negative indices. Start with OFAT and use Jansen with convergence checks | full / partial |
| AI Economist (Zheng et al. 2022) | Closest precedent for MARL policy design. Training is non-monotonic, and the authors say results are not policy-ready | full |
| Lanctot 2017; Timbers 2020 (approximate exploitability) | RL best responses give a **lower bound** on exploitability, and independent RL policies overfit to each other | partial |
| Au & Beck; Au 2007 | Validate subset simulation against brute-force Monte Carlo at moderate probabilities | partial |

### 2.6 Critiques and forecast track records

| Source | Point | Read |
|---|---|---|
| titotal 2025, critique of AI 2027 timelines | The superexponential form drives the result; parameters are guessed; a 3-parameter curve fits equally well but diverges. The authors partly conceded, moving timelines out about 2 yr | partial |
| Thorstad 2025 | "A hyperbola is a hyperbola": with 90% credence on hyperbolic forms, the data cannot move the answer | partial |
| Narayanan & Kapoor 2024 | x-risk probabilities lack a validated method; scoring rules cannot detect tail overestimation | partial |
| FRI 2025, XPT near-term accuracy | Superforecasters and experts are at parity, and individuals are no better than no-change or trend. Both **underestimated AI progress**. Near-term accuracy does not predict long-run views (r ≈ 0) | partial |
| FRI 2026, "How accurate have AI progress forecasts been" | Benchmarks are dramatically underestimated; adoption results are mixed | partial |
| Epoch 2026, 2025 forecast review | Mixed: close on RE-Bench and FrontierMath; Cybench underestimated by 20 pts | partial |
| Scott Alexander 2026 on Bio Anchors | Compute inputs were right. Algorithmic progress (about 200%/yr observed vs about 30% assumed) was the main error | partial |
| Metaculus FutureEval 2026 | Bots are near parity with pros; backtests are prone to leakage | partial |

---

## 3. Where the simulator stands against the literature

**Novel:**
- The only integration of learned multi-actor strategy with a stock-flow compute and finance economy.
- SMC calibration and a pre-registered ledger, both rare in the field.
- Policy counterfactuals that let the agents re-optimize.

**Behind the field on:**
- **Transparency of assumptions.** The AI Futures Project and Davidson openly label their guessed parameters and publish structural-variant sensitivity.
- **Data-grounded supply anchors.** Epoch, RAND, LBNL, IEA and SemiAnalysis all do better here.
- **Interpretability of strategic results.** The analytic games give clear comparative statics.
- **Validation discipline.** Parameter recovery, accounting-identity tests, and brute-force checks of rare-event estimates.

**The same failure modes the critics identified:**

| Critique | Corresponding problem in the simulator |
|---|---|
| Baked-in functional forms (titotal, Thorstad) | RSI boost; the ceiling brake floor of 0.5 after RSI |
| Unconditional tail probabilities (Narayanan & Kapoor, FRI) | 34% catastrophe |
| Prior-driven Monte Carlo as false precision (Pindyck) | Worldview presets and archetype mixture |
| RL-based NashConv as a lower bound (Timbers) | The "5/5 PASS" claim |

**Divergences worth investigating:**
- Capex falls to about $680B by 2027, while IMF/LSEG expect about $1T.
- GW additions in 2027 sit at SemiAnalysis's bear case.
- Forecasters have systematically *underestimated* AI progress (FRI), while the simulator gives 0% Broad AGI at 3 yr and 0.01% at 5 yr. Compare this with Metaculus (median about 2030) and AI Futures (SAR in 2027).

---

## 4. Concrete next steps drawn from the literature

1. **Parameter-recovery test** (Platt; De Visscher). Simulate 16 quarters from a known θ, re-run the SMC, and calibrate only the parameters that are recovered.
2. **SFC identity tests** (Caiani). Assert that stocks change exactly by flows every quarter, across all draws.
3. **Structural ablations** (titotal; AI Futures). Switch off RSI boost, paradigm jumps and the ceiling floor, and report the baseline next to the headline.
4. **Re-anchor supply** to Epoch (AI-only about 30 GW in Q4 2025), SemiAnalysis build rates, and IEA TWh. Define what "GW" means.
5. **Re-anchor finance** to the BIS, IMF and LSEG capex and FCF paths. Add off-balance-sheet lease commitments (about $820B not yet started) and circular deals (about $300B equity plus $650B debt).
6. **Benchmark the strategic layer** against Armstrong (the safety ratchet) and Stafford (risk compensation). Check that safety investment does not reduce risk by construction.
7. **Present long-horizon outputs as conditional scenarios** (Pindyck; RAND RRA4692-1; GOV.UK). Score the ledger against no-change and trend baselines (FRI).
8. **Compare directly** with arXiv 2611.04266 and the AI Policy Simulator, the closest live competitors.
