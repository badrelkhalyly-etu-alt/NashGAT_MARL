# Operating regimes and practical applicability of NashGAT-MARL (EXPLORATORY, post-confirmatory)

Status: 2026-12-03. Requested after c06 to answer R2-07 and R2-15. Everything here is **exploratory**:
it does not change the frozen protocol v1.1, the confirmatory families F1–F4 or their conclusions.
Phase 1 uses only existing outputs (`scripts/revision/analyse_regimes.py` →
`results/revision/analysis/regimes_exploratory.json`; no simulation). Phase 3 is a **proposal**: nothing
has been run, and it needs authorisation.

## 1. Existing evidence (c04 robustness suite, c06 best responses; 10 training runs per method)

Exploratory family: NashGAT-MARL vs each of the 6 other learned methods, in 9 conditions, on absolute ATT
and on degradation (ATT in the condition − nominal ATT of the same run). That gives 102 Welch tests with Holm
correction over all 102. Every result is reported, favourable or not. Of the 102 tests, NashGAT-MARL is
significantly better in 25 and significantly worse in 29.

**Caveat on degradation.** The conditions use 10 episodes and the nominal evaluation uses 20 different
episodes, so degradations are not paired by episode. A method that is already slow can also "degrade less"
in seconds. Relative (%) degradations are given for that reason.

| Condition | NashGAT abs. rank | NashGAT − IPPO abs. (s) | NashGAT − Mix-GAT abs. (s) | Degradation NashGAT vs IPPO / Mix-MAPPO / Mix-GAT (s) | Reading |
|---|---|---|---|---|---|
| Nominal | 4/7 | +27.8 | +26.1 | — | worse |
| Obs. noise σ = 0.1 (≈ 2 veh SD) | 4/7 | +18.5 [16.6, 20.4] | +18.7 | −9.3 / −11.1 / −7.4 (all p_Holm < 1e-3) | **degrades less, still worse**; insensitivity shared by MAPPO (+1.4), GNN-MAPPO (+0.3), Nash-MAPPO (+1.9) |
| Message loss 30 % | 4/7 | +27.7 | +26.3 | ≈ 0 for every method (≤ 0.4 s) | no regime: messages carry little decision value |
| 2 agents failed (4, 7 interior; 30 s fixed-time fallback) | 4/7 | +17.6 [14.6, 20.6] | +17.5 | −10.2 / −8.7 / −8.6 (p_Holm ≤ 0.003); relative 28 % vs 34 % | **degrades less, still worse**; again shared with MAPPO/GNN-MAPPO/Nash-MAPPO (26–29 %) |
| Flow 2000 / 2500 (lighter published files) | 4/7 | +18.4 / +21.1 | +17.2 / +19.8 | gains more from lighter demand | still worse |
| Demand ×1.3 (heavy) | **6/7** | +55.0 [51.1, 58.9] | +50.7 | **+27.3 / +24.4 / +24.6 (worse)**; relative 26 % vs 19–20 % | **unfavourable regime**; IPPO and both mixing controls beat MaxPressure here (338–343 vs 347 s) |
| Hangzhou zero-shot | 4/7 | +14.0 [8.5, 19.5] | +14.5 | −13.8 / −9.7 / −11.6 | degrades less, still worse |
| Greedy execution | 4/7 | +154 (very wide) | +153 | +126 | fragile (3/10 seeds above FixedTime) |

**Multi-objective dominance (means over 10 runs).** The criteria are nominal ATT, best-response sum Ŝ (c06),
messages, worst-case ATT over 5 conditions, greedy ATT, late-training ATT variability and training time.
- **Mix-MAPPO dominates NashGAT-MARL on all 7 criteria**, each one significantly (Welch 95 % CI).
- IPPO and Mix-GAT-MAPPO are better on 6 of the 7, each significantly. They are not better on training time,
  which is confounded by Colab contention and checkpoint resumes and therefore uninformative.
- NashGAT-MARL dominates GNN-MAPPO on all 7 criteria (on means).
- Against MAPPO, NashGAT-MARL is better on nominal ATT, exploitability, greedy ATT and training variability.
  MAPPO is better on messages (it sends none) and worst-case ATT.

**Training stability.**
- SD of ATT over the last 25 training episodes: NashGAT-MARL 2.6 s; MAPPO 2.9, Nash-MAPPO 2.2, GNN-MAPPO 5.0; IPPO, Mix-MAPPO and Mix-GAT-MAPPO 0.7–0.9.
- No method collapsed under stochastic execution.
- Under greedy execution, the number of seeds out of 10 that collapsed was: MAPPO 7, Nash-MAPPO 4, NashGAT-MARL 3, GNN-MAPPO 2, the others 0.

**Synthesis.** No condition in the existing data shows NashGAT-MARL ahead of IPPO, Mix-MAPPO, Mix-GAT-MAPPO
or MaxPressure in absolute terms. Its only measured absolute advantages are over the team-reward controllers
GNN-MAPPO (every condition) and MAPPO (several conditions). Its smaller degradation under observation noise,
agent failures and transfer is real but:
- it is shared by every team-reward and gap-regularised method, so it is not specific to NashGAT-MARL;
- it is consistent with smoother, less reactive policies;
- it has not closed the absolute gap at the severities tested.

Under heavy demand, the regime most relevant to signal control, NashGAT-MARL degrades more.

## 2. Practical applicability matrix

Legend: **D** = demonstrated (significant, pre-registered or Holm-corrected exploratory); **H** = hypothesis
that the existing data do not contradict and that a planned test could support or reject; **R** = rejected
by existing evidence.

| # | Use case / operating regime | Practical scenario | Hypothesis | Existing evidence | Competing baselines | Metrics | Uncertainty | Missing evidence | Status |
|---|---|---|---|---|---|---|---|---|---|
| U1 | Bandwidth-limited graph controller | V2I/edge links with a message budget, where a graph actor is mandated | gated attention saves bandwidth at equal or better ATT | 54 % fewer messages than GNN-MAPPO [48.7, 60.9] with −13.0 s ATT (F1). But Mix-GAT-MAPPO sends 57 % fewer still, with −26 s ATT; MLP methods send none and are faster | GNN-MAPPO, Mix-GAT-MAPPO, IPPO, MaxPressure | msgs/agent/decision, ATT | 10 runs, CIs above | none for the comparison | **D vs GNN-MAPPO only; R vs Mix-GAT-MAPPO and no-communication methods** |
| U2 | Unreliable communication | lossy wireless links | the gate adapts to message loss | ≤ 0.4 s change at 30 % loss for every method; no differential | GNN-MAPPO, Mix-GAT-MAPPO | ATT vs loss p | ±0.5 s | c10 (p up to 1) | **R as an advantage** (robust, but trivially so; p = 1 pending in c10) |
| U3 | Noisy detectors | degraded loop detectors or cameras | team-reward-trained actors are less noise-sensitive; at some σ they overtake individual-reward actors | degradation −7 to −11 s relative to IPPO/mix at σ = 0.1; absolute gap still 17–19 s. A naive two-point extrapolation puts the crossover at σ ≈ 0.26–0.35 (5–7 vehicles SD per movement) | IPPO, Mix-MAPPO, Mix-GAT-MAPPO, MAPPO, **MaxPressure with the same noisy counts** | ATT vs σ, crossover σ* | one σ level only; extrapolation unvalidated | noise sweep (E1) | **H** |
| U4 | Controller failures | intersections falling back to fixed-time after a failure | team-reward actors degrade less as more intersections fail | −9 to −10 s less degradation at k = 2 (interior only); absolute gap still 17.5–20 s | same, plus MaxPressure with the same failures | ATT vs k failed, placement | one k and one placement | failure sweep (E3) | **H** |
| U5 | Heavy congestion | peak-hour oversaturation | — | rank 6/7 at ×1.3; degradation 24–27 s larger than IPPO/mix | IPPO, mix, MaxPressure | ATT, backlog | 10 runs | E4 at ×1.5 (evaluation) and c09 (training) | **R at ×1.3** (E4 tests whether it persists) |
| U6 | Directional or heterogeneous demand | unbalanced arterial flows | coordination through messages helps under spatially unbalanced demand | none (only global scaling and published files tested) | all + MaxPressure | ATT, per-approach delay | — | E4 heterogeneous variants | **H (weak prior)**: message loss is irrelevant at nominal demand |
| U7 | Strategic robustness | independently operated controllers that may deviate | the gap regulariser lowers exploitability | F2: more exploitable than its mixing control (+17.8 [11.2, 24.3]); F3: more than IPPO and both mixing controls | IPPO, mix | Ŝ | 20-episode budget (c07 pending) | c07 budget sensitivity; E5 under heavy demand | **D vs GNN-MAPPO; R vs IPPO/mix** |
| U8 | Team-reward-only deployment | operator optimises network welfare and cannot use per-intersection rewards | — | not applicable: NashGAT-MARL itself needs individual rewards (Q_i), and where those exist plain mixing is better | MAPPO, GNN-MAPPO | — | — | — | **R (premise inconsistent)** |
| U9 | Transfer to unseen networks | deploying a Jinan-trained actor elsewhere | smaller transfer degradation | −10 to −14 s less degradation on Hangzhou; absolute gap 14–19 s | IPPO, mix | ATT | 10 runs × 10 episodes | c11 (New York, Hangzhou training) | **H (degradation only)** |
| U10 | Deterministic (greedy) execution | certification or reproducibility requires deterministic control | — | +124 s; 3/10 seeds above FixedTime; IPPO/mix unaffected | IPPO, mix | greedy ATT | wide | — | **R** |

## 3. Targeted exploratory experiments (pre-specified; NOT run; needs authorisation)

> **Update 2026-12-04.** The reduced variant (E1, E3, E4; 5 learned methods plus MaxPressure and FixedTime)
> was authorised for preparation. It is implemented as campaign `c12_operating_regimes`, which has **not
> been run**. Its design and analysis are fixed in `revision/C12_PREREGISTRATION.md`, which takes
> precedence over this section where they differ. The main differences are:
> - per-condition demand realisations;
> - a primary family of 120 absolute-ATT tests;
> - a practical threshold of −5 s;
> - the MAPPO attribution rule;
> - one-sample tests against the rules.
>
> E2 remains in c10, and E5 is deferred.

### 3.1 Design principles (fixed before any run)
- **Frozen models only**: the 70 c04 policies (commit 128ae4c). No training, except the E5 deviation
  learners, which use the existing best-response code.
- **Methods**: all 7 learned methods, plus MaxPressure and FixedTime under identical perturbations. For
  MaxPressure, the same noise is applied to the queue counts it reads; for failures, it is subject to the same
  fixed-time fallback. A reduced variant drops GNN-MAPPO and Nash-MAPPO (see costs).
- **Pairing**: 10 common evaluation seeds (90,000–90,009). In every condition, every model is evaluated on the
  same seeds, including a nominal re-evaluation on those seeds. This makes degradations properly paired and
  removes the caveat of §1.
- **Unit**: the training run (10 per method). Statistics: Welch tests on per-run means, with Holm correction
  over the whole exploratory family (all methods × all levels × absolute and degradation), every result
  reported. MaxPressure is deterministic per seed, so it is compared through the 10 per-episode values,
  labelled as such.
- **Crossover rule (fixed in advance).** A level is called a crossover only if NashGAT-MARL's absolute ATT is
  lower than the comparator's with Holm-adjusted p < 0.05. Because the insensitivity is shared by MAPPO, a
  crossover is attributed to NashGAT-MARL specifically only if NashGAT-MARL is also better than MAPPO at that
  level; otherwise it is attributed to team-reward training. All levels are reported, whether or not a
  crossover occurs.
- **Labels**: post-confirmatory, exploratory, in the manuscript and in the response.

### 3.2 Configurations

| Block | Factor | Levels | Notes |
|---|---|---|---|
| E1 observation noise | σ on normalised queue/approach observations (×20 vehicles) | 0, 0.1, 0.2, 0.3, 0.5 | MaxPressure reads equally noisy counts |
| E2 communication degradation | message loss p | 0, 0.1, 0.3, 0.5, 1 | **already campaign c10** (graph methods, 10 runs, 10 episodes); no new jobs. MLP methods and MaxPressure use no messages (MaxPressure's downstream term is reported with and without neighbour occupancy as its comparable degradation) |
| E3 agent failures | k failed intersections (fixed-time 30 s fallback) | k = 1, 3, 6; 3 placements per k drawn once with seed 0 and shared by all methods; plus the existing interior pair {4, 7} | 10 configurations |
| E4 heavy / heterogeneous demand | global scale with ±30 s jitter; directional imbalance | ×1.15, ×1.5; ×1.5 on routes entering from the west/east arterials only; ×1.5 on north/south only | the ×1.3 result exists; flow transformation at data level, no environment code change |
| E5 strategic conflict (optional) | 12-agent best response, budget 20, at ×1.5 demand | NashGAT-MARL, IPPO, Mix-MAPPO, Mix-GAT-MAPPO × seeds 0–2 | tests whether exploitability orders change under congestion; heterogeneous-objective conflicts would need retraining and are out of scope |

### 3.3 Provenance constraint and the proposed solution
At commit 128ae4c, `verify_run` refuses to load models produced by another commit, and the scripts there do
not support noise, failure or demand sweeps. A new evaluation script is therefore needed at a new commit.
Proposed rule, implemented only in that exploratory script and leaving `verify_run` and the frozen protocol
untouched:
- the source run must be complete at 128ae4c, with `model.pt` hash = c04 `DONE.json`;
- the files under `nashgat/` and `data/` must be byte-identical to commit 128ae4c (verified at run time; true
  today, since `git diff 128ae4c -- nashgat/ data/` is empty);
- the CityFlow module must be `a48c3476…`.

The results go to their own per-commit directory, marked exploratory. c07 is unaffected and still runs at
`REPO_COMMIT = 128ae4c`.

### 3.4 Cost (from measured c06 rates: ≈ 9.4 s per CityFlow episode per process at 8 processes; heavy demand ×1.5)

| Variant | Episodes | Process-hours | Wall-clock with 8 workers (expected – conservative) |
|---|---|---|---|
| Core, 7 methods: E1 (5) + E3 (10) + E4 (4) + paired nominal (1) = 20 configurations × 10 episodes × 70 models, plus rule-based ≈ 600 | ≈ 14,600 | ≈ 40 | **≈ 5 – 7 h** |
| Core, reduced (5 methods: NashGAT, IPPO, Mix-MAPPO, Mix-GAT-MAPPO, MAPPO) | ≈ 10,600 | ≈ 29 | ≈ 3.5 – 5 h |
| E5 optional (12 jobs × [20 + 12 × 40] episodes at ×1.5) | ≈ 6,000 | ≈ 24 | ≈ 3 – 4 h |
| E2 | — | in c10 (1.5–2.5 h, already budgeted) | — |

Implementation (local, no execution): one evaluation script with a provenance check, a campaign entry,
tests, and an analysis script, which I estimate at about one working session.

### 3.5 Priority under the editorial deadline
1. c07 (R2-19/R2-20, required; 26–34 h).
2. c10 (E2, R1-04, R2-26; 1.5–2.5 h).
3. **Core reduced** E1/E3/E4 (3.5–5 h), the only new evidence that can confirm or reject U3, U4 and U6.
4. E5, c09 and the rest as time allows.

c05, c08 and c11 answer other comments (R2-12/14, R1-05, R2-22/24/25) and remain needed.

## 4. Proposed responses

**R2-07** (is there an advantage over an explicit weighted team/individual objective?):
> No. Proposition 5 shows that, with a detached critic, the gap regulariser has the same expected update as
> reward mixing with α = λ/(1+λ); it can differ only through its estimator. We tested this prediction with two
> matched mixing controls in a pre-registered CityFlow study (10 training runs per method). The explicit
> weighted objective was better on every confirmatory measure:
> - **Travel time:** the regularised methods were 26.1 s [25.0, 27.1] and 29.0 s [24.1, 33.8] slower than their matched mixing controls.
> - **Network-wide exploitability:** they were higher by 17.8 [11.2, 24.3] and 29.0 [19.4, 38.6] (all p_Holm ≤ 10⁻⁴).
> - **Messages:** the gated mixing control also sent 57 % fewer messages.
>
> In exploratory analyses over observation noise, message loss, controller failures, other demand files,
> +30 % demand, transfer to Hangzhou and greedy execution, the mixing controls were never worse in absolute
> travel time. We have revised the paper to present the regulariser as reward shaping and to recommend the
> explicit weighted objective in practice.
> *(If the Phase-3 core is run: add "In additional evaluation-only sweeps … [result, whichever way it goes]".)*

**R2-15** (in which conditions is NashGAT-MARL practically preferable?):
> We now state this explicitly, separating demonstrated advantages from hypotheses.
>
> *Demonstrated:* against an always-on graph-attention controller trained on the team reward (GNN-MAPPO),
> NashGAT-MARL sends 54 % fewer messages, has a 13 s lower travel time and is less exploitable. Against
> team-reward MAPPO, it is 5.5 s faster, with lower exploitability on average (not significant after
> correction).
>
> *Not observed:* any condition in which it outperforms independent PPO, plain reward mixing or MaxPressure.
> This includes heavy demand, where it degrades more.
>
> *Hypotheses:* under observation noise, controller failures and transfer, it loses less performance than
> the individual-reward methods. This property is shared by all team-reward methods, and the absolute gap
> was not closed at the severities tested. Whether it closes at higher severities is [reported in an
> exploratory sweep | stated as an open hypothesis].
>
> We therefore no longer claim a practical advantage for NashGAT-MARL over simpler alternatives. Its
> contribution is the formal reduction and the controlled measurement study that tests it.

## 5. Update 2026-12-06: what c05, c08 and c10 change (exploratory; commit 128ae4c)

Source: `results/revision/analysis/c05_analysis.json`, `c08_analysis.json` and `c10_analysis.json`, audit
`c05_c08_c10_audit.json`; `revision/SCIENTIFIC_AUDIT.md` §N. All three campaigns are exploratory (protocol §9).
The R1-05 ablation family (5 ablations, nominal ATT) is Holm-adjusted as §12 prescribes; everything else has
CIs only. Nothing here changes §1–§4 retrospectively. Rows of the matrix of §2 whose status changes:

| # | Use case | New evidence | Status (was → now) |
|---|---|---|---|
| U1 | Bandwidth-limited graph controller | The gates and μ cut messages by 54 % relative to a static graph at equivalent ATT (c08, TOST). But removing **all** messages from the trained graph policies changes ATT by −0.3 s [−0.7, 0.1] (NashGAT-MARL), −0.6 and −1.0 s (Mix-GAT-MAPPO, GNN-MAPPO), all equivalent to 0 (c10); an MLP actor without communication is equivalent to the full model (c08). The saving is real, but it saves messages that carry no measurable control value, so a no-communication controller is the cheaper solution. | D vs GNN-MAPPO only → **D vs GNN-MAPPO and the static graph, but without practical value**: R vs every no-communication method |
| U2 | Unreliable communication | p up to 1: no degradation for any graph method (TOST); retraining NashGAT-MARL with 30 % loss: +1.2 s [−1.8, 4.2] at that loss | R as an advantage (p = 1 pending) → **R** (robust only because messages are not used) |
| U10 | Deterministic (greedy) execution | With 1000 training episodes, greedy execution no longer harms MAPPO (283 s) or NashGAT-MARL (286 s); 0/5 runs above FixedTime (2/5 at 250). Without attention, the 250-episode greedy ATT is much worse (668 vs 436 s, 9/10 runs above FixedTime; one episode per run). | R → **R at 250 episodes; not a problem at 1000 episodes** (IPPO is still faster in both modes) |
| U11 (new) | Longer training budget | 1000 episodes: NashGAT-MARL 287.8, MAPPO 286.2, IPPO 278.1 s (5 seeds). NashGAT-MARL − MAPPO goes from −5.4 [−12.6, 1.9] to **+1.5 [0.4, 2.7]**; the gap to IPPO falls from 27.5 to 9.7 s. | **R**: the 250-episode advantage over MAPPO is budget-dependent |
| U12 (new) | Choice of the individual-credit mechanism | λ > 0 lowers ATT by 15.1 s [7.9, 22.4] (p_Holm = 0.005), and λ ∈ {0.25, 0.5, 1} are equivalent. Plain mixing is faster at every α tested (0.1, 1/3, 0.5), by 16.5–30.5 s; at the second matched pair (λ = 1 vs α = 0.5) NashGAT-MARL is 28.4 s slower. | **D as an internal benefit of λ > 0; R as a reason to prefer the regulariser to mixing** |

**Component benefits versus superiority over baselines.** The only effects demonstrated *within*
NashGAT-MARL are λ > 0 (about −15 s ATT) and gate-based bandwidth saving at equal ATT. Neither makes it
preferable to a simpler controller.
- *Superiority over baselines* is limited to GNN-MAPPO (all criteria) and, at 250 episodes, MAPPO
  (−5.5 s ATT, F1).
- The MAPPO advantage does not survive a fourfold budget (exploratory).

**Mechanism of the IPPO advantage (R2-12/R2-14).**
- Reward rather than critic: with the same central critic, the team reward costs 36.7 s [29.4, 44.0]; a
  central critic helps IPPO by 3.8 s.
- Slower learning under the team reward accounts for most of the remaining gap at 250 episodes.

**Implications for c12 (pre-registration unchanged).** c12 evaluates the frozen 250-episode c04 policies, as
pre-registered.
- Its conclusions concern that budget. c05 shows that the team-reward methods change most with budget, and
  their greedy fragility disappears with it.
- The E2 condition of c12's predecessor plan (message loss) is now answered by c10, so U2 needs no further run.
- Any c12 advantage that is not specific to NashGAT-MARL (MAPPO attribution rule) is, by the
  pre-registration, an advantage of team-reward training.

**Revised proposed response to R2-15** (replaces the bracketed placeholders of §4):
> We now separate benefits of components inside NashGAT-MARL from superiority over simpler alternatives.
>
> *Inside the method* (ablations with 10 seeds, Holm within the ablation family):
> - the regulariser lowers travel time by 15 s relative to λ = 0, at any λ between 0.25 and 1;
> - the gates cut messages by 54 % relative to a static graph, with equivalent travel time.
>
> *Against alternatives:*
> - it is faster than GNN-MAPPO and, at the protocol's 250-episode budget, than MAPPO;
> - with 1000 episodes the advantage over MAPPO disappears;
> - it is slower and more exploitable than independent PPO and plain reward mixing;
> - plain mixing is faster at every mixing coefficient we tested;
> - the messages it saves have no measurable control value, since removing all of them leaves travel time
>   unchanged.
>
> We therefore claim no practical advantage over simpler alternatives on this benchmark; operating regimes
> beyond those tested are the subject of the exploratory campaign c12 [result to be added, whichever way it
> goes].

## 6. Update 2026-12-06 (evening): what c11 changes (exploratory; commit 128ae4c)

Source: `results/revision/analysis/c11_analysis.json`, audit `c11_audit.json`, and `revision/SCIENTIFIC_AUDIT.md` §O. c11 is exploratory under protocol §9: CIs only. Nothing here changes §1–§5 retrospectively; the rows below supersede the corresponding rows of §2 and §5.

| # | Use case | New evidence | Status (was → now) |
|---|---|---|---|
| U9 | Transfer to unseen networks | §2 measured transfer degradation *relative to Jinan*. That measure favours a method that is already worse on Jinan, and the two networks differ, so it confounds the network with the method. c11 measures the transfer gap against the same method trained on Hangzhou (5 runs): IPPO 18.8 [16.8, 20.8], MAPPO 23.2 [19.7, 26.8], NashGAT-MARL 17.9 [11.3, 24.6] s. NashGAT-MARL's gap is not smaller than IPPO's, and IPPO stays first after transfer. On New York (zero-shot, 10 runs) NashGAT-MARL equals MAPPO and is 71.5 s [34.0, 109.1] slower than IPPO. | H (degradation only) → **R**: the apparent advantage came from the reference point |
| U13 (new) | Larger network, trained in place | Hangzhou 4×4, 5 runs: IPPO 311.5, GNN-MAPPO 325.8, MAPPO 326.2, NashGAT-MARL 327.1, Nash-MAPPO 330.1 s. NashGAT-MARL − IPPO is +15.6 [10.6, 20.6], against 27.5 on Jinan; NashGAT-MARL − MAPPO is +0.9 (equivalent within ±5 s). Greedy: NashGAT-MARL 338 s, the least fragile of the team-reward methods (MAPPO 402, GNN-MAPPO 372, Nash-MAPPO 549), while IPPO is at 309. | **R** for efficiency; **D only vs other team-reward methods under greedy execution**, which is not an advantage over IPPO |
| U14 (new) | Adaptation to a very large network (fine-tuning) | New York 28×7, 3 runs per method, 50 episodes from the c04 actors. IPPO −68 s [−124, −13] (3/3 improved); NashGAT-MARL +331 s [194, 468] (3/3 degraded, completed trips 2,661 → 678). Evaluation seeds differ from the zero-shot ones; the seed effect was estimated at ≤ 5 s (SCIENTIFIC_AUDIT O9). | **R** (unfavourable regime) |
| U15 (new) | Computational scaling | The graph critic stays at 36,361 parameters, while the centralised MAPPO critic reaches 837,001 on New York. NashGAT-MARL's update (8.2 s per episode) is 2.4× faster than MAPPO's but 9× slower than IPPO's. Its inference is the slowest (1.26 ms per network decision, ×1.35 GNN-MAPPO, ×7 IPPO), though negligible against the 10 s interval. | **D vs MAPPO/Nash-MAPPO, but shared with GNN-MAPPO** (a property of the graph critic, not of NashGAT-MARL); **R vs IPPO** |

**Component benefits and superiority, after c11.**
- *Within NashGAT-MARL:* nothing new is specific to the method on larger networks. The gates still cut messages (Hangzhou 0.51 vs 3.00 per agent and decision for GNN-MAPPO), and that saving still has no measured control value.
- *Shared with GNN-MAPPO:* the cheaper critic scaling is shared with GNN-MAPPO.
- *Superiority over baselines:* on larger networks, NashGAT-MARL is not superior to any baseline in travel time. On Hangzhou it is no better than MAPPO or GNN-MAPPO; it transfers no better than the MLP actors; and on New York it is the only method that fine-tuning made worse.

**Possible reasons (hypotheses, not tested).**
- Out-of-distribution observations, from the fixed observation scale.
- Messages without control value (c10).
- Dilution of the team-reward credit over 196 agents (c05).
- An untrained critic and gap term at the start of fine-tuning.

Because MAPPO was not fine-tuned, the last two are confounded with the architecture.

**Implications for c12 (pre-registration unchanged).**
- c12 evaluates the frozen c04 Jinan policies only, so c11 does not overlap with it.
- E4 (heavy and directional demand on Jinan) is the closest c12 condition to the New York oversaturation. Their results are not comparable: the network, the demand and the absence of retraining all differ.
- c11 does not change any c12 hypothesis, family, threshold or decision rule.

**Revised proposed response to R2-15** (extends §5): add after "with 1000 episodes the advantage over MAPPO disappears":
> on larger networks, it was no better than MAPPO on Hangzhou, transferred no better than the MLP actors and degraded when fine-tuned on New York; its constant-size critic, which keeps updates cheaper than MAPPO's on 196 intersections, is a property shared with GNN-MAPPO;

## 7. Update 2026-12-07: what c12 changes (pre-registered, exploratory; commit f8a7a5d)

Source: `results/revision/analysis/c12_analysis.json` (pre-registered analysis), `c12_supplementary.json` (descriptive companions), audit `c12_audit.json`; `revision/SCIENTIFIC_AUDIT.md` §P. c12 evaluates the 50 frozen c04 policies (NashGAT-MARL, IPPO, MAPPO, Mix-MAPPO, Mix-GAT-MAPPO; 10 runs each) and MaxPressure and FixedTime on Jinan 3×4, under 20 conditions with common seeds. The pre-registration (`C12_PREREGISTRATION.md`) is unchanged; its rules are applied as written: families P (absolute ATT, 120 tests) and S (degradation, 114), each Holm; practical threshold −5 s; attribution to NashGAT-MARL only if it is also "better, practical" than MAPPO; crossover = smallest level that is better-practical with no significantly worse level above it.

| # | Use case | c12 evidence | Status (was → now) |
|---|---|---|---|
| U3 | Noisy detectors | Against IPPO, Mix-MAPPO and Mix-GAT-MAPPO: worse at σ ≤ 0.2; at σ = 0.3 and 0.5 the gap shrinks to +3 to +8 s and is no longer significant, but equivalence is not shown (TOST p 0.36–0.89). **No crossover.** Against MAPPO: −2 to −6 s, never significant. Against MaxPressure with the same SD of detector noise: crossover at σ = 0.3 (−12.0 [−17.3, −6.7] s; σ = 0.5: −21.9 s); interpolated sign change σ = 0.18 [0.17, 0.20]. **Not specific**: MAPPO is also below MaxPressure (−7.0, −19.8 s), and IPPO and the mixing controls are below it from σ = 0.1. Degradation at σ = 0.5: 28.8 s vs 48.4 (IPPO), smaller (p_Holm 0.040) but equal to MAPPO's (25.8). E1 asymmetry: the edge features of the graph actors are not perturbed. | H → **R vs every learned comparator; D, not specific, vs an unfiltered MaxPressure at σ ≥ 0.3 (≥ 6 vehicles SD per reading)** |
| U4 | Controller failures | Gap to IPPO by number of failed intersections: 27.8 (k = 0), 21.9, 18.1, 17.3, 10.2 s (k = 6); significantly worse in all 10 placements, likewise against both mixing controls and MaxPressure. **No crossover.** Degradation significantly smaller than IPPO's in all 10 placements, not smaller than MAPPO's (larger in 2). Better-practical than MAPPO only at the c04 pair {4, 7} (−7.2 s). | H → **R**: degrades less, never better in absolute terms |
| U5 | Heavy congestion | Gap to IPPO +38.8, +54.8, +79.6 s at ×1.15, ×1.3, ×1.5; worse than IPPO, both mixing controls and MaxPressure everywhere; rank 6/7 from ×1.3; degrades more than all of them (S family); largest learned entry backlog at ×1.5. | R at ×1.3 → **R at ×1.15–×1.5** |
| U6 | Directional demand | W–E ×1.5: +51.2 s vs IPPO; N–S ×1.5: +50.8 s; worse than IPPO, both mixing controls and MaxPressure; rank 6/7. | H (weak prior) → **R** |
| U16 (new) | Graceful degradation (robustness slope) | Smaller degradation than IPPO and Mix-MAPPO under observation noise (σ ≥ 0.1) and under every failure placement (S family, Holm). Never smaller than MAPPO's (equal, or larger in 2 failure placements). Under demand, larger than the degradation of IPPO, the mixing controls and MaxPressure. | **D as an effect of team-reward training, shared with MAPPO; not specific to NashGAT-MARL and never an absolute advantage** |

**Pre-registered conclusions (§6 of the pre-registration).**
- *No crossover* against any learned comparator was found within the tested ranges (σ ≤ 0.5, k ≤ 6, demand ≤ ×1.5).
- The only better-practical results are against FixedTime (20 conditions), against MaxPressure under detector noise at σ = 0.3 and 0.5, and against MAPPO at the failure pair {4, 7}. None of the first two is specific to NashGAT-MARL. The third is a comparison with MAPPO itself and reflects the c04 robustness pattern; MAPPO is itself 25 s slower than IPPO there.
- NashGAT-MARL is never first among the 7 controllers (best rank 4/7).
- The advantage over MaxPressure is reported with its noise level: under Gaussian, independent, unfiltered detector noise of SD ≥ 6 vehicles per reading. A filtered or otherwise robust MaxPressure was not tested.

**Verification of the preliminary reading (2026-12-07).**
- "NashGAT-MARL beats MaxPressure from σ = 0.2": true on means (−2.8 s, not significant); better-practical and pre-registered crossover only from σ = 0.3.
- σ = 0.5 values (340.62, 362.52, 332.47 s) and degradations (28.75 vs 48.36 s): confirmed.
- E3 gap to IPPO shrinks without crossing: confirmed (worse in all 10 placements).
- E4 unfavourable: confirmed.
- Never first in 20 conditions: confirmed.

## 8. Consolidated applicability matrix (final, 2026-12-07)

Supersedes §2 and the update tables of §5–§7. D = demonstrated (significant: pre-registered, Holm-corrected, or exploratory CI where stated); R = rejected by the evidence; "not specific" = also obtained by a simpler method.

| # | Use case | Final evidence (source) | Final status |
|---|---|---|---|
| U1 | Bandwidth-limited graph controller | 54 % fewer messages than GNN-MAPPO with −13 s ATT (F1); gates cut 54 % vs a static graph at equal ATT (c08). Removing all messages leaves ATT unchanged (c10); Mix-GAT-MAPPO sends fewer and is 26 s faster. | D vs GNN-MAPPO and the static graph, **without practical value**; R vs no-communication methods |
| U2 | Unreliable communication | No degradation up to p = 1 for any graph method (c10). | R (robust only because messages are not used) |
| U3 | Noisy detectors | No crossover vs any learned comparator; vs unfiltered MaxPressure, better from σ = 0.3, shared by all learned methods (c12). | R vs learned; D not specific vs MaxPressure at σ ≥ 0.3 |
| U4 | Controller failures | Gap to IPPO shrinks from 27.8 to 10.2 s at k = 6, worse in all placements (c12). | R |
| U5 | Heavy congestion | Gap to IPPO grows to +79.6 s at ×1.5 (c12); rank 6/7 at ×1.3 (c04). | R |
| U6 | Directional demand | +51 s vs IPPO in both directions (c12). | R |
| U7 | Strategic robustness | Less exploitable than GNN-MAPPO; more than its mixing control (+17.8), IPPO and both mixing controls (F2, F3; c06/c07). | D vs GNN-MAPPO; R vs IPPO and mixing |
| U8 | Team-reward-only deployment | Premise inconsistent: NashGAT-MARL needs individual rewards. | R |
| U9 | Transfer to unseen networks | Transfer gap 17.9 s vs 18.8 (IPPO); New York +71.5 s vs IPPO (c11). | R |
| U10 | Deterministic (greedy) execution | Fragile at 250 episodes (c04), not at 1000 (c05). | R at 250 episodes; no problem at 1000 |
| U11 | Longer training budget | Advantage over MAPPO reverses at 1000 episodes (+1.5 s); gap to IPPO 9.7 s (c05). | R |
| U12 | Individual-credit mechanism | λ > 0: −15.1 s (Holm, c08); plain mixing faster at every α (c05). | D internal benefit of λ > 0; R vs mixing |
| U13 | Larger network, trained in place | Hangzhou: +15.6 s vs IPPO, equivalent to MAPPO (c11). | R; least greedy-fragile team-reward method |
| U14 | Fine-tuning on a very large network | New York: +331 s, 3/3 runs degraded (c11). | R |
| U15 | Computational scaling | Constant graph critic; update 2.4× faster than MAPPO, 9× slower than IPPO; slowest inference (c11). | D vs MAPPO, shared with GNN-MAPPO; R vs IPPO |
| U16 | Graceful degradation | Smaller degradation than IPPO/Mix-MAPPO under noise and failures, equal to MAPPO's (c12). | D, shared with MAPPO (team reward); never an absolute advantage |

**Overall.** Across the 16 regimes, NashGAT-MARL has demonstrated advantages over GNN-MAPPO (efficiency, messages, exploitability), over MAPPO at the 250-episode budget (c04, not at 1000), over FixedTime everywhere and over an unfiltered MaxPressure under strong detector noise (shared with all learned methods). It has no demonstrated regime of absolute advantage over IPPO, Mix-MAPPO or Mix-GAT-MAPPO, its principal competitors. Its distinctive properties (gated messages, the regulariser's internal benefit, smaller degradation) either carry no measurable control value or are shared with team-reward training.

**Final proposed response to R2-15** (replaces the bracketed placeholder of §5): add after "operating regimes beyond those tested are the subject of the exploratory campaign c12":
> In that pre-registered campaign (20 conditions: observation noise up to σ = 0.5, up to 6 failed intersections, demand up to ×1.5 and directional demand; 10 frozen policies per method; Holm-corrected), no crossover against any learned comparator was found. NashGAT-MARL was never the fastest controller. It degraded less than IPPO under noise and failures, but no less than MAPPO, so this is an effect of team-reward training; it overtook a MaxPressure controller reading equally noisy detectors from σ = 0.3, as did all learned methods.

## 9. Update 2026-12-08: what c09 changes (exploratory; commit 128ae4c; analysis plan fixed before the run)

c09 trains IPPO, MAPPO, NashGAT-MARL and Mix-MAPPO (5 seeds each) under ×1.5 demand with ±30 s jitter. It then estimates network-wide best responses (12 agents, budget 20) in the same environment. Audit and full numbers: `SCIENTIFIC_AUDIT.md` §Q. Unlike c12, the policies are trained in the stressed regime instead of being evaluated there after nominal training.

| # | Regime | c09 evidence (NashGAT-MARL minus comparator; 95 % CI) | Status |
|---|---|---|---|
| U5 | Heavy congestion | Trained in it, NashGAT-MARL reaches 447.5 s: 61.4 s [35.6, 87.2] faster than MAPPO, but 68.7 s [54.9, 82.5] slower than IPPO and 64.0 s [50.5, 77.4] slower than Mix-MAPPO (rank 3/4). | R vs IPPO and plain mixing; D vs MAPPO only (individual credit, not specific) |
| U7 | Strategic robustness | Raw best-response sum (primary) −9.6 [−75.8, 56.6]: lower than MAPPO's (−149.7 [−241.1, −58.3]), not different from IPPO's or Mix-MAPPO's. Clipped sum (secondary): 57.1, against 7.7 for Mix-MAPPO and 21.2 for IPPO (higher than both). | D vs MAPPO; R / not distinguishable vs IPPO and mixing |
| U17 (new) | Strategic stress: does congestion enlarge NashGAT-MARL's relative advantage? | Post hoc difference-in-differences against nominal (c04/c06, seeds 0–4): the ATT gap to MAPPO widens by 56.0 s [30.1, 81.9] (1.7 % → 12.1 %); the raw-BR gap to MAPPO widens by 133.8 [42.0, 225.6]. Over the same change, the deficit to IPPO grows by 41.1 s and to Mix-MAPPO by 35.9 s. Exploitability still rises with travel time (ρ = 0.67 [0.17, 0.91]). | **D vs MAPPO, explained by individual credit (Proposition 5) and captured better by plain mixing; not a NashGAT-specific effect** |

**What c09 does not test.** All controllers keep the same queue reward. A regime in which intersections pursue genuinely different objectives was not part of the frozen protocol and remains untested.

**Final R2-15 statement after c09.** Heavy congestion is the regime in which individual credit matters most: every method that has it (IPPO, plain mixing, and NashGAT-MARL through its regulariser) gains on MAPPO, in travel time and in exploitability. NashGAT-MARL captures part of that gain and plain mixing captures more of it, so c09 strengthens the reading of Proposition 5 and does not add a regime in which NashGAT-MARL is the preferable controller.
