---
title: "Response to the Reviewers"
subtitle: "Manuscript mathematics-4691211 (major revision)"
---

We thank the three reviewers for their careful and constructive reports. The revision answers every comment; the main changes are a pre-registered replication trained in CityFlow with confirmatory tests, a sharpened reading of the regulariser as reward mixing (Proposition 5) with matched mixing controls, network-wide best responses with budget and initialisation sensitivity, and a set of exploratory campaigns, labelled as such, that answer the questions about practical value. Negative results are reported as prominently as positive ones.

Page and line numbers refer to the revised manuscript (clean version). Proposition 4 of the submitted version is Proposition 5 of the revision. Every result quoted below is in the manuscript; the code, the frozen protocol and the result files are in the public repository given in the Data Availability Statement.

# Reviewer 1

## Comment R1-01

> Action-space description: Section 3 describes eight selectable signal phases, whereas Section 6 mentions nine light phases, with phase 0 reserved for transitions. The distinction should be explicitly stated.

**Response.** We agree that the distinction was not stated. The action is now defined as $a_i\in\{0,\dots,7\}$, which selects one of the eight controllable light phases 1--8 (action $k$ selects light phase $k+1$). Light phase 0 is not an action: it is applied automatically for 3 s whenever the selected phase changes, and only right turns discharge during it. Because the transition belongs to the 10 s decision interval, a decision that changes the phase gives 7 s of the new phase. This matches the code (number of actions = number of light phases minus one).

**Changes in the manuscript.**

- Problem Formulation, action item: definition of the action, of light phase 0 and of the 3 s transition.
- Experimental Setup (Data): the nine light phases of each Jinan intersection.

**Where.** Section 3, Game (action item) (p. 4, line 137); Section 6, Data (p. 10, line 412).

**Remaining limitations.** None.

## Comment R1-02

> Simulation duration: The manuscript describes 3,600-second episodes and 360 decisions. It should clarify the treatment of the final decision interval and vehicles remaining in the network at termination.

**Response.** Thank you. A new paragraph, "Episode end", states that an episode has exactly 360 decisions of 10 s; the 360th decision is taken at 3,590 s, applies for the whole last interval and is rewarded at 3,600 s. The horizon is a time limit, not a terminal state: the training targets bootstrap the critic at the horizon. Vehicles still in the network or waiting to enter are not discarded; the average travel time counts them with the time elapsed since their scheduled departure (censored travel time), which is exactly CityFlow's own definition. In the nominal QueueSim evaluations, 492--546 of the 6,295 vehicles were still in the network at the horizon.

**Changes in the manuscript.**

- New paragraph "Episode end" (Section 3).
- Definition of the censored ATT (Section 6, Simulator).

**Where.** Section 3, paragraph "Episode end" (p. 4, lines 146–156); Section 6, definition of ATT (p. 11, line 447).

**Remaining limitations.** None.

## Comment R1-03

> Communication measurement: The manuscript reports messages per agent per decision, but does not sufficiently explain whether failed transmissions, self-loops and repeated messages are included.

**Response.** We have added a paragraph, "Counting messages", that defines a message as one active directed edge at one decision and states three conventions: self-loops added by the attention layer are never counted; a message on a failed link is not delivered and not counted, although the message cost is charged on the gate (the attempt); there is no retransmission, so each edge counts at most once per decision. The revised code reports attempted, delivered and failed messages separately; under 30% link failure in CityFlow, for example, NashGAT-MARL attempted 1.30 and delivered 0.90 messages per agent and decision.

**Changes in the manuscript.**

- New paragraph "Counting messages" (Section 3).
- Attempted, delivered and failed messages reported in the CityFlow results (Section 7.3, Communication).

**Where.** Section 3, paragraph "Counting messages" (pp. 4–5, lines 163–175); Section 7.3, paragraph "Communication" (p. 26, lines 727–733).

**Equations, propositions, tables and figures concerned.** Equation (2).

**Remaining limitations.** None.

## Comment R1-04

> Figure interpretation: Figures 6–8 illustrate communication patterns for only one seed. These visualisations cannot establish that the learned communication structure is stable across training runs.

**Response.** We agree. Stability across training runs is now measured on the CityFlow-trained policies with ten runs per method (exploratory). The matched gated mixing control (Mix-GAT-MAPPO) ordered its 34 edges almost identically in every run; NashGAT-MARL did not. A descriptive, post hoc decomposition explains why: within each NashGAT-MARL run, transmission follows the stable load pattern of the network, but the sign of that relation differs between runs, so the most-used edges are not reproducible. Figures 6--8 are kept as single-run illustrations, and the text now says so and refers to the multi-run result.

**Changes in the manuscript.**

- Section 7 (Communication, QueueSim): Figures 6--8 described as single-run illustrations.
- New paragraph "Communication structure and message loss" (Section 7.3) with the multi-run stability analysis.

**Where.** Section 7.3, paragraph "Communication structure and message loss" (pp. 33–34, lines 932–965).

**Equations, propositions, tables and figures concerned.** Table 16 (p. 34), Figure 18 (p. 34).

**Remaining limitations.** Exploratory; the decomposition is post hoc and descriptive; differences between agents in transmission are small; measured on the CityFlow-trained policies, not on the submitted QueueSim runs.

## Comment R1-05

> Ablation reliability: Table 3 uses only three seeds. Several confidence intervals are extremely wide, particularly for Nash-MAPPO with \(\lambda=2.0\). The conclusions should not overstate the ablation findings.

**Response.** We agree that three seeds could not support the ablation conclusions. The ablations were repeated in CityFlow with ten seeds, per-seed values are shown, and, as the frozen protocol prescribes for this comment, the five ablations of the submitted paper are Holm-corrected on the primary metric; sweeps and secondary quantities have intervals only, and equivalence is claimed only by TOST with a $\pm5$ s margin. Only removing the regulariser changed the travel time (+15.1 s, $p_{\mathrm{Holm}}=0.005$); the other four ablations and the $\lambda$ and $\mu$ sweeps were equivalent to the full model. The QueueSim ablation table is kept with its three seeds and now points to the CityFlow results; the text no longer draws conclusions from its wide intervals.

**Changes in the manuscript.**

- Section 7.1: pointer to the CityFlow ablations and caution on the three-seed intervals.
- New paragraph "Ablations in CityFlow" (Section 7.3) with Table and Figure.

**Where.** Section 7.1 (p. 19, lines 571–601); Section 7.3, paragraph "Ablations in CityFlow" (p. 31, lines 891–908).

**Equations, propositions, tables and figures concerned.** Table 3 (p. 20), Table 14 (p. 31), Figure 16 (p. 32).

**Remaining limitations.** The ablations are exploratory (protocol Section 9) even with the Holm correction; greedy ATT rests on one episode per run; the sweeps use five seeds; exploitability was not measured for the ablations.

## Comment R1-06

> Reference chronology: Reference [11] lists a 2027 journal volume in a manuscript dated 2026. Its online-publication status and bibliographic details should be clarified.

**Response.** Thank you for noticing this. The reference whose journal issue post-dated the manuscript has been replaced by an earlier, published work that makes the same point: Shen et al., IEEE Access 11 (2023) 145085--145100, a hierarchical Nash--Stackelberg game with multi-agent reinforcement learning for network-wide signal control. In addition, all 50 references were checked against Crossref, DataCite, OpenAlex, arXiv and the proceedings sites; six entries were corrected (one DOI that did not resolve, two incomplete entries, and three preprints replaced by their published versions).

**Changes in the manuscript.**

- Introduction: citation of Shen et al. (2023).
- Reference list: six bibliographic corrections; no reference added without verification.

**Where.** Introduction (p. 2, line 40).

**Remaining limitations.** For the closest works we relied on the published abstracts and metadata; the sentence in the Introduction says so.

# Reviewer 2

## Comment R2-01

> Explain what new theoretical understanding is obtained from Proposition 1 beyond the standard performance-difference argument.

**Response.** We agree that the inequality itself is a direct consequence of the performance-difference lemma, and the revision says so explicitly (Lemma 1 is its finite-horizon form, with the citation of Kakade and Langford). What the proposition adds to this paper is threefold: (i) it is stated for the finite, non-stationary horizon of the traffic game, with the factor $Z_T=97.3$ instead of the infinite-horizon $1/(1-\gamma)=100$ of the submitted version; (ii) it makes explicit that "zero gap implies equilibrium" requires a coverage assumption, and a counterexample shows that the implication fails without it; (iii) together with the observation-level counterexample, it delimits what a critic-based gap can and cannot certify. We do not present the bound as a new result.

**Changes in the manuscript.**

- New paragraph "What Propositions 1 and 2 add".
- Lemma 1 cited as the finite-horizon performance-difference lemma.
- Coverage counterexample stated with explicit transitions.

**Where.** Section 5, paragraph "What Propositions 1 and 2 add" (p. 7, lines 273–286).

**Equations, propositions, tables and figures concerned.** Lemma 1 (p. 6), Proposition 1 (p. 6).

**Remaining limitations.** Proposition 1 is not a usable numerical certificate; the paper makes no numerical use of it.

## Comment R2-02

> Clarify whether the proposed exploitability bound can be made practically informative. In particular, the concentrability coefficient may be unbounded, making the bound vacuous.

**Response.** We agree that the concentrability factor can be unbounded. The revision states that $C_i$ cannot be estimated from on-policy data and may be infinite (a path argument gives $C_{i,t}\le\pi_{\min}^{-t}$), and makes no numerical use of Proposition 1. We add an additive bound without density ratios (Proposition 2) and study its informativeness by exact computation in 200 random models: it was always valid and below the data-free bound for local deviations, but it exceeded the true gain by a median factor of 106 at $\omega=0.01$ and 2.7 at $\omega=1$, and at our horizon its deviation term alone exceeds the data-free bound as soon as the per-step policy change exceeds $1.4\times10^{-4}$. We therefore state that neither bound is practically informative for the traffic controllers, and exploitability is always estimated by best responses.

**Changes in the manuscript.**

- Discussion of the size of $C_i$ after Proposition 1.
- New Proposition 2 (additive bound) with the exact informativeness study.

**Where.** Section 5, after Proposition 1 (p. 6, line 241); Section 5, informativeness study (p. 7, line 261).

**Equations, propositions, tables and figures concerned.** Proposition 1 (p. 6), Proposition 2 (p. 7).

**Remaining limitations.** The bounds are not practically informative for the traffic controllers; this is stated.

## Comment R2-03

> Discuss whether tighter bounds can be established under additional assumptions on the transition dynamics, policy class, or state distribution.

**Response.** Yes, under an assumption on the dynamics. A new corollary uses the Dobrushin coefficients $\kappa_k$ of the deviated kernel: the distribution shift becomes $\sum_k\varepsilon_k\prod_m\kappa_m$, which no longer grows with the horizon when $\kappa<1$. Checked exactly on the same 200 models, it lowered the median bound by factors of 0.97, 0.79 and 0.71 for $\omega=0.01$, 0.1 and 0.3, and gave no gain at $\omega=1$. At our horizon, a per-decision coefficient of 0.99 (0.9) raises the tolerable policy change from $1.4\times10^{-4}$ to $2.4\times10^{-4}$ ($1.2\times10^{-3}$). Mixing thus removes the horizon dependence but does not make the bound informative for the traffic controllers; we state which further assumption (regularity of $Q^\pi$ in a metric in which unilateral deviations move the state little) would be needed and leave it open.

**Changes in the manuscript.**

- New Corollary 1 (mixing dynamics) with proof and exact check.

**Where.** Section 5, Corollary 1 (p. 8, line 287).

**Equations, propositions, tables and figures concerned.** Corollary 1 (p. 7).

**Remaining limitations.** The Dobrushin coefficients of the traffic game cannot be computed; a practically informative bound remains open.

## Comment R2-04

> Clarify the distinction between exploitability estimation and exploitability optimization.

**Response.** We have added a paragraph that separates the two roles. Estimation asks how exploitable a given profile is; we answer it only after training, with approximate best responses that give lower estimates of each agent's term. Optimisation changes the profile so as to make it less exploitable; the only exploitability-related quantity in training is the critic-based gap, a surrogate without guarantees, and Proposition 5 shows what optimising it actually does. No best-response estimate is used in training, and no training quantity is reported as an estimate of exploitability.

**Changes in the manuscript.**

- New paragraph "Estimating versus optimising exploitability" (Section 5).

**Where.** Section 5, paragraph "Estimating versus optimising exploitability" (p. 8, lines 324–331).

**Equations, propositions, tables and figures concerned.** Equation (1), Equation (2).

**Remaining limitations.** None.

## Comment R2-05

> Explain whether the proposed method should be interpreted as a reward-shaping mechanism rather than a Nash-equilibrium learning algorithm.

**Response.** Yes. The revision states explicitly that NashGAT-MARL, as implemented, should be read as reward shaping: a critic-based estimate of reward mixing combined with a communication budget, not a Nash-equilibrium learning algorithm. Nothing in its update drives the profile towards an equilibrium, and we make no convergence claim. The Abstract and the list of contributions were revised accordingly; the title, which already announced "a formal reduction", is unchanged.

**Changes in the manuscript.**

- Consequence (i) after Proposition 5.
- Discussion, first observation.
- Abstract and contributions.

**Where.** Section 5, consequences of Proposition 5 (p. 10, line 386); Discussion (p. 43, line 1162).

**Equations, propositions, tables and figures concerned.** Proposition 5 (p. 9).

**Remaining limitations.** None.

## Comment R2-06

> Provide a more rigorous discussion of the implications of Proposition 4 for the claimed contribution.

**Response.** Proposition 4 of the submitted version is Proposition 5 of the revision, now extended to five parts: the objective (a), the estimator differences (b), the update identity with the gradient-matched control (c), the missing cross-agent term (d), and the effect of parameter sharing (e). Following an audit of every step, (a) now states that $\widehat Q=Q^\pi$ is an idealisation because the critics condition on observations; (b) identifies PPO clipping as what makes the effective weight differ from $\lambda$; and (d) states that the detached gap supplies exactly the own-copy component of the NashConv gradient and none of its cross-agent component. Three consequences for the contribution are spelled out: the method is reward shaping; it offers no advantage in expectation over explicit mixing, so any difference must come from the estimator; and a lower exploitability cannot be attributed to equilibrium selection.

**Changes in the manuscript.**

- Proposition 5 (a)--(e) with proof; regression test of part (c).
- Paragraph on the three consequences for the contribution.

**Where.** Section 5, Proposition 5, its proof and its consequences (pp. 9–10, lines 339–394); Section 5, consequences (p. 10, line 385).

**Equations, propositions, tables and figures concerned.** Proposition 5 (p. 9), Equation (2).

**Remaining limitations.** None.

## Comment R2-07

> Explain what advantage the proposed formulation offers over explicitly optimizing a weighted combination of team and individual rewards.

**Response.** In expectation, none: Proposition 5 shows that, with a detached critic, the gap regulariser is reward mixing with $\alpha=\lambda'/(1+\lambda')$, so any difference can come only from the estimator. We tested this directly by adding plain reward-mixing controls at the matched coefficient ($\alpha=1/3$). In the confirmatory CityFlow comparison (ten runs per method, Holm), the explicit combination was better on both criteria: Nash-MAPPO was 29.0 s [24.1, 33.8] slower than Mix-MAPPO and NashGAT-MARL 26.1 s [25.0, 27.1] slower than Mix-GAT-MAPPO, and both regularised methods were more exploitable than their mixing controls (by 29.0 and 17.8 in the network-wide best-response sum). Exploratory campaigns agree: plain mixing was faster at every coefficient tested (by 16.5--30.5 s); it was faster in 18 of 20 pre-registered operating conditions and never slower; and under heavy congestion (campaign c09) Mix-MAPPO was 64.0 s faster than NashGAT-MARL and not more exploitable. In the exact polymatrix games, where estimator differences vanish, the two coincide. The formulation therefore offers no advantage over explicit weighting; its value in the paper is the formal reduction, which predicts this outcome.

**Changes in the manuscript.**

- Proposition 5 and its consequences (Section 5).
- Mixing controls in the CityFlow protocol (F2) and in the exploratory campaigns.
- Table "Guidance for practitioners" and Discussion.

**Where.** Section 5, after Proposition 5 (p. 10, line 379); Section 7.3, F2 (p. 25, lines 716–726); Section 7.3, heavy congestion (pp. 39–40, lines 1088–1120); Discussion (p. 43, line 1162).

**Equations, propositions, tables and figures concerned.** Proposition 5 (p. 9), Table 7 (p. 25), Table 8 (p. 25), Table 10 (p. 27), Table 21 (p. 40), Table 22 (p. 42), Figure 9 (p. 18), Figure 10 (p. 19).

**Remaining limitations.** Exploitability is compared at a 20-episode best-response budget; c07 shows that the estimates grow several-fold up to 200 episodes without changing the order of IPPO, MAPPO and NashGAT-MARL, but the mixing controls were not part of c07.

## Comment R2-08

> Provide a much stronger justification for using QueueSim instead of CityFlow.

**Response.** We accept that QueueSim alone was not sufficient. CityFlow could not be built on the platform used for the original study; it has since been built on Linux (official source code, with a documented deterministic tie-breaking patch), and all seven methods were retrained in CityFlow under a protocol frozen before any run. These CityFlow results are the confirmatory results of the revision. QueueSim is kept only as the reference condition of the submitted study, its simplifications are listed, and the text states that its travel times are not comparable with CityFlow numbers.

**Changes in the manuscript.**

- Section 6, Simulator: why QueueSim was used, its limits, and the CityFlow build.
- Section 7.2 (validation) and Section 7.3 (pre-registered training in CityFlow).

**Where.** Section 6, Simulator (p. 10, line 420); Section 7.3 (p. 24, lines 684–699).

**Equations, propositions, tables and figures concerned.** Table 7 (p. 25).

**Remaining limitations.** Training uses one network (Jinan 3x4) in the confirmatory protocol; larger networks are exploratory.

## Comment R2-09

> Validate QueueSim against CityFlow using identical network configurations, traffic demand, and control policies.

**Response.** Done with identical network, demand and controllers. Rule-based controllers (FixedTime, MaxPressure) were run on six demands in both simulators, and 15 frozen policies trained in QueueSim were re-evaluated in CityFlow. Both simulators report harmonised metrics computed by shared code from per-vehicle records, and our ATT equals CityFlow's own get\_average\_travel\_time. The comparison shows where QueueSim is optimistic (under congestion) and is reported in Section 7.2.

**Changes in the manuscript.**

- New Section 7.2, "Simulator Validation: QueueSim versus CityFlow", with two tables and a figure.

**Where.** Section 7.2 (p. 21, lines 602–605); Section 7.2, rule-based controllers (p. 21, lines 606–611).

**Equations, propositions, tables and figures concerned.** Table 4 (p. 22), Table 5 (p. 22), Table 6 (p. 23), Figure 14 (p. 23).

**Remaining limitations.** Three training seeds per method for the frozen-policy comparison; the stock CityFlow build was used for this validation; QueueSim is optimistic under congestion.

## Comment R2-10

> Report comparative results for queue lengths, throughput, travel times, and spill-back behavior.

**Response.** Travel time, completed trips (throughput), halting vehicles (queues) and entry backlog are now reported for both simulators. Spill-back is decomposed into road-level saturation, lane-level blocking, insertion backlog (with storage-blocked and rate-limited bounds) and blocked discharge, using per-second lane-level instrumentation of the same runs.

**Changes in the manuscript.**

- Section 7.2: comparative table of queue, throughput and travel-time metrics; paragraphs "Spill-back and entry backlog" and lane-level diagnostics.

**Where.** Section 7.2, paragraph "Spill-back and entry backlog" (pp. 23–24, lines 645–683); Section 7.2, lane-level diagnostics (p. 23, line 657).

**Equations, propositions, tables and figures concerned.** Table 5 (p. 22), Table 6 (p. 23).

**Remaining limitations.** The diagnostics cover rule-based controllers on one network; CityFlow does not expose the lane of a waiting vehicle, so insertion backlog is bounded, not measured exactly; blocked discharge was never observed.

## Comment R2-11

> Demonstrate that the relative performance ranking of the evaluated algorithms is preserved under a more realistic simulator.

**Response.** Shown as a confirmatory test (F4): the seven methods trained in CityFlow ranked identically in CityFlow and in QueueSim (Kendall $\tau=1$; exact permutation $p=2.0\times10^{-4}$). The submitted comparison of QueueSim-trained policies re-evaluated in CityFlow ($\tau=0.8$, one discordant pair that was not distinguishable in either simulator) is kept as exploratory.

**Changes in the manuscript.**

- Section 7.3, "Cross-simulator ranking (F4)"; Section 7.2 (frozen-policy transfer); Abstract and Conclusions.

**Where.** Section 7.3, paragraph "Cross-simulator ranking (F4)" (p. 26, lines 757–765); Section 7.2, frozen-policy transfer (p. 22, lines 612–623).

**Equations, propositions, tables and figures concerned.** Table 7 (p. 25), Table 6 (p. 23).

**Remaining limitations.** The ranking concerns method means on one network and demand; we claim neither absolute equivalence of the simulators nor equivalence under heavier congestion.

## Comment R2-12

> Provide a deeper analysis of why independent PPO consistently outperforms the cooperative methods.

**Response.** We decomposed the IPPO advantage by controlled training changes (exploratory). The reward, not the critic, is the main cause: with the same central critic, the team reward of MAPPO cost 36.7 s against individual rewards, while giving IPPO the central critic made it 3.8 s faster. The budget matters too: with 1000 episodes the team-reward methods improved by 24--31 s and their gap to IPPO fell from about 30 s to 8--10 s, but IPPO remained the fastest. Plain mixing reached IPPO's level at $\alpha=1/3$ and 0.5. The answer is credit assignment under a team reward, aggravated by slower learning at the 250-episode budget; it agrees with the practical success of max-pressure-type local control when local queues are a good proxy for network delay.

**Changes in the manuscript.**

- New paragraph "Training budget, critic and mixing coefficient" (Section 7.3).
- Discussion, second and third observations.

**Where.** Section 7.3, paragraph "Training budget, critic and mixing coefficient" (p. 32, lines 909–931); Discussion (p. 43, line 1185).

**Equations, propositions, tables and figures concerned.** Table 15 (p. 33), Figure 17 (p. 33).

**Remaining limitations.** Exploratory, five seeds; one network and demand; exploitability not measured at 1000 episodes; whether the remaining gap closes with longer training is unknown.

## Comment R2-13

> Explain why graph attention does not provide a measurable advantage over the MLP-based MAPPO.

**Response.** Because the trained policies made no measurable use of their messages. In the CityFlow ablations, an MLP actor without communication, mean aggregation and a static graph were all equivalent to the full model within $\pm5$ s, and removing every message from the trained graph policies at test time did not degrade any of them (it changed ATT by less than 1.1 s). The gains reported for graph attention elsewhere therefore did not reproduce under our protocol; the Discussion lists the possible reasons and which of them the campaigns ruled out.

**Changes in the manuscript.**

- Section 7.3: ablations and message-removal test.
- Discussion, third observation.

**Where.** Section 7.3, paragraph "Communication structure and message loss" (pp. 33–34, lines 932–965); Discussion (p. 43, line 1198).

**Equations, propositions, tables and figures concerned.** Table 14 (p. 31), Table 16 (p. 34).

**Remaining limitations.** Why the messages carry no control value here (for example, sufficient local observations on this network and demand) is not identified.

## Comment R2-14

> Investigate whether the observed performance is caused by the training budget, reward design, critic architecture, or simulator characteristics.

**Response.** All four factors were tested. Simulator: the pattern persisted after training in CityFlow (confirmatory). Reward: with the same central critic, the team reward cost 36.7 s against individual rewards, and matched plain mixing reached IPPO's level. Critic: a central critic made IPPO 3.8 s faster, so the critic is not the cause. Budget: at 1000 episodes the team-reward methods improved most and the gap to IPPO shrank from about 30 s to 8--10 s without closing, and NashGAT-MARL's 250-episode advantage over MAPPO disappeared.

**Changes in the manuscript.**

- Section 7.3, paragraph "Training budget, critic and mixing coefficient".
- Discussion and Conclusions.

**Where.** Section 7.3, paragraph "Training budget, critic and mixing coefficient" (p. 32, lines 909–931); Discussion (p. 43, line 1198).

**Equations, propositions, tables and figures concerned.** Table 15 (p. 33), Figure 17 (p. 33).

**Remaining limitations.** Exploratory, five seeds per condition; one network and demand; the remaining gap at 1000 episodes is not explained.

## Comment R2-15

> Clarify the practical advantage of NashGAT-MARL when compared with simpler alternatives.

**Response.** We now answer this question directly and keep advantages specific to NashGAT-MARL separate from advantages it shares with simpler methods (new Table "Guidance for practitioners"). Specific and demonstrated: bandwidth relative to always-on graph attention (68% fewer messages in QueueSim, 54% in CityFlow, at lower or equivalent travel time); this comes from the gates, not from the exploitability penalty, and the messages had no measurable control value. Demonstrated but generic: the regulariser lowers travel time by about 15 s relative to $\lambda=0$, which is the benefit of individual credit that plain mixing supplies better at every coefficient; the constant-size graph critic, shared with GNN-MAPPO; and a smaller degradation under noise and failures, shared with MAPPO. Against baselines (confirmatory, 250 episodes), NashGAT-MARL is faster than GNN-MAPPO and MAPPO and less exploitable than GNN-MAPPO, but slower and more exploitable than IPPO and both mixing controls; the advantage over MAPPO disappears with 1000 training episodes. Across larger networks, 20 pre-registered operating conditions, and training under heavy congestion (campaign c09), no condition made it the preferable controller. Under heavy congestion it beat MAPPO by 61.4 s and had a lower raw best-response sum, and this advantage grew from nominal demand; but it remained 64--69 s slower than IPPO and Mix-MAPPO and was not less exploitable than either, which is the pattern that individual credit predicts. The Discussion closes with four lessons that generalise beyond this benchmark.

**Changes in the manuscript.**

- New Table "Guidance for practitioners" and paragraph "Lessons that generalise beyond this benchmark".
- Paragraph "Which practical advantages are demonstrated".
- Operating-regime campaign (pre-registered) and heavy-congestion campaign (c09), with tables and figures.
- Abstract, contribution 5, Discussion (Limitations) and Conclusions.

**Where.** Section 7.3, paragraph "Operating regimes" (pp. 37–38, lines 1037–1087); Section 7.3, paragraph "Heavy congestion, trained in place" (pp. 39–40, lines 1088–1120); Section 7.3, paragraph "Which practical advantages are demonstrated" (pp. 40–41, lines 1121–1147); Section 7.3, "Lessons that generalise beyond this benchmark" (pp. 42–43, lines 1148–1157); Discussion, Limitations (p. 44, lines 1231–1242).

**Equations, propositions, tables and figures concerned.** Table 22 (p. 42), Table 19 (p. 38), Table 20 (p. 39), Figure 20 (p. 39), Table 21 (p. 40), Figure 21 (p. 40), Table 17 (p. 36), Table 18 (p. 36).

**Remaining limitations.** No efficiency or stability advantage over simpler alternatives was found. The operating-regime campaign covers Jinan, the 250-episode policies and its pre-registered perturbation models (independent Gaussian noise, an unfiltered MaxPressure, unperturbed edge features for the graph actors). Campaign c09 keeps the same reward for every controller, so it stresses the network but does not test genuinely diverging objectives; it has five runs per method and one demand realisation per seed, and its comparison with nominal demand is post hoc.

## Comment R2-16

> The manuscript estimates exploitability by fine-tuning an individual agent's policy for 20 episodes and evaluating the resulting policy over five additional episodes. However, only three agents are considered. Justify the selection of these three particular intersections.

**Response.** The three agents were not chosen by a statistical design, and the revision says so. The submitted description was also wrong: in the agent order used by the code, agents 0, 1 and 5 are one corner and two edge intersections, not a corner, an edge and an interior intersection; this is corrected. The revision replaces the subset by all 12 agents for every CityFlow-trained model.

**Changes in the manuscript.**

- Section 4, Measuring Exploitability: corrected description and statement that the subset was not sampled by design.
- Network-wide best responses in Section 7.3.

**Where.** Section 4, Measuring Exploitability (p. 6, line 211); Section 7.3, network-wide exploitability (p. 27, lines 766–790).

**Equations, propositions, tables and figures concerned.** Table 10 (p. 27).

**Remaining limitations.** The QueueSim reference results still use the three-agent subset.

## Comment R2-17

> Explain whether their locations and traffic conditions make them representative of the entire network.

**Response.** They are not representative. With all 12 agents, the mean gain of the subset was 0.54 [0.34, 0.74] below the 12-agent mean (pooled over 70 runs, descriptive), so the scaled subset underestimates the network sum for every method with a positive sum (NashGAT-MARL 9.6 against 15.4), although it orders the method means almost identically (Kendall $\tau=0.90$). Gains differ little by intersection type and are not larger at more congested intersections.

**Changes in the manuscript.**

- Section 7.3, paragraph "Agents, intersection types and externalities" with a table.

**Where.** Section 7.3, paragraph "Agents, intersection types and externalities" (p. 30, lines 853–866).

**Equations, propositions, tables and figures concerned.** Table 13 (p. 30).

**Remaining limitations.** Local congestion is measured by the agent's baseline return (queue-based), not by a separate queue log.

## Comment R2-18

> Evaluate exploitability across all agents, or provide a statistically justified sampling strategy.

**Response.** Exploitability is now evaluated for all 12 agents of every CityFlow-trained model (70 models, 840 deviations), with paired evaluation on 20 common episodes and a confidence interval per agent; these estimates are the confirmatory exploitability results (F2, F3).

**Changes in the manuscript.**

- Section 7.3, "Network-wide exploitability (F2, F3)" with two tables.

**Where.** Section 7.3, paragraph "Network-wide exploitability (F2, F3)" (p. 27, lines 766–790).

**Equations, propositions, tables and figures concerned.** Table 10 (p. 27), Table 11 (p. 27).

**Remaining limitations.** Estimates are lower bounds within the policy class at a 20-episode budget and are strongly conservative (see R2-19); they do not certify an equilibrium.

## Comment R2-19

> Investigate the sensitivity of the estimated exploitability to the number of best-response training episodes.

**Response.** Measured for IPPO, MAPPO and NashGAT-MARL (three runs each, all 12 agents) at 20, 50, 100 and 200 best-response episodes with the same paired evaluation episodes. The estimates did not converge: every run rose at every step, close to linearly in log(budget); 200 episodes gave 6 times (MAPPO) and 12 times (NashGAT-MARL) the 20-episode sums, and IPPO rose from about 0 to 20.3 [13.1, 27.4]. The order IPPO < NashGAT-MARL < MAPPO was the same at every budget. The manuscript now calls the 20-episode values strongly conservative lower estimates and states that IPPO is exploitable too.

**Changes in the manuscript.**

- Section 7.3, "Best-response budget and initialisation" with a table and a figure.
- Section 4, Abstract and Conclusions.

**Where.** Section 7.3, paragraph "Best-response budget and initialisation" and the four paragraphs that follow (pp. 28–30, lines 806–852); Section 4 (p. 6, line 218).

**Equations, propositions, tables and figures concerned.** Table 12 (p. 28), Figure 15 (p. 29).

**Remaining limitations.** Exploratory, three runs per method; no plateau was reached, so even the 200-episode values are lower estimates; the mixing controls were not part of this campaign.

## Comment R2-20

> Report uncertainty associated with best-response optimization and evaluation.

**Response.** Both sources are now reported. Evaluation uncertainty: per-agent paired $t$-intervals over 20 common evaluation episodes, the number of agents with intervals above or below zero, and between-run intervals with runs as units. Optimisation uncertainty: a second independent initialisation of the deviation learner at 20, 50 and 100 episodes. At 20 episodes it accounts for 14% (MAPPO) and 26% (NashGAT-MARL) of the variance of the network sum, and NashGAT-MARL's per-agent gains are not reproducible; from 50 episodes the share is 1--5%. No method mean moved by more than 8.3 and the method order never changed.

**Changes in the manuscript.**

- Section 7.3, "What the estimates do and do not show" and "Best-response budget and initialisation".

**Where.** Section 7.3, paragraph "What the estimates do and do not show" (p. 28, lines 791–805); Section 7.3, paragraph "Best-response budget and initialisation" and the four paragraphs that follow (pp. 28–30, lines 806–852).

**Equations, propositions, tables and figures concerned.** Table 10 (p. 27), Table 12 (p. 28).

**Remaining limitations.** One initialisation per run in the confirmatory tests; three runs per method for the initialisation study.

## Comment R2-21

> Clarify the distinction between architectural scalability and performance generalization.

**Response.** We now distinguish the two. Architectural scalability holds by construction: the shared actors run unchanged on any network, and the graph critic has a constant size. Performance generalisation is an empirical question, and the answer is negative here: on Hangzhou the transfer loss of the graph actor (17.9 s) was no smaller than that of the MLP actors (18.8--23.2 s), and on New York fine-tuning degraded NashGAT-MARL while IPPO improved.

**Changes in the manuscript.**

- Paragraph distinguishing architectural scalability from performance generalisation (Section 7, Robustness and Transfer).
- Section 7.3, "Larger networks, transfer and fine-tuning"; Complexity (Section 5).

**Where.** Section 7, Robustness and Transfer (p. 17, line 546); Section 7.3, paragraph "Larger networks, transfer and fine-tuning" (pp. 34–36, lines 966–1036).

**Equations, propositions, tables and figures concerned.** Table 17 (p. 36), Table 18 (p. 36), Figure 19 (p. 37).

**Remaining limitations.** Exploratory; three networks; architectural scalability is measured as cost, not as performance.

## Comment R2-22

> Provide repeated evaluations on the larger networks.

**Response.** Repeated evaluations are now reported on both larger networks in CityFlow. Hangzhou 4x4: all 70 Jinan-trained models transferred, the five original methods trained on Hangzhou with five seeds, and the ten actors per method of IPPO, MAPPO and NashGAT-MARL re-evaluated on common episodes. New York 28x7: the same 30 actors evaluated zero-shot on common episodes, and three runs each of IPPO and NashGAT-MARL fine-tuned for 50 episodes. The effect of using different episode seeds for the fine-tuned runs was estimated and is small.

**Changes in the manuscript.**

- Section 7.3, "Larger networks, transfer and fine-tuning" with a table and a figure.

**Where.** Section 7.3, paragraph "Larger networks, transfer and fine-tuning" (pp. 34–36, lines 966–1036).

**Equations, propositions, tables and figures concerned.** Table 17 (p. 36), Figure 19 (p. 37).

**Remaining limitations.** Exploratory; five Hangzhou runs and three New York fine-tuning runs per method; no rule-based reference on these networks in CityFlow; New York uses a heavily oversaturated published demand.

## Comment R2-23

> Report variability across different demand conditions.

**Response.** Variability across demand conditions is now reported with the between-seed standard deviation, for ten seeds in CityFlow (two other Jinan flow files and +30% demand) and five seeds in QueueSim. The submitted claim that the ranking was unchanged across demands has been corrected. Graded demand levels are covered by the pre-registered operating-regime campaign (up to x1.5 and two directional demands), and training under x1.5 demand by campaign c09.

**Changes in the manuscript.**

- Robustness table (QueueSim) and CityFlow robustness table with between-seed SD.
- Operating-regime and heavy-congestion campaigns (Section 7.3).

**Where.** Section 7, Robustness and Transfer (pp. 17–18, lines 536–562); Section 7.3, paragraph "Robustness and transfer" (p. 26, lines 734–743).

**Equations, propositions, tables and figures concerned.** Table 2 (p. 18), Table 9 (p. 26), Table 19 (p. 38), Table 21 (p. 40).

**Remaining limitations.** Demand variants on one network.

## Comment R2-24

> Explain why zero-shot transfer does not provide a performance advantage.

**Response.** Measured and explained as far as the data allow. Transfer cost every method 18--23 s on Hangzhou relative to training there, and the graph actor did not lose less than the MLP actors; on New York NashGAT-MARL was 71.5 s slower than IPPO and equal to MAPPO, and fine-tuning degraded it. Four explanations are stated as hypotheses, none tested by intervention: out-of-distribution observations (much longer queues at a fixed observation scale); messages without control value, so no route to a graph advantage; credit dilution of the team reward over 196 agents; and fine-tuning with an untrained critic and gap term.

**Changes in the manuscript.**

- Section 7.3, "Larger networks, transfer and fine-tuning".
- Discussion.

**Where.** Section 7.3, paragraph "Larger networks, transfer and fine-tuning" (pp. 34–36, lines 966–1036).

**Equations, propositions, tables and figures concerned.** Table 17 (p. 36), Figure 19 (p. 37).

**Remaining limitations.** The explanations remain hypotheses; isolating them would need new runs outside the frozen protocol.

## Comment R2-25

> Include computational measurements for training and inference as network size increases.

**Response.** Training and inference costs were measured on Jinan 3x4 (12), Hangzhou 4x4 (16) and New York 28x7 (196 intersections) for the five original methods: parameters of actor and critic, episode, simulator and update time, and the median time of one joint actor forward pass. Inference stayed below 1.3 ms per network decision for every method (NashGAT-MARL 0.77, 0.69 and 1.26 ms), negligible against the 10 s decision interval. The centralised MAPPO critic grows by 4,224 parameters per intersection, to 837,001 on New York, whereas the graph critic stays at 36,361; the update therefore took 8.2 s per episode for NashGAT-MARL against 19.9 s for MAPPO and 0.9 s for IPPO.

**Changes in the manuscript.**

- Complexity paragraph (Section 5).
- Cost table in Section 7.3.

**Where.** Section 5, Complexity (p. 10, lines 395–409); Section 7.3, paragraph "Larger networks, transfer and fine-tuning" (pp. 34–36, lines 966–1036).

**Equations, propositions, tables and figures concerned.** Table 18 (p. 36).

**Remaining limitations.** One episode and one machine (Colab CPU) per measurement; GPU not measured.

## Comment R2-26

> Provide a more detailed analysis of the relationship between communication, traffic conditions, and agent decisions.

**Response.** Reported as associations in the learned stochastic policies, together with an interventional test. NashGAT-MARL's gates transmitted at about 46% of decisions, independently of the sender's local queue, whereas Mix-GAT-MAPPO transmitted less when its queue was long. Receiving messages was not associated with phase switching for NashGAT-MARL. Removing all messages changed no method's travel time, so the messages did not drive the decisions in a way that mattered for traffic.

**Changes in the manuscript.**

- Section 7.3, "Communication structure and message loss" with a table and a figure.

**Where.** Section 7.3, paragraph "Communication structure and message loss" (pp. 33–34, lines 932–965).

**Equations, propositions, tables and figures concerned.** Table 16 (p. 34), Figure 18 (p. 34).

**Remaining limitations.** Associations, not causal effects; one network and demand.

# Reviewer 3

## Comment R3-01

> 1) In the abstract recommend to change from "jointly learned plan…" to "jointly learned policy”

**Response.** Thank you; changed to "jointly learned policy". The Abstract was later shortened to 200 words, as required by the journal; the requested wording is kept in the shortened version.

**Changes in the manuscript.**

- Abstract.

**Where.** Abstract (p. 1, line 4).

**Remaining limitations.** None.

## Comment R3-02

> 2) Also suggest to change from "penalized for messages…" to "penalized for message transmission….."

**Response.** Thank you; changed to "penalised for message transmission" (British spelling, as in the rest of the paper). The Abstract was later shortened to 200 words, as required by the journal; the requested wording is kept in the shortened version.

**Changes in the manuscript.**

- Abstract.

**Where.** Abstract (p. 1, line 6).

**Remaining limitations.** None.

## Comment R3-03

> 3) Also suggest to change from "so this form..." to "; thus, this form..." to improve academic sentence structure.

**Response.** Thank you; the sentence now reads "...the selfish policy gradient; thus, this “Nash-aware” training is reward mixing...". The Abstract was later shortened to 200 words, as required by the journal; the requested wording is kept in the shortened version.

**Changes in the manuscript.**

- Abstract.

**Where.** Abstract (p. 1, line 10).

**Remaining limitations.** None.

## Comment R3-04

> 4) Also suggest changing from "real-derived….." to "real-world derived…."

**Response.** Thank you; changed to "real-world-derived", hyphenated as a compound modifier before the noun, in the Abstract, Introduction and Conclusions. The Abstract was later shortened to 200 words, as required by the journal; the requested wording is kept in the shortened version.

**Changes in the manuscript.**

- Abstract, Introduction, Conclusions.

**Where.** Abstract (p. 1, line 11); Conclusions (p. 44, line 1249).

**Remaining limitations.** None.

## Comment R3-05

> 5) In the conclusion section, recommend changes from “It did not outperform team-reward MAPPO, and it did not outperform..." to "However, it did not outperform team-reward MAPPO, nor did it outperform..."

**Response.** Thank you; the Conclusions now read "However, it did not outperform team-reward MAPPO, nor did it outperform independent PPO...".

**Changes in the manuscript.**

- Conclusions.

**Where.** Conclusions (p. 45, line 1251).

**Remaining limitations.** None.

## Comment R3-06

> 6) Also recommend to change from "reduced messages by 68% against an always-on graph" to "...reduced message transmission by 68% against an always-on graph baseline"

**Response.** Thank you; the Conclusions now read "reduced message transmission by 68% relative to an always-on graph-attention baseline". The shortened Abstract uses the same wording for the range found in the two simulators ("reduced message transmission by 54--68% relative to always-on graph attention").

**Changes in the manuscript.**

- Abstract, Conclusions.

**Where.** Conclusions (p. 44, line 1250); Abstract (p. 1, line 13).

**Remaining limitations.** None.

## Comment R3-07

> 7) Also suggest to change from "requires two things" to "requires two conditions" (or requirements).

**Response.** Thank you; changed to "requires two conditions: regularisers that act through the other agents' policies, and benchmarks in which local and collective objectives genuinely conflict".

**Changes in the manuscript.**

- Conclusions.

**Where.** Conclusions (p. 45, line 1254).

**Remaining limitations.** None.
