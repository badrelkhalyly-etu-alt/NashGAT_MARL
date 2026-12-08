---
title: "Cover Letter"
subtitle: "Resubmission of manuscript mathematics-4691211 (major revision)"
---

To the Academic Editor, *Mathematics* (MDPI)

**Manuscript ID:** mathematics-4691211

**Title:** Exploitability-Aware Graph-Attention Multi-Agent Reinforcement Learning for Traffic-Signal Control: A Formal Reduction and a Measurement Study

**Authors:** Badr El Khalyly and Zouhair Ibn Batouta

Dear Academic Editor,

Thank you for the opportunity to revise our manuscript. We thank the three reviewers for their detailed reports. We have answered all 39 comments. The attached Response to the Reviewers gives each comment verbatim, our answer, the changes made, their page and line numbers in the revised manuscript, and any remaining limitation.

The reviewers' main concerns were:

- the theoretical contribution and the practical informativeness of the exploitability bounds;
- whether the method is reward shaping rather than equilibrium learning;
- the reliance on a custom mesoscopic simulator (QueueSim) instead of CityFlow;
- the use of three agents and a 20-episode budget to estimate exploitability;
- the small number of seeds in the ablations;
- the practical advantage of the method over simpler alternatives.

We addressed them as follows.

1. **Theory.** We state explicitly that Proposition 1 follows from the performance-difference lemma. We show that its concentrability factor may be infinite and make no numerical use of it. We add an additive bound without density ratios (Proposition 2), together with an exact study of how informative it is, and a corollary for mixing dynamics. Proposition 5 (Proposition 4 of the submitted version) now shows that, with a detached critic, the gap regulariser is reward mixing in expectation, and identifies what it lacks relative to the gradient of the exploitability. The paper now presents the method as reward shaping, not as a Nash-equilibrium learning algorithm.

2. **Simulator.** We validated QueueSim against CityFlow with identical networks, demands and controllers. All seven methods were then retrained in CityFlow under an experimental protocol whose design and statistics were fixed, by hash, before any run. The confirmatory results are four Holm-corrected test families over ten seeds per method.

3. **Exploitability.** Best responses are now estimated for all 12 agents of every trained model, with paired evaluation episodes and per-agent intervals. We also measured the sensitivity to the best-response budget (20 to 200 episodes) and to the initialisation of the deviation learner.

4. **Mechanisms and practical value.** Exploratory campaigns, all labelled as such, cover:
   - ablations with ten seeds;
   - training budget, critic and reward;
   - the communication structure;
   - larger networks, with training and inference cost;
   - a pre-registered operating-regime campaign (observation noise, link failures, demand levels);
   - training under heavy congestion.

   A new table gives practitioners guidance on when each method is preferable.

The revision reports negative results as prominently as positive ones. NashGAT-MARL used 54–68% fewer messages than always-on graph attention and was faster than MAPPO at the 250-episode budget. However, independent PPO and plain reward mixing were faster and less exploitable, and no condition we tested made NashGAT-MARL the preferable controller. We believe that the formal reduction, which predicts this outcome, together with a transparent, pre-registered measurement study, is a useful contribution to the journal's readership.

All code, the frozen protocol and its hash, the analysis scripts, the per-run results and their provenance records are available in the public repository named in the Data Availability Statement (https://github.com/badrelkhalyly-etu-alt/NashGAT_MARL, tag `revision-mathematics-4691211-v2`). The Supplementary Materials list the provenance of every campaign and the per-run values behind the main tables.

**Files submitted:** the revised manuscript (clean version and a version with tracked changes), the Response to the Reviewers, the Supplementary Materials, and this letter.

The manuscript has not been published and is not under consideration elsewhere. All authors have approved the revised version.

Yours sincerely,

Badr El Khalyly (corresponding author), on behalf of both authors

Hassan II University, Casablanca, Morocco
