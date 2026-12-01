# Experimental protocol and statistical analysis plan

**Status: DRAFT v0 — NOT FROZEN.** It will be frozen (git tag `protocol-frozen-v1`) after (i) the full reviewer reports are integrated and (ii) Colab cost benchmarks (notebook 01) are available. Confirmatory runs start only after the freeze; anything run before is labelled *exploratory*.

## 1. Research questions
- **RQ1 (primary, confirmatory).** On Jinan 3×4 in CityFlow, under equal budgets, how do IPPO, MAPPO, GNN-MAPPO, Nash-MAPPO, NashGAT-MARL and the two explicit reward-mixing baselines rank in average travel time (ATT)?
- **RQ2 (confirmatory).** Does the detached-critic gap regulariser differ from (a) plain reward mixing with α matched as in §5, and (b) the gradient-matched control?
- **RQ3 (confirmatory).** Network-wide exploitability (all 12 agents) of the principal methods, and its relation to welfare.
- **RQ4 (confirmatory).** Do QueueSim and CityFlow agree on (i) the ranking of methods (Kendall τ, with a bootstrap CI over seeds) and (ii) the metrics of rule-based and frozen policies?
- **Exploratory.** Mechanisms (training budget, critic, attention, gates), communication analysis, conflict scenarios, scalability.

## 2. Units and sample sizes
- Experimental unit = **one independent training run (seed)**. Evaluation episodes, agents and decisions are sub-samples. They are averaged within a run and never treated as independent replicates.
- Main comparison: **10 seeds per method** (seeds 0–9). Ablations: 10 seeds. Mechanism studies: 5 seeds (exploratory).
- Evaluation: **20 stochastic episodes per trained model**, plus 1 greedy episode. QueueSim is deterministic given the actions, so stochasticity comes from the policy. CityFlow uses its own seed, fixed per evaluation episode index → **common random numbers** across methods.
- Training budget: 250 episodes (as in the original). Longer budgets (500/1000) are exploratory, by checkpoint continuation.

## 3. Metrics
- **Primary:** ATT over all vehicles scheduled before 3600 s. The definition is harmonised across backends: unfinished and uninserted vehicles count their elapsed time. Both conventions are reported.
- **Secondary:** waiting time, queue per intersection, throughput, completion rate, residual vehicles, spill-back time, Σ_i J_i, delivered messages per agent per decision, Ê_BR.

## 4. Exploitability estimation
- All 12 agents. Deviation = PPO fine-tuning of a copy of π_k (same information, same action space including the gate), with π_{−k} frozen.
- Budgets: 20 episodes (all models), plus {50, 100, 200} on a pre-specified subset (3 methods × 3 seeds), with 2 independent best-response initialisations each.
- **Separate episodes** for best-response training, model selection (last iterate; no selection on evaluation data) and evaluation (20 fresh episodes, paired with the baseline through common random numbers).
- Reported: unclipped per-agent gains δ̂_k with CIs, their sum, the clipped sum, and per-agent normalisation (Σ/n). The clipped sum is labelled biased. An estimate is never called a certificate.
- Estimator validation: the same pipeline on exact games with known NashConv (Phase 1.5).

## 5. Reward-mixing baselines
- **Plain mixing:** PPO on r_mix,i = (1−α) r̄ + α r_i, with α ∈ {0.1, 0.3, 0.5} fixed beforehand.
- **Gradient-matched control:** the same PPO team term plus λ · (all-action individual policy gradient on Q̂_i)/σ_A, implemented **without** the gap/max term. It must reproduce the regulariser's gradient exactly; a unit test checks that the gradients are equal.

## 6. Statistical tests
- Confirmatory families: (F1) NashGAT-MARL vs each other method on ATT; (F2) the regulariser vs mixing baselines on ATT and on Σ_k δ̂_k; (F3) exploitability between principal methods.
- Welch t-tests on per-seed means, with **Holm correction within each family**, α = 0.05. Mann–Whitney tests as sensitivity analysis. Hedges' g with a bootstrap CI.
- CIs: Student-t, plus a percentile bootstrap (10,000 resamples of seeds) when t-intervals cross physical bounds.
- Equivalence is claimed only through TOST, with margins set beforehand: ATT ±5 s; Ê_BR per agent ±0.5.
- Missing data: a technically failed run is resumed from its checkpoint. A run that cannot be completed is reported as missing with its reason. Diverged runs are **kept**, and the collapse rate is reported (collapse = final ATT > FixedTime ATT).
- No optional stopping: seed counts are fixed in advance.

## 7. Reference conditions preserved
All original hyper-parameters (Section 6 of the submitted manuscript) and the original QueueSim results (tag `submitted-mathematics-4691211`) are kept unchanged as the reference condition.
