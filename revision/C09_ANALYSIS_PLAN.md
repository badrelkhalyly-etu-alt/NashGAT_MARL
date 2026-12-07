# c09_conflict — analysis plan (written 2026-12-07, before any c09 run)

**Status.** c09 is an exploratory campaign of the frozen protocol v1.1 (§9). Its design is fixed there and in `scripts/revision/run_campaign.py` at commit `128ae4c022a4c14313676ca47ef672388c274d5b`; neither is changed. Protocol §9 fixes the statistics: exploratory, no confirmatory test, no Holm family, 95 % confidence intervals only. This plan only states, before the data exist, which quantities will be computed and how they will be read. Every quantity is descriptive; nothing here is a hypothesis test that could change F1–F4.

## 1. Design (from the protocol; not changed)
- Demand: the Jinan real flow ×1.5 (`demand_scale=1.5`) with ±30 s uniform departure jitter (`departure_jitter=30`), as the c04 ×1.3 condition.
- Methods: IPPO, MAPPO, NashGAT-MARL, Mix-MAPPO (α = 1/3) — seeds 0–4, 250 training episodes each, trained **under** this demand.
- Evaluation: CRN protocol, 20 stochastic episodes (as c04 without the robustness suite).
- Best response: 12 agents, budget 20 episodes, 20 paired evaluation episodes (`run_br.py`, `network_best_response`), computed on each c09 model **in the same stressed environment** (`load_run` rebuilds the environment from the run's `config.json`, including the demand scale and jitter).
- Not in c09 (by the frozen design): Mix-GAT-MAPPO, GNN-MAPPO, Nash-MAPPO; heterogeneous objectives between controllers; any change to the reward.

**What c09 can and cannot answer.** It tests whether the welfare–stability relation observed at nominal demand (c04/c06: exploitability rising with travel time, IPPO and mixing best on both) changes under heavy congestion, where queues spill back and individual and collective interests can diverge more. It does **not** create controllers with genuinely different objectives; a strategic conflict in that stronger sense remains outside the frozen protocol.

## 2. Unit and comparisons
- Unit: the training run (5 per method). Episodes, agents and decisions are never replicates.
- Between methods: Welch 95 % CI of the difference of run means, NashGAT-MARL minus each other method; Hedges' g as effect size. Equivalence only by TOST at ±5 s ATT.
- Change from nominal demand (same method, same seeds 0–4): c09 run mean minus the c04 run mean (c04 nominal evaluation, seeds 20000–20019 per the CRN protocol), Welch CI across runs (the runs are different trainings, so the comparison is unpaired). Best-response sums: c09 minus c06 (same budget 20, same agents, nominal demand), Welch CI.

## 3. Quantities
**Collective performance.** ATT (primary descriptive), throughput, entry backlog at the horizon, team return J_sum.

**Individual performance and equity** (from `J_per_agent`, mean over the 20 evaluation episodes per run):
- worst-agent return (min over the 12 agents);
- spread (max − min) and the Gini coefficient of the per-agent mean queue (−J_i scaled to queue units; queues are non-negative);
- these are descriptive; no threshold is attached.

**Exploitability.** Raw best-response sum Σ_k δ̂_k (primary for exploitability, as F3), clipped sum (secondary, biased upwards), number of agents whose CI is above zero. c07 showed that a 20-episode budget gives strongly conservative lower estimates; they are compared only at equal budget.

**Welfare–stability relation.** Across the 20 c09 models: Spearman correlation between ATT and the raw best-response sum, with a bootstrap CI over runs (2000 resamples, seed 0); compared descriptively with the same correlation on the c04/c06 models of the same four methods and seeds 0–4.

**Congestion mechanism** (protocol: described, not assumed): `spillback_frac`, `max_occupancy`, `mean_backlog`, `n_entry_backlog`; for NashGAT-MARL, messages per agent and decision.

## 4. Reading rules (fixed now)
- A specific benefit of NashGAT-MARL under conflict would require it to be better than **both** MAPPO and Mix-MAPPO on ATT (CI below −5 s) or on exploitability (CI below 0), not only better than one of them.
- An advantage over MAPPO only is reported as a benefit of individual credit, which Mix-MAPPO also supplies (Proposition 5).
- If NashGAT-MARL is not better than Mix-MAPPO and IPPO, the response states that heavy congestion did not reveal a specific advantage.
- Training under ×1.5 may fail to converge in 250 episodes; convergence is described from the last 25 training episodes, as in c11.
- Results concern Jinan 3×4, this demand transformation and this budget; they do not generalise to heterogeneous objectives.

## 5. Integrity
- The audit checks, as for c04–c11: manifest and commit, one `DONE.json` per job with the 128ae4c identity, the configuration equal to c04 except `demand_scale` and `departure_jitter`, each best response bound to the hash of its own c09 model, the same scheduled vehicles across methods per evaluation seed, conservation, and the CityFlow build.
- Failed or incomplete jobs are reported and their runs are not analysed.
