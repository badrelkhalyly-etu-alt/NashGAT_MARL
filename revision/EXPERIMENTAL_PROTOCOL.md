# Experimental protocol and statistical analysis plan

**Status: FROZEN v1.1 (2026-12-02).** v1.0 was frozen after the analysis of the Colab results of `c02_scaling`, `c02_pilot` and `c03_simulator_validation` (commit 8035f7e; `revision/ANALYSIS_C02_C03.md`). `revision/PROTOCOL_FROZEN.json` holds the SHA-256 of this file. Every long campaign (`c04`–`c11`) refuses to run from a commit where the hash does not match, **and** until the technical validation of §8 has passed at that same commit (`scripts/revision/run_campaign.py`, `technical_validation`). Anything run before is *exploratory* or *technical validation*. The confirmatory content (§1–§6) was fixed from technical results only (resume failure, scaling, simulator agreement, spill-back diagnosis). No c03 method result was used to choose a configuration, a metric or a comparison; the original five methods and both reward-mixing controls are kept.

Changes in v1.1 (from v1.0, before any confirmatory run; proposition numbers now follow the revised manuscript, where submitted Proposition 4 is Proposition 5): the 39 original reviewer comments became available (`revision/reviewers/original_reviewer_comments.txt`, SHA-256 `afeafdb1f0f59741ea37067a1dbc0fbaf3a2f51d260296cf9920a9633f4a6575`). v1.0 had been written from paraphrases, so its coverage was checked comment by comment (§12). Four requests were not explicitly covered: inference cost as the network grows (R2-25), the relation between communication, traffic conditions and decisions (R2-26), the stability of the learned communication structure across training runs (R1-04), and whether the sampled intersections are representative (R2-17). Each is added as an **exploratory, descriptive** output of a campaign that was already planned (c10, c11, c06), without new training runs. Nothing in §1–§6 that is confirmatory changes: research questions, primary metric, methods, seeds, comparison families, tests and margins are identical to v1.0. Two technical changes are also recorded: the determinism check of §2a compares the vehicle-level state and reports the patch's impact on aggregate metrics, and a completed job is skipped only after every artefact listed in its `DONE.json` is re-verified (§10). Scientific justification: the reviewers' explicit requests take precedence over the paraphrase-based plan; additions are limited to analyses of runs the protocol already requires, so the confirmatory results cannot be influenced by them.

Changes in v1.0 (from draft v0.3): RQ4 and F4 now use a matched seed-block bootstrap and an exact permutation test (§6), because c03 showed that with few seeds the original independent bootstrap is coarse; the c03 result itself is reported as exploratory (n = 3 policies per method); the CityFlow build is fixed to `deterministic-v1` (§2a); the spill-back metric is kept unchanged and its limits are stated, with lane-level diagnostics added as exploratory (§3); the c07 design is fixed (§4); the worker count is declared operational (§8); §11 records how the open decisions were settled.

## 1. Research questions
- **RQ1 (primary, confirmatory).** On Jinan 3×4 in CityFlow, under equal budgets, how do IPPO, MAPPO, GNN-MAPPO, Nash-MAPPO, NashGAT-MARL and the two explicit reward-mixing controls compare in average travel time (ATT)?
- **RQ2 (confirmatory).** Does the detached-critic gap regulariser differ from plain reward mixing with the matched coefficient α = λ/(1+λ) = 1/3, in the MLP version (Nash-MAPPO vs `mix_mappo`) and in the gated-GAT version (NashGAT-MARL vs `mix_gat_mappo`)?
- **RQ3 (confirmatory).** Network-wide exploitability (all 12 agents) of the methods in RQ1, and its relation to welfare.
- **RQ4 (confirmatory).** Do the two simulators rank the seven CityFlow-trained methods of c04 the same way when the same frozen policies are also evaluated in QueueSim (Kendall τ between method means, F4)? The harmonised metrics of rule-based and frozen QueueSim-trained policies under identical demand (c03, completed) are reported descriptively.
- **Exploratory.** Mechanisms behind the IPPO result (training budget 1000, critic, attention, gates), mixing-coefficient sweep α ∈ {0.1, 0.5} (1/3 in c04), communication analysis, demand stress, scalability, spill-back diagnostics (c03b), and the c03 frozen-policy transfer (3 seeds per method).

## 2. Units and sample sizes
- Experimental unit = **one independent training run (seed)**. Evaluation episodes, agents and decisions are sub-samples. They are averaged within a run and never treated as independent replicates.
- Main comparison (`c04`): **7 learned methods × 10 seeds** (seeds 0–9), 250 training episodes each, the original hyper-parameters, CityFlow. FixedTime and MaxPressure are deterministic references (one run each per demand).
- Evaluation of each trained model (`--eval-protocol crn`): **20 stochastic episodes plus 1 greedy episode** in the nominal condition; 10 episodes per robustness or transfer condition. Episode e of condition c runs under the seed 20000 + 1000c + e for every method. This gives **common random numbers**: the action sampling, gates, link failures and observation noise of episode e are driven by the same random stream in every method.
- Cross-simulator evaluation: every c04 (CityFlow-trained) and c03 (QueueSim-trained) model is also evaluated in the other simulator, on 10 paired episodes plus 1 greedy episode.
- Ablations: 10 seeds. Mechanism studies: 5 seeds (exploratory).

## 2a. Simulator build and reproducibility guarantee
- All CityFlow results of v1.0 use CityFlow 81ee0f4 with pybind11 v2.13.6 and the `deterministic-v1` patch (`scripts/patch_cityflow_determinism.py`). Two sorts whose ties were broken by heap addresses are made total orders by the seeded vehicle priority: vehicles entering a lane in the same second at equal distance, and lane-change signals. This is the identified cause of the cross-process resume divergence of `c02_pilot` at 8035f7e: episodes 0–2 were identical and episode 3 diverged, although every Python, NumPy and PyTorch random stream, the optimiser state and the environment state are restored, and PyTorch runs single-threaded. Run identities include the build variant and the SHA-256 of the compiled module, and results of different builds are never combined.
- Guarantee required before any long campaign (§8), on the Colab runtime:
  1. The patched simulator replays an open-loop episode bit-identically across processes and heap layouts (`c02_determinism`).
  2. Two independent uninterrupted training runs, and one interrupted and resumed run, have bit-identical histories and final weights (`c02_pilot`, 6 episodes, interruption after 3).

  If either check fails, no long campaign runs and this protocol is revised (v1.2). Runs must then complete in one process or restart from scratch, and the reproducibility guarantee is stated as distributional only.
- What `c02_determinism` checks, and its limits (v1.1):
  - *Compared state.* After every decision: the ordered vehicle list of every lane (the order is exactly what the tie-break decides), the exact speed and distance of every vehicle, the set of vehicles including those waiting to be inserted, and the clock; the v1.0 lane-count digest is kept alongside.
  - *Conditions.* Two processes with different heap layouts and hash seeds, and one episode with a second engine interleaving allocations.
  - *Limits.* It is a test, not a proof: one demand, one environment seed, open-loop actions. CityFlow's internal random-number state is not compared directly; a divergence that never reaches the vehicle state is not detected. The closed-loop path (policy, learning, checkpoints) is covered by `c02_pilot`, not by the probe.
  - *Impact of the patch on aggregate metrics (descriptive, never a gate).* The patch only orders vehicles that enter a lane in the same second at exactly equal distance, which the stock build leaves to memory layout; the patched build is therefore one admissible ordering of the stock dynamics. Two comparisons are reported: (i) open-loop episodes for three further action seeds in both builds and both processes, giving the patched-minus-stock difference next to the stock build's own cross-process variability; (ii) the FixedTime and MaxPressure runs of c03 (stock build, six demands) repeated with the patched build, with QueueSim rows as a control that must not change.
- **Original versus patched build.** The CityFlow results of c03 (commit 8035f7e) used the **stock** build (CityFlow 81ee0f4 with pybind11 v2.13.6, no other change). They are a separate, completed campaign, labelled "CityFlow (stock build)" wherever they are reported, and are never pooled with results of the `deterministic-v1` build used from c02_determinism/c02_pilot at v1.1 onwards. Every CityFlow-trained run records `cityflow_variant` and the module SHA-256 in its identity; the build log of every session is exported with the results.

## 3. Metrics (harmonised; `nashgat/envs/accounting.py`, validated by `scripts/revision/validate_metrics.py`)
- **Primary: ATT** over all vehicles generated before the horizon (3600 s). A completed trip counts arrival minus scheduled departure. Vehicles still in the network, or still waiting to be inserted, count the horizon minus scheduled departure (censored). This is exactly CityFlow's `get_average_travel_time`, checked to 1e-6, and the definition used by QueueSim.
- **Secondary**:
  - waiting time per vehicle: halted seconds on road lanes plus seconds in the entry backlog;
  - delay of completed trips: travel time minus free-flow time;
  - ATT of completed trips, reported only together with the completion count;
  - completed, in-network and entry-backlog vehicles, with the conservation identity checked in every episode;
  - mean halting vehicles and mean entry backlog;
  - spill-back: share of road-seconds at ≥ 90 % of jam storage, plus the maximum occupancy (definition unchanged; see the limitation below);
  - final movement queue;
  - Σ_i J_i;
  - delivered messages per agent per decision;
  - the best-response gains of §4.
- **Spill-back limitation (from c03).**
  - *Observation.* The road-level spill-back share is 0 in every CityFlow configuration. This includes FixedTime at +30 % demand, where CityFlow's entry backlog reaches 590–623 vehicles (QueueSim: 43–62).
  - *Why this is not evidence of no blocking.* CityFlow blocks per lane, while QueueSim has no lanes and blocks per road:
    - each Jinan lane serves one turning movement;
    - a lane accepts a vehicle only when its last vehicle is more than 10 m from the lane start or moving at ≥ 2 m/s;
    - the boundary inserts at most one vehicle per lane per second, and only when the last vehicle is more than 7.5 m away.

    A lane can therefore block while its road stays below 90 % of the road's storage; CityFlow's maximum road occupancy was 0.41.
  - *Consequence.* The metric is not comparable across simulators and is not used to compare them. It is kept, unmodified, as a QueueSim-model quantity.
  - *Diagnostics.* `c03b_spillback` (exploratory) measures:
    - lane-level start blocking;
    - blocked discharge on green, with a common definition;
    - the entry backlog split into storage-blocked and rate-limited vehicle-seconds.
  - *Reporting.* End-of-episode entry backlog is reported together with the time-averaged backlog. The ±30 s jittered demands clip departures to [0, 3599] s, which places 10–21 vehicles at t = 3599 s (seeds 11–13) in both simulators.
- The two simulators define "halted" differently. In CityFlow it means speed < 0.1 m/s on a road lane; in QueueSim, being in a point queue. Waiting times are therefore compared as *harmonised but not identical* quantities, and ATT, delay and vehicle counts are the primary cross-simulator metrics.

## 4. Exploitability estimation (`network_best_response`, `scripts/revision/run_br.py`; campaign `c06`)
- All 12 agents. The deviation is a PPO fine-tuning of a copy of the shared actor, used by agent k only (same information, same action space including the gate), while π_{−k} is frozen.
- Budget: 20 training episodes for all models (`c06`).
- Sensitivity analysis (`c07`, exploratory, 54 jobs) on a pre-specified subset:
  - methods and seeds: IPPO, MAPPO and NashGAT-MARL × c04 seeds 0, 1, 2;
  - agents: **all 12** (no agent selection);
  - budgets 50 and 100: 2 independent initialisations each (deviation-training streams `--dev-seed-offset` 0 and 1);
  - budget 200: 1 initialisation;
  - budget 20: a second initialisation.
- **Separate random streams.** Deviation training uses its own stream (seed 10,000,000 + 1000·seed + k). Evaluation uses 20 fresh seeds (50,000 + e), shared by the baseline and every deviation, so the evaluation is paired. There is no model selection: the last iterate is evaluated.
- Reported:
  - per-agent paired gains δ̂_k, each with a t-interval over evaluation episodes;
  - (v1.1, R2-16/R2-17, exploratory) the per-agent gains grouped by intersection type in the 3×4 grid (4 corner, 6 edge, 2 interior) and plotted against each intersection's mean local queue in the evaluation episodes, so that the representativeness of the submitted subset {0, 1, 5} can be judged against all 12 agents;
  - their raw sum, and the sum clipped at zero per agent, labelled biased upwards;
  - the number of agents whose interval lies above 0;
  - the externality on the other agents;
  - cost per agent.
- The estimate is never called a certificate: δ̂_k estimates a lower bound on agent k's exploitability term within the policy class.
- The estimator is validated on exact games with known NashConv (`nashgat/games`).

## 5. Reward-mixing controls
- **Plain mixing (empirical control, confirmatory in RQ2).** PPO on r_mix,i = (1−α) r̄ + α r_i with α = 1/3, matched to λ = 0.5 through Proposition 5(a) of the revised manuscript (4(a) of the submitted version). Two versions: `mix_mappo` (MLP actor, central critic) and `mix_gat_mappo` (gated GAT actor, graph critic, the NashGAT-MARL architecture with λ = 0).
- **Gradient-matched control (verification, not an arm).** This is the same PPO team term plus λ times the all-action individual policy gradient on Q̂_i, divided by σ_Â, implemented without the max term (`nash_term="matched_pg"`). Proposition 5(c) (4(c) submitted) shows that it is the same algorithm as the gap regulariser: every minibatch loss differs by a θ-independent constant. The regression test `test_prop4_gap_term_equals_matched_selfish_pg_in_full_training` confirms that complete training runs coincide. Running it as a separate arm would duplicate Nash-MAPPO and NashGAT-MARL run for run, so it is reported as a verified identity.
- **Coefficient sweep (exploratory, `c05`).** α ∈ {0.1, 0.5} for both mixing architectures × 5 seeds; α = 1/3 comes from c04.
- **Status in the manuscript.** Until c04 has run, the traffic comparison with plain mixing is marked `\revpending{}` (red) in `manuscript.tex`; no result is claimed.

## 6. Statistical tests
- Confirmatory families, each Holm-corrected at α = 0.05:
  - (F1) NashGAT-MARL vs each other learned method on ATT;
  - (F2) gap regulariser vs matched plain mixing (2 comparisons) on ATT and on Σ_k δ̂_k;
  - (F3) exploitability (Σ_k δ̂_k) between the methods of RQ1;
  - (F4) cross-simulator ranking agreement of the 7 c04 methods (one test):
    - *Statistic:* Kendall τ between the method means of ATT in CityFlow and in QueueSim (same frozen policies).
    - *Test:* one-sided exact permutation test of H0 "random ranking", over all 5040 orderings.
    - *Uncertainty:* a **matched seed-block bootstrap** (the same resampled seeds for every method; 10,000 resamples, seed 0). It is reported as the distribution of τ and its 2.5–97.5 % percentiles.
    - *Sensitivity analysis:* the independent-within-method bootstrap of c03.
    - *Reporting rule:* "ranking preserved" is claimed only for τ = 1. Pairs that swap are listed with their within-simulator Welch intervals.
- Comparisons between methods use Welch t-tests on per-seed means, with Mann–Whitney tests as a sensitivity analysis. Effect sizes are Hedges' g with bootstrap CIs.
- Confidence intervals: Student-t, plus a percentile bootstrap over seeds (10,000 resamples) when t-intervals cross physical bounds.
- Equivalence is claimed only through TOST, with margins fixed in advance: ATT ±5 s; Σ_k δ̂_k per agent ±0.5.
- Missing data:
  - a technically failed run is resumed from its checkpoint;
  - a run that cannot be completed is reported as missing, with its reason;
  - diverged runs are **kept**, and the collapse rate is reported (collapse = final ATT > FixedTime ATT in the same simulator).
- No optional stopping: seed counts are fixed in advance.

## 7. Reference conditions preserved
All original hyper-parameters (Section 6 of the submitted manuscript) and the original QueueSim results (tag `submitted-mathematics-4691211`) are kept unchanged as the reference condition. The submitted best-response protocol (agents 0, 1, 5; unpaired) remains available as `--eval-protocol legacy` for reproduction (`c01_reproduction_seed0`).

## 8. Freeze procedure and technical gate
1. **Done.** c02 and c03 analysed (`revision/ANALYSIS_C02_C03.md`). This file is set to FROZEN v1.0, and `revision/PROTOCOL_FROZEN.json` is committed. It contains "protocol_sha256" (SHA-256 of this file with LF line endings), "date" and "worker_count".
2. **Technical gate (code-enforced).** Two campaigns must be complete at the current commit, in that commit's results root, before `c04`–`c11` start:
   - `c02_determinism`: the installed build is deterministic in all conditions;
   - `c02_pilot`: pilot_check passed, including a bit-identical repeat and resume.
3. Run c04, then c06, from the frozen commit (`REPO_COMMIT`). Any later change to this file invalidates the freeze, and the runner then refuses the gated campaigns.
4. **Worker count.** It is operational, not scientific: with deterministic execution, results do not depend on it. 8 processes gave the highest throughput in c02 under both definitions. `c02_scaling_repeat` may change the setting for later sessions without affecting the freeze.

## 9. Exploratory campaigns (defined in `scripts/revision/run_campaign.py`, gated on the freeze)
All use CityFlow, Jinan real demand, 250 training episodes unless stated, CRN evaluation with 20 episodes, no robustness suite, and are **exploratory**: no confirmatory test, no Holm family; results are reported with CIs only.
- `c05_reward_mixing`: α sweep (§5); IPPO with a centralised critic (individual reward, `critic=central`) × 5 seeds, to separate reward from critic; training budget: IPPO, MAPPO, NashGAT-MARL × seeds 0–4 continued from the c04 checkpoints to 1000 episodes (`--init-state`; continuation is bit-exact with a single longer run, regression test `test_init_state_continuation_equals_a_longer_run_and_is_verified`).
- `c07_br_sensitivity`: §4.
- `c08_ablations`: the 5 NashGAT-MARL ablations of the submitted paper × 10 seeds; sweeps λ ∈ {0.25, 1.0} and μ ∈ {0.01, 0.2} × 5 seeds.
- `c09_conflict`: demand × 1.5 with ±30 s jitter, IPPO, MAPPO, NashGAT-MARL, mix_mappo × 5 seeds, each followed by the 12-agent best response at budget 20. Question: does the welfare–stability tension change under heavy congestion? Whether the blocking is lane-level spill-back or insertion-limited is described with the c03b diagnostics, not assumed.
- `c10_communication`: message-loss probability p ∈ {0, 0.1, 0.3, 0.5, 1} (p = 1: no messages) on the frozen c04 policies of GNN-MAPPO, NashGAT-MARL and mix_gat_mappo (10 seeds, 10 episodes, same seeds for all p); NashGAT-MARL trained with p = 0.3 × 5 seeds. Replaces the single-seed communication figures. v1.1 additions (`comm_eval.py --traffic-analysis`, same episodes, no training):
  - *R2-26:* per run, the transmission rate by quintile of the sender's local queue, the point-biserial correlation between transmitting and the local queue, and the phase-switch rate with versus without received messages (associations, not causal effects);
  - *R1-04:* per run, the activation rate of each of the 34 directed edges and each agent's transmission rate; stability across the 10 training runs is summarised by the mean pairwise Spearman correlation of the edge-activation vectors between seeds, with a seed-permutation reference.
- `c11_scalability`: per-episode training timing and, from v1.1 (R2-25), inference timing (median wall time of one joint actor forward pass, per decision and per agent, CPU, one thread) on Jinan 3×4, Hangzhou 4×4 and New York 28×7 first; Hangzhou training of the 5 original methods × 5 seeds; zero-shot transfer of the c04 actors (IPPO, MAPPO, NashGAT-MARL, 10 seeds) to both cities; New York fine-tuning of IPPO and NashGAT-MARL (seeds 0–2, 50 episodes, `--init-actor`).

## 10. Integrity rules enforced by the code
- A run directory belongs to one commit and one scientific configuration (`RUN_IDENTITY.json`: commit, dirty flag, SHA-256 of the algorithm, environment and scientific arguments). A run whose directory holds outputs of another identity, or files of unknown provenance, is refused (exit 4).
- A completed run is skipped only after its `DONE.json` identity and every output hash are re-verified; a modified output stops the run (exit 4) instead of being reused.
- (v1.1) The campaign runner treats a job as complete only if, in addition, its output parses completely (a truncated JSON from an interrupted write is refused) and, for a `DONE.json`, every artefact it lists exists with its recorded SHA-256. A job that exits 0 with such an output is recorded as failed, never marked complete, and its dependants are blocked; a job whose required `DONE.json` from an earlier campaign is incomplete is blocked instead of run. The best-response script applies the same check before skipping.
- A training checkpoint is restored only if its SHA-256 matches `training_state.sha256` and the identity stored inside it matches the run.
- The campaign runner skips a job only if its marker, its output hash, the producing commit and the job command all match; any mismatch stops the whole campaign before anything runs (exit 3). `CAMPAIGN_IDENTITY.json` binds a campaign directory to one commit, and the notebook uses one results directory per commit.
- A ZIP is restored only into a staging directory, after manifest verification, if it was produced by the current commit and does not conflict with existing files.
- Frozen policies (best response, cross-simulator, communication and transfer evaluations, continuations, fine-tuning) are loaded only from complete runs of the same commit whose `config.json` and `model.pt` match their `DONE.json`, and, for CityFlow-trained policies, only with the same CityFlow build (variant and module SHA-256).
- CityFlow training refuses any build other than `deterministic-v1` (exit 4). The CityFlow build installed by the notebook carries a `cityflow_build.json` marker, and the wheel cache is kept per variant.

## 11. Decisions taken at the freeze
1. **Worker count:** operational, 8 (§8.4).
2. **c07:** all 12 agents, with the reduced design of §4 (≈ 166 CPU-h instead of ≈ 222). There is no agent subset, so no selection can depend on the methods.
3. **c03 consequences:**
   - no change to the primary metric (ATT, validated against CityFlow's own computation) or to the main comparison;
   - RQ4/F4 analysis method revised (§6);
   - spill-back limitation stated and diagnosed (§3, c03b);
   - simulator build fixed (§2a).
4. **Verbatim reviewer reports:** now available (v1.1). The coverage check of §12 required no change to the confirmatory content; the exploratory additions are listed at the top of this file. After c04 has started, reviewer requests can only add exploratory analyses.

## 12. Coverage of the original reviewer comments (v1.1)
Comments that need no experiment (text, mathematics, editorial) are handled in the manuscript and in `revision/REVIEWER_TRACEABILITY_MATRIX.csv`. Experimental requirements map to campaigns as follows.

| Comment | Requirement | Covered by |
|---|---|---|
| R1-04 | communication structure stable across runs | c10 (10 seeds, edge-activation stability) |
| R1-05 | ablation reliability | c08 (10 seeds), Holm within the ablation family, per-seed values shown |
| R2-07, R2-15 | advantage over explicit team/individual reward mixing | c04 RQ2/F2 (`mix_mappo`, `mix_gat_mappo`, α = 1/3), c05 (α sweep) |
| R2-08, R2-09, R2-11 | CityFlow instead of QueueSim; validation; ranking preserved | c03 (done, stock build), c04 (CityFlow training, 7 methods × 10 seeds), RQ4/F4 |
| R2-10 | queues, throughput, travel time, spill-back | §3 metrics in c03/c04; c03b (lane-level diagnostics) |
| R2-12, R2-13, R2-14 | why IPPO wins; why GAT ≯ MLP; budget, reward, critic, simulator | c04 (simulator), c05 (budget 1000, α, IPPO + central critic), c08 (w/o GNN, w/o attention), c10 (p = 1) |
| R2-16, R2-17, R2-18 | best responses for all agents; representativeness | c06 (12 agents, 70 models), §4 grouping by intersection type |
| R2-19, R2-20 | best-response budget sensitivity; uncertainty | c07 (budgets 20/50/100/200, two initialisations), §4 paired t-intervals |
| R2-21, R2-22, R2-23, R2-24 | scalability vs generalisation; repeated larger-network evaluations; demand variability; zero-shot transfer | c11 (Hangzhou training × 5 seeds; transfer of 10 c04 seeds × 5 episodes; New York fine-tuning), c04 robustness suite (3 demand variants × 10 episodes × 10 seeds), c09 (×1.5) |
| R2-25 | training and inference cost vs network size | c11 timing (v1.1: inference added; Jinan included) |
| R2-26 | communication vs traffic vs decisions | c10 traffic analysis (v1.1) |
