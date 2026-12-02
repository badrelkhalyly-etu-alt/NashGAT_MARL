# Experimental protocol and statistical analysis plan

**Status: DRAFT v0.3 (2026-12-02) — NOT FROZEN.** v0.3 adds the exploratory campaigns c05, c07–c11 (§9), the integrity rules (§10) and the open decisions to settle at the freeze (§11). Changes from v0 in v0.2: the main comparison is now defined, the gradient-matched control is re-classified as a verification (§5), the metrics are harmonised (§3), the paired evaluation design is fixed (§2, §4), and a freeze mechanism is added (§8).

The protocol is frozen after the `c02`/`c03` results (worker count, metric validation) have been analysed and the full reviewer reports have been integrated. Freezing means committing `revision/PROTOCOL_FROZEN.json` containing the SHA-256 of this file; the confirmatory campaigns `c04` and `c06` refuse to run from any commit without it (`scripts/revision/run_campaign.py`). Anything run before the freeze is labelled *exploratory* or *technical validation*.

## 1. Research questions
- **RQ1 (primary, confirmatory).** On Jinan 3×4 in CityFlow, under equal budgets, how do IPPO, MAPPO, GNN-MAPPO, Nash-MAPPO, NashGAT-MARL and the two explicit reward-mixing controls compare in average travel time (ATT)?
- **RQ2 (confirmatory).** Does the detached-critic gap regulariser differ from plain reward mixing with the matched coefficient α = λ/(1+λ) = 1/3, in the MLP version (Nash-MAPPO vs `mix_mappo`) and in the gated-GAT version (NashGAT-MARL vs `mix_gat_mappo`)?
- **RQ3 (confirmatory).** Network-wide exploitability (all 12 agents) of the methods in RQ1, and its relation to welfare.
- **RQ4 (confirmatory).** Do QueueSim and CityFlow agree on (i) the ranking of methods (Kendall τ, bootstrap over seeds) and (ii) the harmonised metrics of rule-based and frozen policies under identical demand?
- **Exploratory.** Mechanisms behind the IPPO result (training budget 500/1000, critic, attention, gates), mixing-coefficient sweep α ∈ {0.1, 0.3, 0.5}, communication analysis, conflict scenarios, scalability.

## 2. Units and sample sizes
- Experimental unit = **one independent training run (seed)**. Evaluation episodes, agents and decisions are sub-samples. They are averaged within a run and never treated as independent replicates.
- Main comparison (`c04`): **7 learned methods × 10 seeds** (seeds 0–9), 250 training episodes each, the original hyper-parameters, CityFlow. FixedTime and MaxPressure are deterministic references (one run each per demand).
- Evaluation of each trained model (`--eval-protocol crn`): **20 stochastic episodes plus 1 greedy episode** in the nominal condition; 10 episodes per robustness or transfer condition. Episode e of condition c runs under the seed 20000 + 1000c + e for every method. This gives **common random numbers**: the action sampling, gates, link failures and observation noise of episode e are driven by the same random stream in every method.
- Cross-simulator evaluation: every c04 (CityFlow-trained) and c03 (QueueSim-trained) model is also evaluated in the other simulator, on 10 paired episodes plus 1 greedy episode.
- Ablations: 10 seeds. Mechanism studies: 5 seeds (exploratory).

## 3. Metrics (harmonised; `nashgat/envs/accounting.py`, validated by `scripts/revision/validate_metrics.py`)
- **Primary: ATT** over all vehicles generated before the horizon (3600 s). A completed trip counts arrival minus scheduled departure. Vehicles still in the network, or still waiting to be inserted, count the horizon minus scheduled departure (censored). This is exactly CityFlow's `get_average_travel_time`, checked to 1e-6, and the definition used by QueueSim.
- **Secondary**:
  - waiting time per vehicle: halted seconds on road lanes plus seconds in the entry backlog;
  - delay of completed trips: travel time minus free-flow time;
  - ATT of completed trips, reported only together with the completion count;
  - completed, in-network and entry-backlog vehicles, with the conservation identity checked in every episode;
  - mean halting vehicles and mean entry backlog;
  - spill-back: share of road-seconds at ≥ 90 % of jam storage, plus the maximum occupancy;
  - final movement queue;
  - Σ_i J_i;
  - delivered messages per agent per decision;
  - the best-response gains of §4.
- The two simulators define "halted" differently. In CityFlow it means speed < 0.1 m/s on a road lane; in QueueSim, being in a point queue. Waiting times are therefore compared as *harmonised but not identical* quantities, and ATT, delay and vehicle counts are the primary cross-simulator metrics.

## 4. Exploitability estimation (`network_best_response`, `scripts/revision/run_br.py`; campaign `c06`)
- All 12 agents. The deviation is a PPO fine-tuning of a copy of the shared actor, used by agent k only (same information, same action space including the gate), while π_{−k} is frozen.
- Budget: 20 training episodes (all models). Budgets 50/100/200 run on a pre-specified subset (IPPO, MAPPO, NashGAT-MARL × c04 seeds 0, 1, 2), with 2 independent initialisations each (deviation-training streams `--dev-seed-offset` 0 and 1), plus a second initialisation at budget 20 (`c07`). Agent set of c07: **open decision** (§11).
- **Separate random streams.** Deviation training uses its own stream (seed 10,000,000 + 1000·seed + k). Evaluation uses 20 fresh seeds (50,000 + e), shared by the baseline and every deviation, so the evaluation is paired. There is no model selection: the last iterate is evaluated.
- Reported:
  - per-agent paired gains δ̂_k, each with a t-interval over evaluation episodes;
  - their raw sum, and the sum clipped at zero per agent, labelled biased upwards;
  - the number of agents whose interval lies above 0;
  - the externality on the other agents;
  - cost per agent.
- The estimate is never called a certificate: δ̂_k estimates a lower bound on agent k's exploitability term within the policy class.
- The estimator is validated on exact games with known NashConv (`nashgat/games`).

## 5. Reward-mixing controls
- **Plain mixing (empirical control, confirmatory in RQ2).** PPO on r_mix,i = (1−α) r̄ + α r_i with α = 1/3, matched to λ = 0.5 through Proposition 4(a). Two versions: `mix_mappo` (MLP actor, central critic) and `mix_gat_mappo` (gated GAT actor, graph critic, the NashGAT-MARL architecture with λ = 0).
- **Gradient-matched control (verification, not an arm).** This is the same PPO team term plus λ times the all-action individual policy gradient on Q̂_i, divided by σ_Â, implemented without the max term (`nash_term="matched_pg"`). Proposition 4(c) shows that it is the same algorithm as the gap regulariser: every minibatch loss differs by a θ-independent constant. The regression test `test_prop4_gap_term_equals_matched_selfish_pg_in_full_training` confirms that complete training runs coincide. Running it as a separate arm would duplicate Nash-MAPPO and NashGAT-MARL run for run, so it is reported as a verified identity.
- **Coefficient sweep (exploratory, `c05`).** α ∈ {0.1, 0.5} for both mixing architectures × 5 seeds; α = 1/3 comes from c04.
- **Status in the manuscript.** Until c04 has run, the traffic comparison with plain mixing is marked `\revpending{}` (red) in `manuscript.tex`; no result is claimed.

## 6. Statistical tests
- Confirmatory families, each Holm-corrected at α = 0.05:
  - (F1) NashGAT-MARL vs each other learned method on ATT;
  - (F2) gap regulariser vs matched plain mixing (2 comparisons) on ATT and on Σ_k δ̂_k;
  - (F3) exploitability (Σ_k δ̂_k) between the methods of RQ1;
  - (F4) cross-simulator ranking agreement (Kendall τ with a bootstrap CI; one test).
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

## 8. Freeze procedure
1. Analyse c02 (worker count) and c03 (metric validation, rule-based and frozen-policy agreement). Integrate the full reviewer reports.
2. Update this file. Set the status line to `FROZEN v1`.
3. Write `revision/PROTOCOL_FROZEN.json` = {"protocol_sha256": SHA-256 of this file with LF line endings, "date": ..., "worker_count": ...}. Commit and tag the commit `protocol-frozen-v1`.
4. Run c04 and c06 from that commit (`REPO_COMMIT`). Any later change to this file invalidates the freeze, and the runner then refuses to run the gated campaigns.

## 9. Exploratory campaigns (defined in `scripts/revision/run_campaign.py`, gated on the freeze)
All use CityFlow, Jinan real demand, 250 training episodes unless stated, CRN evaluation with 20 episodes, no robustness suite, and are **exploratory**: no confirmatory test, no Holm family; results are reported with CIs only.
- `c05_reward_mixing`: α sweep (§5); IPPO with a centralised critic (individual reward, `critic=central`) × 5 seeds, to separate reward from critic; training budget: IPPO, MAPPO, NashGAT-MARL × seeds 0–4 continued from the c04 checkpoints to 1000 episodes (`--init-state`; continuation is bit-exact with a single longer run, regression test `test_init_state_continuation_equals_a_longer_run_and_is_verified`).
- `c07_br_sensitivity`: §4.
- `c08_ablations`: the 5 NashGAT-MARL ablations of the submitted paper × 10 seeds; sweeps λ ∈ {0.25, 1.0} and μ ∈ {0.01, 0.2} × 5 seeds.
- `c09_conflict`: demand × 1.5 with ±30 s jitter (spill-back dominant), IPPO, MAPPO, NashGAT-MARL, mix_mappo × 5 seeds, each followed by the 12-agent best response at budget 20. Question: does the welfare–stability tension appear when spill-back dominates?
- `c10_communication`: message-loss probability p ∈ {0, 0.1, 0.3, 0.5, 1} (p = 1: no messages) on the frozen c04 policies of GNN-MAPPO, NashGAT-MARL and mix_gat_mappo (10 seeds, 10 episodes, same seeds for all p); NashGAT-MARL trained with p = 0.3 × 5 seeds. Replaces the single-seed communication figures.
- `c11_scalability`: per-episode timing on Hangzhou 4×4 and New York 28×7 first; Hangzhou training of the 5 original methods × 5 seeds; zero-shot transfer of the c04 actors (IPPO, MAPPO, NashGAT-MARL, 10 seeds) to both cities; New York fine-tuning of IPPO and NashGAT-MARL (seeds 0–2, 50 episodes, `--init-actor`).

## 10. Integrity rules enforced by the code
- A run directory belongs to one commit and one scientific configuration (`RUN_IDENTITY.json`: commit, dirty flag, SHA-256 of the algorithm, environment and scientific arguments). A run whose directory holds outputs of another identity, or files of unknown provenance, is refused (exit 4).
- A completed run is skipped only after its `DONE.json` identity and every output hash are re-verified; a modified output stops the run (exit 4) instead of being reused.
- A training checkpoint is restored only if its SHA-256 matches `training_state.sha256` and the identity stored inside it matches the run.
- The campaign runner skips a job only if its marker, its output hash, the producing commit and the job command all match; any mismatch stops the whole campaign before anything runs (exit 3). `CAMPAIGN_IDENTITY.json` binds a campaign directory to one commit, and the notebook uses one results directory per commit.
- A ZIP is restored only into a staging directory, after manifest verification, if it was produced by the current commit and does not conflict with existing files.
- Frozen policies (best response, cross-simulator, communication and transfer evaluations, continuations, fine-tuning) are loaded only from complete runs of the same commit whose `config.json` and `model.pt` match their `DONE.json`.

## 11. Open decisions to settle at the freeze (after the c02/c03 analysis)
1. Worker count (from `c02_scaling`).
2. Agent set of c07: all 12 agents (≈ 222 CPU-h) or agents {0, 1, 5, 6} (≈ 76 CPU-h).
3. Whether c03's simulator-validation results require any change to the metrics or the main comparison.
4. Integration of the verbatim reviewer reports (still missing).
