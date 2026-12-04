# c12_operating_regimes — pre-registration (EXPLORATORY, evaluation only)

Written 2026-12-04, before any c12 run. Its SHA-256 (line endings normalised) is pinned in
`revision/C12_SOURCE_MANIFEST.json`. The campaign refuses to run, and `scripts/revision/analyse_c12.py`
refuses to analyse, if this file changes. The machine-readable design is in
`scripts/revision/regimes_design.py`; the two must agree, and the tests check that they do. This document
refines §3 of `revision/OPERATING_REGIMES.md` (reduced variant, authorised 2026-12-04) and takes precedence
over it where they differ.

**Status.** Post-confirmatory and exploratory. The confirmatory families F1–F4 of the frozen protocol v1.1
(`revision/EXPERIMENTAL_PROTOCOL.md`, unchanged) and their conclusions are not affected. c12 is not one of
the protocol's campaigns c04–c11.

## 1. Purpose
Reviewer comments R2-07 and R2-15 ask in which conditions NashGAT-MARL is practically preferable. The c04
robustness suite tested one level per perturbation. There, NashGAT-MARL degraded less than IPPO and the
mixing controls under observation noise and controller failures, but stayed slower in absolute terms
(`revision/OPERATING_REGIMES.md`). c12 asks whether, at higher severities, NashGAT-MARL becomes better in
**absolute** travel time, with a statistically supported and practically relevant difference. It also asks
whether any such advantage is specific to NashGAT-MARL or shared by team-reward training.

## 2. What is evaluated (nothing is trained)
- **Policies:** the frozen c04 models (commit `128ae4c022a4c14313676ca47ef672388c274d5b`, CityFlow
  `deterministic-v1`, module `a48c3476…`) of 5 methods × 10 training seeds:
  - NashGAT-MARL, IPPO, MAPPO, Mix-MAPPO and Mix-GAT-MAPPO (50 models);
  - GNN-MAPPO and Nash-MAPPO are not evaluated (reduced variant).
- **Rule-based references:**
  - MaxPressure: `nashgat.rule_based`; in E1, with detector noise, §3.
  - FixedTime: 30 s per phase.
- **Execution:** learned policies act stochastically, as in the protocol's nominal evaluation. No greedy
  evaluation.

## 3. Conditions (20) and seeds
Every condition is evaluated on the same 10 episodes, with seeds 90000–90009. Episode e uses seed 90000 + e
for every model and rule. The seed sets four things:
- action sampling;
- observation noise;
- the CityFlow engine seed;
- for transformed demand, the demand realisation.

Each episode records the SHA-256 of the vehicle list it simulated. These must be identical across all 52
controllers.

**Reference `noise_0`.** The nominal condition, re-evaluated on these seeds. Every degradation is measured
from it, paired within each training run.

| Experiment | Conditions | Definition |
|---|---|---|
| **E1** observation noise | `noise_0`, `noise_0.1`, `noise_0.2`, `noise_0.3`, `noise_0.5` | Gaussian noise of SD σ added to the normalised queue and approach observations (σ × 20 vehicles). **MaxPressure** reads the movement queues and road counts it uses with Gaussian detector noise of SD σ × 20 vehicles, drawn independently per movement, road and decision (stream seeded by the episode seed). FixedTime reads nothing and is unaffected. |
| **E3** controller failures | `fail_10`, `fail_7`, `fail_6` (k = 1); `fail_4-7` (k = 2, the c04 pair); `fail_0-2-3`, `fail_1-7-8`, `fail_6-8-10` (k = 3); `fail_0-2-3-7-8-10`, `fail_0-1-5-6-9-11`, `fail_0-1-2-8-10-11` (k = 6) | The failed intersections follow the simulator's fixed-time fallback (phase change every 30 s), whatever the controller, including the rules. Placements were drawn once with `numpy.random.default_rng(0)`: 3 distinct placements per k. The c04 pair {4, 7} was added. |
| **E4** heavy and heterogeneous demand | `demand_x1.15`, `demand_x1.3`, `demand_x1.5` (uniform scaling); `demand_WE_x1.5`, `demand_NS_x1.5` (directional) | **Uniform:** every vehicle is replicated with expected factor f (`transform_departures`), with ±30 s uniform departure jitter, as in the c04 ×1.3 condition. **Directional:** the expected factor is 1.5 for routes whose entry road runs west–east or east–west (`WE`; heading 0 or 2) or south–north or north–south (`NS`; heading 1 or 3), and 1.0 for the other routes, with the same jitter. The total demand is about ×1.22 (`WE`) and ×1.28 (`NS`). |

Message loss (E2) is campaign c10. Exploitability under stress (E5) is deferred.

## 4. Outcomes
- **Primary:** average travel time (ATT, harmonised; CityFlow `get_average_travel_time`). For each training
  run and condition, ATT is the mean over the 10 episodes.
- **Secondary (descriptive):**
  - throughput;
  - entry backlog at the horizon;
  - individual return J (sum and per agent);
  - queue per intersection;
  - messages per agent and decision.
- **Context, no new runs:** c06 best-response exploitability, both the raw sum and the clipped sum (the
  clipped sum is biased upwards). It is measured at nominal demand with a 20-episode budget and is never
  presented as exploitability under the c12 conditions.

## 5. Statistical analysis (fixed now)
**Unit and inference.**
- The unit is the training run. Episodes, agents and decisions are never replicates.
- Against a learned comparator: Welch t-test on the 10 vs 10 per-run means.
- Against a rule: one-sample t-test over NashGAT-MARL's 10 runs of the difference (run mean − the rule's
  mean over the same 10 episodes).
  - The rule is treated as a fixed reference on these episodes.
  - Inference therefore concerns training runs for this set of episodes.

**Families.**
- **P (primary): absolute ATT.** 20 conditions × 6 comparators (IPPO, MAPPO, Mix-MAPPO, Mix-GAT-MAPPO,
  MaxPressure, FixedTime) = 120 tests, Holm-corrected.
- **S (secondary): degradation** from `noise_0`, paired within run. 19 conditions × 6 comparators =
  114 tests, Holm-corrected.

**Practical relevance.** An advantage is practical only if the mean ATT difference is **≤ −5 s**. Each
P comparison is classified as follows:

| Class | Holm p | Mean difference (NashGAT-MARL − comparator) |
|---|---|---|
| better, practical | < 0.05 | ≤ −5 s |
| better, below threshold | < 0.05 | between −5 s and 0 |
| worse | < 0.05 | > 0 |
| not significant | ≥ 0.05 | any; reported with an uncorrected TOST at ±5 s (descriptive) |

**Attribution.** An advantage over a comparator is called **specific to NashGAT-MARL** only if, in the same
condition, NashGAT-MARL is also "better, practical" than MAPPO. MAPPO is the team-reward method without the
gap regulariser. Otherwise the advantage is reported as **not specific**, together with MAPPO's own
difference from that comparator (Welch 95 % CI).

**Crossover.** Defined along three ordered axes:
- E1: σ = 0, 0.1, 0.2, 0.3, 0.5;
- E3: k = 0, 1, 2, 3, 6;
- E4: uniform scale 1.0, 1.15, 1.3, 1.5.

A crossover against a comparator is the smallest level at which both hold:
- NashGAT-MARL is "better, practical". In E3 this must hold in every placement of that k; a mixed result
  is reported as placement-dependent.
- At no higher level is NashGAT-MARL significantly worse.

Descriptive companion: the first sign change of the mean-difference curve, linearly interpolated. It comes
with a percentile bootstrap over training runs: the same runs are resampled in every condition, 2000
resamples, seed 0. The directional demand conditions are not an ordered axis and are reported individually.

**Reporting.**
- Every condition and comparison is reported, whichever method it favours.
- No condition, level, method or episode is dropped after seeing the results.
- A failed or incomplete job is reported as such and its condition is not analysed.

**Comparability checks** (the analysis stops if any fails):
- the same vehicle list for every controller in each (condition, episode);
- the same metric function (`sim.metrics()`) and configuration as c04;
- the source commit and this pre-registration named in every result.

**MaxPressure.** It is compared only with its own c12 runs. No earlier MaxPressure value is used for a
condition where it was not simulated.

**Dominance summaries.**
- Criteria:
  - reference ATT;
  - mean and worst-condition ATT;
  - c06 raw and clipped exploitability;
  - messages.
- Training time is excluded, because it is confounded by Colab contention and restarts.
- These summaries are descriptive.

## 6. Interpretation rules fixed in advance
- A "better, practical" result that is not specific to NashGAT-MARL is reported as an advantage of
  team-reward training, not of the regulariser.
- An advantage over MaxPressure under detector noise is reported only together with the noise level. Under
  that noise, MaxPressure's sensor model (Gaussian, independent) is a modelling choice.
- If no crossover occurs, the response to R2-15 states that none was found within the tested range.
- Results under one network (Jinan 3×4), one training budget and these perturbation models do not
  generalise to other networks or sensor failures.

## 7. Provenance (cross-commit evaluation, this campaign only)
c12 runs at a commit later than 128ae4c. The same-commit rule of `common.verify_run` is unchanged for every
other campaign. For c12 only, it is replaced by these checks, made before any policy is loaded:
- every file of the `nashgat` package has the SHA-256 it had at 128ae4c;
- the Jinan road network and flow file have the SHA-256 recorded at 128ae4c;
- the CityFlow module is `a48c3476…`;
- each run's `DONE.json` names 128ae4c and that build;
- `model.pt` and `config.json` have the SHA-256 recorded in the c04 import and in the manifest;
- the frozen protocol and this file are unchanged.

The campaign also requires that the technical gate (`c02_determinism`, `c02_pilot`) passed for the source
commit in the source results directory.

## 8. Cost and execution order
- **Volume:**
  - 50 models × 20 conditions × 10 episodes = 10,000 learned episodes;
  - 2 rules × 20 × 10 = 400 rule episodes.
- **Jobs:**
  - 150 model jobs (one per model and experiment, ordered E1 → E3 → E4) plus 3 rule jobs;
  - each saves every completed condition.
- **Estimate.** Based on the c06 rates per method at 8 processes (6.6–11.1 s per episode), plus about 1 s
  to build each episode's environment, and ×1.3 for the heavier demand of E4:
  - about 31 process-hours;
  - about 4–5 h of wall-clock with 8 workers, in one session.
- **Timing:** run only after c07 has finished. c07 must not be interrupted.
