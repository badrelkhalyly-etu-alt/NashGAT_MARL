# Analysis of the first revision campaigns on Colab (c02, c03), commit 8035f7e

## 0. Source of the results

| Item | Value |
|---|---|
| Archive | `NashGAT_revision_8035f7e265_20261202T023342Z.zip` |
| Archive SHA-256 | `2f8b6b2c31ae927f71cbf962bf525bcf0a5bfa5c109dd010acda9160fcc16739` |
| Producing commit | `8035f7e26559037f42c0e45f2a1988e080833440` (clean checkout) |
| Executed by | the author on Colab Pro (CPU runtime, 8 vCPUs, Intel Xeon 2.20 GHz, Python 3.12.13) |
| Integrity check | `scripts/revision/import_colab_results.py` verified every per-file SHA-256 in the three manifests and the producing commit |
| Imported to | `results/revision/colab/{c02_scaling, c02_pilot, c03_simulator_validation}` |

The import kept everything, including the failed `pilot_resume` job and the blocked `pilot_check` job. Checkpoints (`*.pt`) were not imported. All numbers below are recomputed from these files, never typed in by hand.

| Campaign | Complete | Failed | Blocked |
|---|---|---|---|
| c02_scaling | 1/1 | – | – |
| c02_pilot | 3/5 | `pilot_resume` | `pilot_check` |
| c03_simulator_validation | 23/23 | – | – |

## 1. c02_pilot: cross-process resume failure, root cause and correction

### 1.1 Observation

`pilot_resume` trained the method `nashgat` (seed 0, CityFlow Jinan) in two ways:
- for 4 episodes in one process;
- for 2 episodes, then killed (exit 75) and resumed in a new process.

Comparing the two runs:
- Episodes 0, 1 and 2 are bit-identical in every column, including all losses.
- At episode 3 the episode return differs: −711.550 vs −710.029. The completed vehicles also differ: 4630 vs 4637.
- The final weights differ.
- The best-response resume check passed (identical gains).

### 1.2 Hypotheses examined, with evidence

| Candidate | Evidence | Verdict |
|---|---|---|
| Python / NumPy / PyTorch RNG states | `save_training_state` stores and restores the trainer generator, the environment generator, the graph generator (the same object as the trainer generator), the PyTorch generator used for minibatch permutations, the global PyTorch RNG state and the global NumPy state. Episode 2, the first episode after the restore, which uses all of these streams, is bit-identical. The QueueSim cross-process resume tests are bit-exact: `test_resume_is_bit_exact`, `test_run_traffic_stages_resume_across_processes_and_done_marker`, `test_init_state_continuation_equals_a_longer_run_and_is_verified`. | excluded |
| PPO optimiser state | The Adam states are restored. Episode 2's losses are identical over all epochs and minibatches, which would not happen with a different optimiser state. | excluded |
| Checkpoint restoration order | Same as above. The order is load, then train. Nothing consumes random numbers between the load and episode 2 (code read: `scripts/run_traffic.py` at 8035f7e). | excluded |
| Environment initialisation / episode seeding | `CityFlowBackend.reset` creates a new `cityflow.Engine` from the same configuration file (fixed `seed`) at every episode. There is therefore no carry-over of simulator state between episodes, and no `Engine.reset(false)`, which would not reseed. | excluded as a source of *state* difference |
| Threading in PyTorch | `torch.set_num_threads(1)`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`. | excluded |
| Python hash seed and data ordering | Every set of vehicle ids iterated in our code is either sorted (`_vehicle_arrays`) or only summed. The `PYTHONHASHSEED` set inside the process has no effect on that process, and no order-dependent use exists. | excluded |
| **Native simulator nondeterminism** | Source of CityFlow 81ee0f4 (`src/engine/engine.cpp`, `engine.h`), read in full. See the steps below. | **cause** |

How the CityFlow source produces the divergence:
1. Each worker thread holds its vehicles in a `std::set<Vehicle *>`, which is ordered by memory address.
2. `threadGetAction` appends the vehicles that move onto a new lane or lane link to `pushBuffer`, in that address order.
3. `Engine::updateLocation` sorts `pushBuffer` with `std::sort(..., vehicleCmp)`, where `vehicleCmp` is `return a.second > b.second;`. It compares the distance already travelled on the new drivable and nothing else.
4. Vehicles that enter the same lane in the same second at equal distance are therefore tied. Their order is decided by heap addresses fed to an unstable sort, and that order is the order on the lane, so it decides which vehicle leads.
5. Heap addresses differ between processes and between `Engine` objects. A run continued in a new process can therefore take another trajectory as soon as such a tie occurs.
6. The same pattern exists in `scheduleLaneChange`, where all urgencies equal 1. It is inactive here because `laneChange` is false.

What follows from the evidence:
- This explains every observation: identical restored state, identical first episode after the resume, and a later divergence with a small effect on the episode.
- It also implies that **two uninterrupted runs in different processes could diverge**, so the failure is not specific to resuming.

What has not been shown yet:
- That ties actually occur in Jinan episodes. This has not been observed directly; it is measured by `c02_determinism` (see 1.4).

### 1.3 Correction (commit of this analysis)

- **CityFlow patch.** `scripts/patch_cityflow_determinism.py` (variant `deterministic-v1`) breaks the ties in the two sorts by the vehicle priority. The priority is a unique integer drawn from the engine's seeded `std::mt19937`, and its uniqueness is enforced by `Engine::checkPriority`. The comparators become strict total orders, so the result no longer depends on the input order. Nothing else in the simulator changes.
- **Build.** `scripts/install_cityflow.sh` applies the patch by default. The patch must match exactly, or the build fails. The script writes a `cityflow_build.json` marker next to the module and keeps one wheel cache per variant. `docker/Dockerfile.cityflow` uses the same script.
- **Provenance.** Run identities now include the build variant and the SHA-256 of the compiled module.
  - `run_traffic.py` refuses to train on any build other than `deterministic-v1` (exit 4).
  - `common.verify_run` refuses to evaluate a CityFlow-trained policy with another build.
- **Resume test.** `pilot_resume.py` now:
  - trains 6 episodes and interrupts after 3;
  - adds a second uninterrupted run in another process, to separate run-to-run nondeterminism from resume faults;
  - reports the first divergent episode and its columns.
- **Gate.** `run_campaign.py` starts long campaigns only after `c02_determinism` and `c02_pilot` have passed at the same commit (see `technical_validation`).
- **Regression tests.** `test_cityflow_determinism_patch_is_exact_and_refuses_other_sources`, `test_history_comparison_reports_first_divergent_episode`, `test_technical_validation_requires_passed_pilot_and_probe_of_this_commit`. The CityFlow behaviour itself can only be tested on Colab: CityFlow cannot be built on the local Windows machine, and no simulation is run locally.

### 1.4 Verification still to be done on Colab (not executed)

`c02_determinism` (`scripts/revision/determinism_probe.py`) works as follows:
- It builds the unmodified CityFlow into a private directory.
- It replays one seeded open-loop sequence of phase decisions on full Jinan episodes, with no network and no PyTorch.
- It records a digest of every lane's vehicle and halting counts after each decision.
- It does this for both builds, in 2 processes. Each process runs two fresh-engine episodes and one episode with a second "ballast" engine interleaved, which changes heap layouts.

Possible outcomes:
- If the stock build diverges and the patched one does not, the diagnosis is confirmed.
- If neither diverges in the probe, the diagnosis is not confirmed by it. The repeat/resume test of `c02_pilot` (with learning in the loop) remains the deciding check.
- If the patched build diverges, or `c02_pilot` still fails, the protocol switches to v1.1 (§2a): no resume, runs restart from scratch, and a distributional reproducibility statement.

## 2. c02_scaling: throughput

Setup: 3 training episodes per process, NashGAT-MARL, CityFlow.

| Processes k | Steady-state episodes/h (in-process episode time) | End-to-end episodes/h (k·3 / total wall time, includes start-up) | Median episode wall time (s) | Efficiency (steady / end-to-end) |
|---|---|---|---|---|
| 1 | 372 | 246 | 9.67 | 1.00 / 1.00 |
| 2 | 653 | 483 | 11.13 | 0.88 / 0.98 |
| 4 | 531 | 461 | 27.44 | 0.36 / 0.47 |
| 8 | 1591 | 982 | 18.22 | 0.53 / 0.50 |

**k = 8 gives the highest throughput by both definitions.** Two caveats:
- **The k = 4 level is anomalous.** Its median episode takes 27.4 s, slower than at k = 8. This points to a transient slowdown of the shared VM.
- **Each level was measured once**, with only 3 episodes per process.

Consequences:
- `c02_scaling_repeat` measures 1/2/4/6/8 processes × 4 episodes × 3 repeats, in a random order per repeat, and reports medians and ranges of both throughputs.
- The budget uses the conservative end-to-end value at k = 8 (982 episodes/h). For long jobs the start-up cost is amortised, so the true throughput lies between 982 and 1591 episodes/h.
- The worker count is operational: with deterministic execution, it does not change results.

## 3. c03_simulator_validation: frozen-policy simulator transfer

### 3.1 What it is and is not

What was run:
- 15 policies: 5 methods × 3 seeds, each trained for 250 episodes **in QueueSim**.
- Each policy was evaluated frozen in QueueSim and in CityFlow, on the same 10 evaluation seeds (stochastic actions, common random numbers).
- The CityFlow simulations used the **unpatched** build.

What it measures and what it does not:
- It measures how a QueueSim-trained policy's quality transfers to CityFlow.
- It is **not** a comparison of methods trained in CityFlow. That is c04, which has not been executed.
- With n = 3 independent training runs per method, every inference below is weak and **exploratory**.

### 3.2 Results (recomputed by `scripts/revision/analyse_c03.py` from `cross_*.json`)

ATT in seconds: mean ± SD over 3 policies. Rank 1 = shortest ATT.

| Method | QueueSim ATT | CityFlow ATT | CityFlow − QueueSim | Rank QS | Rank CF |
|---|---|---|---|---|---|
| IPPO | 268.8 ± 0.2 | 287.1 ± 0.8 | 18.3 ± 0.6 | 1 | 1 |
| MAPPO | 290.7 ± 1.4 | 313.2 ± 0.9 | 22.5 ± 2.3 | 4 | 4 |
| GNN-MAPPO | 298.1 ± 0.7 | 322.8 ± 1.9 | 24.7 ± 2.6 | 5 | 5 |
| Nash-MAPPO | 287.4 ± 2.9 | 309.5 ± 2.3 | 22.1 ± 1.4 | 3 | 2 |
| NashGAT-MARL | 284.8 ± 2.0 | 311.1 ± 2.6 | 26.3 ± 1.1 | 2 | 3 |

**Ranking of method means.**
- Kendall τ = 0.8: 1 discordant pair out of 10, Nash-MAPPO ↔ NashGAT-MARL. The ranking is **largely, not perfectly, preserved**.
- Exact permutation p-value (one-sided, all 120 orderings) for a τ this large under a random ranking: 5/120 = 0.042.

**Resampling τ.** Distributions are reported, not intervals.

| Scheme | P(τ=0.4) | P(τ=0.6) | P(τ=0.8) | P(τ=1) | 2.5–97.5 % |
|---|---|---|---|---|---|
| A. c03 original: seeds resampled independently within each method (2000 draws, seed 0); reproduces the reported [0.6, 1.0] | 0 | 0.043 | 0.770 | 0.188 | [0.6, 1.0] |
| B. **matched seed blocks** (same seed indices for all methods), exact: all 27 resamples | 0 | 0.037 | 0.963 | 0.000 | [0.73, 0.8] |
| C. independent within method, 20,000 draws | 0.0002 | 0.046 | 0.783 | 0.171 | [0.6, 1.0] |

The bootstrap must preserve matched seed blocks:
- Seed s of every method shares the environment seed and the evaluation episodes.
- Under matched resampling, τ = 1 never occurs: the swap is systematic across the 3 seed blocks, not a resampling artefact.
- With 3 blocks there are only 27 resamples, so no bootstrap interval is reliable. The confirmatory analysis on c04 (10 seeds) uses the matched scheme with 10,000 resamples (protocol v1.0 §6, F4).

**Policy-level agreement** over the 15 frozen policies:
- Pearson r = 0.978;
- Spearman ρ = 0.889;
- Kendall τ = 0.752.

**Pairwise differences** (Welch t-intervals, n = 3 + 3, not corrected for multiplicity):
- The sign of 9 of the 10 method differences is the same in both simulators.
- The exception is Nash-MAPPO − NashGAT-MARL:
  - QueueSim: +2.6 s [−3.4, 8.6];
  - CityFlow: −1.6 s [−7.3, 4.0].

  The interval includes 0 in both simulators, so the two methods are not distinguishable in either one.
- MAPPO − NashGAT-MARL: QueueSim +5.9 s [1.8, 10.0], CityFlow +2.1 s [−3.7, 7.9]. NashGAT-MARL's QueueSim advantage over MAPPO is not resolved in CityFlow.
- IPPO is first in both simulators, by 16–36 s.

**The CityFlow − QueueSim offset depends on the method** (one-way ANOVA on the paired offsets: F = 9.1, p = 0.002):
- smallest for IPPO, +18.3 s;
- largest for NashGAT-MARL, +26.3 s.

The transfer from QueueSim to CityFlow therefore penalises the graph-based and Nash-regularised policies more than IPPO.

Figure: `results/revision/figures/c03_cross_sim.{pdf,png}`. Panel (a) shows the 15 policies, panel (b) the rank slopegraph. Table: `results/revision/analysis/c03_table.tex`.

### 3.3 Rule-based controllers (deterministic: pure simulator differences)

ATT (s); identical demand in both simulators.

| Demand | FixedTime QS | FixedTime CF | MaxPressure QS | MaxPressure CF |
|---|---|---|---|---|
| real | 384.9 | 477.2 | 265.1 | 280.0 |
| flow_2000 | 369.6 | 401.5 | 267.2 | 270.3 |
| flow_2500 | 362.5 | 425.7 | 259.3 | 264.9 |
| ×1.3, ±30 s, seed 11 | 467.0 | 603.4 | 280.5 | 347.2 |
| ×1.3, ±30 s, seed 12 | 462.5 | 602.0 | 278.3 | 345.6 |
| ×1.3, ±30 s, seed 13 | 464.9 | 610.9 | 279.1 | 343.1 |

- MaxPressure beats FixedTime in both simulators in all 6 demands.
- CityFlow is always slower than QueueSim.
- The gap grows with congestion: for FixedTime +32 to +146 s, for MaxPressure +3 to +67 s.

## 4. Spill-back and insertion backlog

### 4.1 Observation

The road-level spill-back share is 0 in every CityFlow configuration. Under FixedTime at +30 % demand:

| Simulator | Entry backlog at the end (vehicles) | Time-averaged backlog (vehicles) | Spill-back share (road-seconds) | Maximum road occupancy |
|---|---|---|---|---|
| CityFlow | 590–623 | 229–244 | 0 | 0.41 |
| QueueSim | 43–62 | 6.0–8.7 | 0.55–0.67 % | 1.0 |

### 4.2 Why the metric misses CityFlow's blocking

The metric is defined in `nashgat/envs/accounting.py` as road vehicles ≥ 90 % of length × lanes / 7.5 m. It is a road-level storage measure. CityFlow's blocking is lane-level and kinematic (source 81ee0f4, `src/roadnet/roadnet.cpp`, `src/engine/engine.cpp`):
- Every Jinan approach lane serves one turning movement, so one lane can be full while the others are nearly empty.
- An upstream vehicle may enter a lane only if `Lane::canEnter` holds: the lane's last vehicle is more than 10 m from the start, or moves at ≥ 2 m/s.
- At the boundary, `Engine::handleWaiting` inserts at most one vehicle per lane per second, and only if `Lane::available` holds: the last vehicle is more than 7.5 m from the start. A waiting vehicle is assigned to one lane at creation.

CityFlow's entry backlog therefore mixes three things:
1. physical spill-back of a lane queue to the boundary;
2. insertion-rate limits;
3. moving traffic near the lane start.

None of these makes a whole road reach 90 % occupancy; the maximum road occupancy was 0.41. QueueSim has no lanes, and it limits entry and discharge by road storage and a saturation rate.

### 4.3 Four quantities that must not be conflated

| Quantity | QueueSim | CityFlow |
|---|---|---|
| physical spill-back (road level) | `spillback_frac` | `spillback_frac` (blind to lanes) |
| physical spill-back (lane level) | n/a (no lanes) | `lane_start_blocked_frac` (new, c03b) |
| road/lane occupancy | `max_occupancy` | `max_occupancy`, `lane_full90_frac` (c03b) |
| blocked discharge (green, queue present, downstream cannot accept) | `blocked_green_frac` (out road at storage) | `blocked_green_frac` (every target lane start-blocked) |
| insertion backlog | `mean_backlog`, split into storage-blocked / rate-limited | `mean_backlog`, split with lower/upper bounds (the lane of a waiting vehicle is not exposed by the API) |

### 4.4 What was changed, and what was not

- `spillback_frac` is **kept unchanged**. No retrospective redefinition, and no comparison across simulators with it.
- The new quantities are diagnostics, measured by `c03b_spillback` (`scripts/revision/spillback_diagnostics.py`) on the same rule-based runs. They have not been executed.
- If they show lane-level blocking in CityFlow, the manuscript will say so. Otherwise it will state that the CityFlow backlog is insertion-limited. In either case the result is reported, not tuned.

### 4.5 Demand clipping

`transform_departures` clips jittered departures to [0, horizon − 1]. In the ±30 s demands this places vehicles at t = 3599 s in both simulators:

| Seed | Vehicles placed at t = 3599 s |
|---|---|
| 11 | 17 |
| 12 | 10 |
| 13 | 21 |

These vehicles are counted as entry backlog at the end:
- In QueueSim they are a sizeable part of the final backlog of 43–62. The time-averaged backlog is the better comparison.
- In CityFlow they are negligible.

The transform is unchanged, because c03 and c09 use it as defined. The effect is documented.

## 5. Consequences for the protocol (frozen v1.0)

See `revision/EXPERIMENTAL_PROTOCOL.md` §2a, §3, §4, §6, §8 and §11. In summary:
- the deterministic build is required;
- a technical gate applies before any long campaign;
- RQ4/F4 use the matched seed-block bootstrap and an exact permutation test;
- the spill-back limitation is stated;
- c07 runs on all 12 agents with a reduced design;
- the worker count is operational.

No configuration was chosen because of how a method performed.
