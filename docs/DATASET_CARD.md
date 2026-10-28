# Dataset Card: CoLight / CityFlow Jinan 3×4 and Hangzhou 4×4

## Provenance

| Item | Value |
|---|---|
| Source repository | https://github.com/wingsweihua/colight, folder `data/` |
| Retrieval | `git clone --depth 1 --filter=blob:none --sparse`, then `sparse-checkout set data/Jinan data/Hangzhou` and then `sparse-checkout add data/NewYork/28_7`, on 2026-10-19 |
| Commit | `04440b722e7f36d7043a3f2ad8e40c3df301fad3` (commit date 2023-05-05) |
| Local path | `data/raw/colight/data/{Jinan/3_4, Hangzhou/4_4, NewYork/28_7}` |
| Checksums | SHA-256 of every file in `results/dataset_validation.json` (from `scripts/validate_dataset.py`) |
| Licence | The repository's licence terms apply. Check them before redistributing; we do not redistribute the files. |
| Associated papers | CoLight (Wei et al., CIKM 2019, `wei2019colight`) and CityFlow (Zhang et al., WWW 2019, `zhang2019cityflow`) |

**Nature of the data.** The CoLight authors describe the Jinan and Hangzhou flows as derived from real-world traffic records (roadside cameras), anonymised and converted to CityFlow format. Vehicle kinematics are fixed, identical synthetic parameters: length 5 m, maxSpeed 11.111 m/s, minGap 2.5 m. The road geometry is a regularised grid (400 m and 800 m segments, 3 lanes), not the surveyed geometry. **We did not access or verify the raw camera data.** In this project the flows count as *real-derived, simulated* demand. The files with suffixes `_2000`/`_2500` (Jinan) and `_5734`/`_5816` (Hangzhou) are further demand variants published in the same repository. We do not know how they were generated, and we treat them only as alternative demand levels.

## Validation results

From `results/dataset_validation.json` and `tests/test_env_and_models.py`:

| | Jinan 3×4 | Hangzhou 4×4 |
|---|---|---|
| Intersections (total / signalised / virtual) | 26 / 12 / 14 | 32 / 16 / 16 |
| Roads | 62 | 80 |
| Light phases per intersection | 9 (phase 0 = 5 s transition with right turns; phases 1–8 controllable) | 9 |
| RoadLinks (movements) per intersection | 12 (4 approaches × left/straight/right, one start lane each) | 12 |
| Road length | 400–800 m | requires a look at the JSON; reported in the validation file |
| Vehicles, `*_real.json` | 6,295 | 2,983 |
| Vehicles, variants | 4,365 (`_2000`), 5,494 (`_2500`) | 6,538 (`_5734`), 6,984 (`_5816`) |
| Departure window | 0–3,597 s | 0–3,599 s |
| Flow format | one entry per vehicle (`interval=1`, `startTime=endTime`) | same |
| Invalid routes (non-contiguous or unknown roads) | 0 | 0 |
| Movements or phases referencing missing roads/links | 0 | 0 |
| Missing values | none detected; all required keys present | none detected |

No inconsistencies were found. The `issues` list is empty for every file.

## Agent-level game definition

These definitions are used identically for every method:

* **Agents:** the signalised intersections (12 in Jinan), in sorted id order.
* **Actions:** phases 1–8 from the roadnet's `lightphases`. A change triggers a 3 s yellow, during which only the links of phase 0 discharge. Decision interval: 10 s. Horizon: 3,600 s (360 decisions).
* **Observation:** 12 movement queues, 12 approaching-vehicle counts and an 8-dimensional phase one-hot, so 32 features; counts are divided by 20.
* **Individual reward:** $r_i=-\frac{1}{20}\sum_{m\in\mathcal{M}_i}q_m$.
* **Team reward** (welfare-based methods): the mean of $r_i$.

Consequences of the reward choice. The queue reward is myopic and local. A controller can raise its own reward by pushing vehicles downstream, as long as downstream storage is available. When storage is exhausted, spill-back blocks the upstream discharge, so the coupling between neighbours operates through road occupancy. The welfare reward shares this cost equally but dilutes each agent's credit by a factor of $n$. In the experiments this shows up as slower learning for MAPPO-type methods than for IPPO; see EXPERIMENTS.md.

## Simulators

* **QueueSim** (`nashgat/envs/queue_sim.py`) is the local, separate experimental environment: a mesoscopic point-queue model on the original roadnet and flow files. Free-flow travel time is $\lceil L/v_{\max}\rceil$, saturation discharge is 0.5 veh/s per lane, road storage is $L\cdot\text{lanes}/7.5$ m, and spill-back blocking is modelled. It has no car-following, acceleration or lane changing. **Absolute travel times are not comparable with CityFlow numbers in the literature.**
* **CityFlow** (`nashgat/envs/cityflow_backend.py`) is the primary benchmark simulator. It could not be built locally: it has no PyPI wheel, there is no C++ toolchain on the Windows host, and the Docker daemon was not running. It is installed from source in the Colab notebook. Results from the two simulators are never pooled.

## Robustness scenarios (seeded)

| Scenario | Definition | Real or transformed |
|---|---|---|
| `flow_2000`, `flow_2500` | published Jinan demand variants | as published |
| `demand_x1.3` | each vehicle duplicated with probability 0.3, departures jittered by ±30 s (seed 11) | **transformed** |
| `obs_noise_0.1` | Gaussian noise (σ = 0.1) on normalised count features (seed 7) | simulated sensor noise |
| `comm_fail_0.3` | each active message dropped independently with probability 0.3 | simulated |
| `agent_fail_2` | agents 4 and 7 ignore the policy and cycle phases every 30 s | simulated |
| `transfer_hangzhou` | zero-shot transfer of the actor trained on Jinan to Hangzhou 4×4 | as published |

New York 28×7 was not used. Its CityFlow files are not in the CoLight repository's `data/` folder, and running 196 agents for 5 methods × 5 seeds was not computationally feasible on the local CPU in this session.
