# Computational budget — mathematics-4691211 major revision

Status: **v0.4 (2026-12-02)**. Parallel scaling is now measured: `c02_scaling`, commit 8035f7e, imported in `results/revision/colab/c02_scaling/`. All wall-clock figures use measured throughputs. The planning figure is the conservative one (§2a). Earlier versions: v0.3 defined all campaigns c02–c11; v0.2 used the first Colab execution (`c01_benchmark`, commit `76336bd`).

## 1. Measured costs on Colab Pro (CPU runtime)

Runtime: Python 3.12.13, torch 2.11.0+cpu, 8 logical CPUs, Linux x86_64, one torch thread per process. Source: `results/revision/colab/c01_benchmark/benchmark_cityflow.json` (median of 3 training episodes, one process at a time). These are **cost measurements, not scientific results.**

| Method | CityFlow s/episode | simulator s | simulator share | update s | est. h / 250 episodes (1 process) | QueueSim s/episode |
|---|---|---|---|---|---|---|
| IPPO | 8.22 | 7.50 | 91 % | 0.17 | 0.571 | 1.05 |
| MAPPO | 8.44 | 7.58 | 90 % | 0.27 | 0.586 | 1.24 |
| GNN-MAPPO | 9.76 | 8.20 | 84 % | 0.66 | 0.678 | 1.89 |
| Nash-MAPPO | 8.63 | 7.79 | 90 % | 0.28 | 0.600 | 1.16 |
| NashGAT-MARL | 9.31 | 7.55 | 81 % | 0.70 | 0.647 | 2.20 |

- Best-response cost in the c01 benchmark: one training episode plus two evaluation episodes took 24.4–27.9 s, i.e. about 8–9 s per best-response episode. `c02_pilot` measures it again, per agent, inside the 12-agent protocol (`br_cost` in `pilot_report.json`).
- Peak RSS was 512–571 MB per process. With 8 processes that is about 4.6 GB, which fits a high-RAM runtime.
- The harmonised metric accounting added in revision v2 costs about 1–2 % of simulator time (provisional: measured in a short local Docker check before the Colab-only policy; c02 on Colab supersedes it). This was measured locally on full CityFlow episodes, old vs new backend, with identical results.
- The explicit reward-mixing controls have the same networks as MAPPO (`mix_mappo`) and NashGAT-MARL (`mix_gat_mappo`). Their costs are **assumed** equal to those methods until `c02_pilot` measures `mix_mappo`.

**Consequences.** Training is simulator-bound (81–91 %), so a GPU brings nothing and a CPU runtime is required. Throughput comes only from running independent processes concurrently, and Colab's 8 logical CPUs are hyper-threads. **Perfect scaling is not assumed.** `c02_scaling` runs 1, 2, 4 and 8 concurrent CityFlow training processes and recommends a worker count, which is then used for `REVISION_WORKERS`.

## 2. Unit costs per trained model (CityFlow, Jinan, 1 process; derived from §1)

| Item | Episodes | CPU time |
|---|---|---|
| Training, 250 episodes | 250 | 0.57–0.68 h |
| Evaluation (revision protocol): 20 nominal + 1 greedy + 6 robustness conditions × 10 + Hangzhou × 10 | ≈ 91 (Hangzhou is larger) | ≈ 0.2 h |
| Cross-simulator evaluation (11 episodes in each simulator) | 11 + 11 | ≈ 0.03 h |
| Network best response, budget 20, 20 paired evaluation episodes: 20 baseline + 12 × (20 training + 20 evaluation) | 500 | ≈ 1.15 h |
| Best response at budget 200 for one model (12 agents) | ≈ 2,660 | ≈ 6 h; **subset only** |

## 2a. Measured parallel throughput (c02_scaling, 8 vCPUs, NashGAT-MARL, CityFlow, 3 episodes per process)

| Processes | Steady state (episodes/h) | End to end, including start-up (episodes/h) | Median episode (s) |
|---|---|---|---|
| 1 | 372 | 246 | 9.7 |
| 2 | 653 | 483 | 11.1 |
| 4 | 531 (anomalous) | 461 | 27.4 |
| 8 | **1591** | **982** | 18.2 |

The two rates are defined as follows:
- **Steady state:** sum over processes of 3600 / median in-process episode time.
- **End to end:** k × episodes / total wall time.

Eight processes give the highest throughput under both definitions. Each level was measured once, over 3 episodes, and the k = 4 level is anomalous (a transient VM slowdown is the likely cause). `c02_scaling_repeat` therefore repeats the measurement 3 times, in random order, with 1/2/4/6/8 processes.

**Planning rule (conservative).**
- Wall-clock is computed with the end-to-end rate at 8 processes: 982 episodes/h, i.e. 2.7 episode-equivalents per process-hour of a 9 s episode. This gives **wall-clock h ≈ 0.41 × CPU-h**, where CPU-h are the single-process hours of §3.
- The optimistic figure uses the steady-state rate: wall-clock h ≈ 0.25 × CPU-h.
- For long jobs (≥ 250 episodes) the start-up is amortised, so the true value lies between the two.

## 3. Campaign estimates (v0.4; protocol v1.0)

- **CPU-h** are single-process hours from the c01 unit costs: ≈ 9 s per training episode, ≈ 8.5 s per evaluation or best-response episode.
- **Wall-clock** is given at 8 processes, conservative – optimistic (§2a).
- **"Assumed"** marks costs that have not been measured.

Best-response cost per model and budget b (12 agents, 20 paired evaluation episodes) = 12 × (b + 20) + 20 episodes:

| Budget b | Episodes |
|---|---|
| 20 | 500 |
| 50 | 860 |
| 100 | 1,460 |
| 200 | 2,660 |

| Campaign | Content | Jobs | CPU-h | Wall-clock, 8 processes | Status |
|---|---|---|---|---|---|
| `c02_scaling` | 1/2/4/8 processes × 3 episodes | 1 | 0.1 | 5 min (measured: 4.5 min) | **done** (8035f7e) |
| `c02_pilot` | first version | 5 | ≈ 0.6 | 15–25 min | done; resume **failed** (8035f7e) |
| `c03_simulator_validation` | 15 QueueSim trainings, rules, cross-evaluation | 23 | ≈ 2.5 | 30–60 min | **done** (8035f7e) |
| `c02_determinism` | build the stock CityFlow (~5–10 min); 2 builds × 2 processes × 6 open-loop episodes (3 probe + 3 impact seeds); FixedTime/MaxPressure × 6 demands × 2 simulators with the patched build (v5) | 1 | ≈ 0.4 | 30–45 min | ready |
| `c02_pilot` (v1.0) | 3 pilot runs; resume test: 3 runs × 6 episodes, BR; checks | 5 | ≈ 0.9 | 20–35 min | ready |
| `c02_scaling_repeat` | 1/2/4/6/8 processes × 4 episodes × 3 repeats | 1 | ≈ 2.4 (machine fully used) | 25–40 min | ready |
| `c03b_spillback` | rules × 6 demands × 2 simulators, instrumented | 1 | ≈ 0.2 | 10–20 min | ready |
| `c04_cityflow_main` | 7 methods × 10 seeds × (250 + 91 evaluation) + cross-evaluation | 77 | ≈ 60 | 24 – 15 h | gated |
| `c06_full_br` | 12-agent best response, budget 20, 70 c04 models | 70 | ≈ 80 | 33 – 20 h | gated |
| `c05_reward_mixing` | α ∈ {0.1, 0.5} × 2 × 5 seeds; IPPO + central critic × 5; 3 methods × 5 seeds, 250 → 1000 episodes | 40 | ≈ 46 | 19 – 12 h | gated |
| `c07_br_sensitivity` | 3 methods × 3 seeds, 12 agents; b50, b100 × 2 initialisations, b200 × 1, b20 second initialisation | 54 | ≈ 166 | 68 – 42 h | gated |
| `c08_ablations` | 5 ablations × 10 seeds; λ, μ sweeps × 5 seeds | 70 | ≈ 49 | 20 – 12 h | gated |
| `c09_conflict` | demand × 1.5: 4 methods × 5 seeds + 12-agent BR | 40 | ≈ 58 (**assumed** 1.5× episode cost) | 24 – 15 h | gated |
| `c10_communication` | message loss on 30 frozen policies; NashGAT p = 0.3 × 5 seeds | 8 | ≈ 7 | 3 – 2 h | gated |
| `c11_scalability` | Hangzhou/New York timing, training, transfer, fine-tuning | 39 | ≈ 40 (**assumed**; `bench_*` measure it first) | 16 – 10 h | gated |

**Totals.**

| Scope | CPU-h | Wall-clock, 8 processes (conservative – optimistic) |
|---|---|---|
| Next session: technical validation + diagnostics (c02_determinism, c02_pilot, c02_scaling_repeat, c03b) | ≈ 4 | ≈ 1.5–2.5 h |
| Reviewer-critical confirmatory core (c04, c06) | ≈ 140 | **57 – 35 h** |
| + mechanism, ablations, demand stress, communication, scalability (c05, c08, c09, c10, c11) | ≈ 200 | 82 – 50 h |
| + best-response sensitivity (c07) | ≈ 166 | 68 – 42 h |
| **Everything still to run** | **≈ 510** | **≈ 207 – 128 h** |

**Comparison with v0.3.** v0.3 gave ≈ 565 CPU-h and 71–141 h of wall-clock, assuming parallel efficiency between 1.0 and 0.5. The measured end-to-end efficiency at 8 processes is 982 / (8 × 372) = 0.33, so the conservative wall-clock time is about 1.5× the pessimistic v0.3 figure. c07 is reduced by ≈ 56 CPU-h (budget 200 with one initialisation, all 12 agents).

**Sessions.** On Colab Pro this is many sessions: sessions are limited in duration and may be interrupted. Drive persistence (`USE_DRIVE = True`) is therefore required for c04–c11. Resuming across sessions requires the technical gate (deterministic build, bit-identical resume) to have passed.

**Best response.** The best-response studies (c06, c07, c09) make up about 50–60 % of the remaining CPU-h (c09 also includes training).

**Not included (not implemented).** A heterogeneous-priority conflict scenario (controllers operated by authorities with different objectives) needs new reward code. It is listed in `REVISION_PLAN.md` as optional and has no cost estimate.

## 4. Order of execution (reviewer-critical first)

1. **Next Colab session:** `c02_determinism`, `c02_pilot`, `c02_scaling_repeat`, `c03b_spillback`. These are light, so local storage plus the ZIP export is enough.
2. **c04 can start in the same session** if the two technical checks pass: the runner checks this itself and refuses otherwise. For c04 and later, use Drive (`USE_DRIVE = True`), because c04 alone takes about one day of wall-clock time.
3. `c04_cityflow_main`, then `c06_full_br` (confirmatory).
4. `c10` and the `c11` timing jobs (cheap). Then `c05`, `c08`, `c09`, `c07` and the `c11` training, by decreasing reviewer priority.

## 5. Stopping rules (frozen together with EXPERIMENTAL_PROTOCOL.md)

- Seed counts are fixed **before** a campaign starts and never increased in response to results.
- A run interrupted for technical reasons is resumed from its checkpoint, never re-seeded. Resumption must be bit-exact. On CityFlow it failed at 8035f7e (heap-address-dependent tie-breaking inside CityFlow). It is corrected by the `deterministic-v1` build and must be re-verified by `c02_pilot`/`c02_determinism` before any long campaign.
- A run that finishes but diverges is kept and counted in the collapse rate.
- The worker count does not change results: every job is a separate process with its own seeds, and the simulator build is deterministic (protocol v1.0 §2a). It only changes the wall-clock time.

## Update v0.5 (2026-12-02, protocol v1.1)
- `c02_determinism` now also repeats the c03 rule runs with the patched build and runs 3 impact seeds per build and process: ≈ +0.3 CPU-h, ≈ 30–45 min wall-clock instead of 15–25 min.
- `c10`: the traffic analysis re-uses the evaluation seeds (one extra rollout per run and seed, no training): < 1 CPU-h on top of the c10 budget.
- `c11`: Jinan timing job added (1 episode) and inference timing (200 forward passes per method): negligible.
- No other change; totals unchanged within rounding (everything still to run ≈ 510 CPU-h, ≈ 128–207 h at 8 processes; c04 + c06 core ≈ 140 CPU-h, ≈ 35–57 h).


## Update v0.6 (2026-12-02, after the technical validation at commit 128ae4c)

**Measured (c02_scaling_repeat, Colab 2026.07, 8 vCPUs AMD EPYC 7B12, NashGAT-MARL, CityFlow deterministic-v1, 4 episodes per process, 3 repeats in random order; medians).** Source: `results/revision/colab/commit_128ae4c022/c02_scaling_repeat/scaling_repeat.json`. Cost measurements, not scientific results.

| Processes | Steady state (episodes/h) | min–max | Parallel efficiency | End to end (episodes/h) |
|---|---|---|---|---|
| 1 | 272.2 | 236.0–293.5 | 1.00 | 186.1 |
| 2 | 524.1 | 498.6–568.5 | 0.96 | 372.7 |
| 4 | 979.7 | 895.9–1018.8 | 0.90 | 735.7 |
| 6 | 1197.5 | 1178.5–1277.3 | 0.73 | 939.1 |
| 8 | **1964.3** | 1941.2–2214.3 | **0.90** | **1379.4** |

- `REVISION_WORKERS = 8` is kept whenever 8 vCPUs are available (highest throughput under both definitions; the k = 4 anomaly of c02_scaling did not recur).
- The median single-process episode took 13.2 s in this session against 9.3 s in the c01 benchmark (another VM): per-episode cost varies by about ±40 % between Colab machines. Estimates are therefore given in **episodes** and converted with the two measured 8-process rates: **optimistic = 1964 episodes/h** (steady state), **conservative = 1379 episodes/h** (end to end, start-up included; long jobs amortise start-up, so the truth lies between).
- Episode counts per campaign are those of §3 (CPU-h × 400 episodes for the campaigns given in CPU-h at 9 s per episode). NashGAT-MARL training episodes are among the most expensive; evaluation and IPPO/MAPPO episodes are cheaper, so the figures are mildly conservative.

| Campaign | CityFlow episodes | Wall-clock at 8 processes (optimistic – conservative) |
|---|---|---|
| `c04_cityflow_main` (70 runs × (250 training + 91 evaluation episodes, as in §3); QueueSim cross-evaluation negligible) | ≈ 23,900 | **12.2 – 17.3 h** (70 jobs = 9 waves of ≈ 1.4 h: ≈ 12.6 h at best) |
| `c06_full_br` (70 models × 500 episodes) | 35,000 | 17.8 – 25.4 h |
| `c05_reward_mixing` | ≈ 18,400 | 9.4 – 13.3 h |
| `c08_ablations` | ≈ 19,600 | 10.0 – 14.2 h |
| `c09_conflict` (assumed 1.5 × episode cost) | ≈ 23,200 (equivalent) | 11.8 – 16.8 h |
| `c10_communication` | ≈ 2,800 | 1.4 – 2.0 h |
| `c11_scalability` (assumed; `bench_*` measure it first) | ≈ 16,000 | 8.1 – 11.6 h |
| `c07_br_sensitivity` | ≈ 66,400 | 33.8 – 48.2 h |
| **Confirmatory core (c04 + c06)** | ≈ 58,900 | **30 – 43 h** (v0.5: 35 – 57 h) |
| + c05, c08, c09, c10, c11 | ≈ 80,000 | 41 – 58 h |
| + c07 | ≈ 66,400 | 34 – 48 h |
| **Everything still to run** | ≈ 205,300 | **≈ 105 – 149 h** (v0.5: 128 – 207 h) |

**Sessions.** c04 needs one long session (≈ 13–18 h) or two; it requires `USE_DRIVE = True` (long campaign) and resumes from Drive checkpoints after a disconnection, which `c02_pilot` showed to be bit-identical at this commit. c06 can start in the same or the next session once all 70 c04 runs are complete (it requires their `DONE.json`).

**Technical-validation session actually used** (commit 128ae4c, 10/10 jobs successful): environment check 12:05 UTC, export 13:12 UTC, CityFlow compiled in 41 s; the four campaigns took ≈ 1.1 h of wall-clock, within the 1.5–2.5 h forecast.

## Update v0.7 (2026-12-03, after c04_cityflow_main at commit 128ae4c)

**Measured on c04 (8 workers, Colab CPU High-RAM 2026.07).** Source: per-job logs and `DONE.json` timings in `results/revision/colab/commit_128ae4c022/c04_cityflow_main/`.

- First job started 2026-12-02 15:43:14 UTC; campaign status final 2026-12-03 00:35:42 UTC: **8 h 52 min of elapsed time, including one runtime disconnection** (jobs started at about 21:25–21:52 UTC were restarted at 23:46 UTC; six Mix-GAT-MAPPO runs resumed from checkpoints, four at episode 250 and two at episode 160; two cross-evaluations restarted).
- 70 training jobs (250 training + 91 evaluation episodes each): median wall time **0.71 h per job** (0.24–0.90 h; the short ones are resumed jobs), i.e. ≈ 7.5 s per episode per process with 8 processes running. Summed completed job time: 48.3 process-hours. Training medians per method 1610–2207 s, evaluation 553–838 s.
- 7 cross-evaluation jobs: 14–21 min each.
- Without the interruption, c04 would have taken ≈ 6.5–7 h (9 waves of ≈ 0.71 h plus cross-evaluation). The v0.6 forecast (12.2–17.3 h) was conservative by a factor of ≈ 2: the `c02_scaling_repeat` episodes (4 per process) include start-up and were run on a slower VM.

**Re-estimate (per-episode cost 7.5 s per process at 8 processes, from c04; best-response episodes assumed to cost the same as training episodes, which the c02_pilot best-response timings do not contradict once its 2× slower short-run regime is accounted for).** "Expected" = episodes × 7.5 s / 8, rounded up to whole waves of the longest jobs; "conservative" = expected × 1.5 (disconnections, slower VM, Drive I/O).

| Campaign | Jobs | CityFlow episodes | Longest job | Expected – conservative wall-clock |
|---|---|---|---|---|
| `c06_full_br` (70 models × [20 baseline + 12 agents × (20 + 20)]) | 70 | 35,000 | ≈ 1.05 h | **≈ 9.5 – 15 h** |
| `c10_communication` (3 loss sweeps on 10 c04 runs each + 5 trainings) | 8 | ≈ 3,000 | ≈ 1.3 h | ≈ 1.5 – 2.5 h |
| `c05_reward_mixing` (25 trainings + 15 continuations to 1000 episodes) | 40 | ≈ 18,300 | ≈ 1.6 h | ≈ 5 – 7.5 h |
| `c08_ablations` | 70 | ≈ 19,000 | ≈ 0.6 h | ≈ 5 – 7.5 h |
| `c09_conflict` (×1.5 demand; cost per episode assumed ×1.5) | 40 | ≈ 15,400 (≈ 23,100 equivalent) | ≈ 1.6 h | ≈ 6 – 9 h |
| `c11_scalability` (Hangzhou/New York cost **not measured**; `bench_*` jobs run first) | 39 | — | — | ≈ 8 – 12 h (assumed) |
| `c07_br_sensitivity` (9 models × budgets 20/50/50/100/100/200) | 54 | ≈ 70,200 | ≈ 5.5 h (b = 200) | ≈ 18 – 28 h |
| **Everything still to run** | | | | **≈ 53 – 81 h** (v0.6: 105–149 h) |

**c06 dependencies and cost.** Each c06 job requires the `DONE.json` of its c04 run under the same results root (`commit_128ae4c022a4/c04_cityflow_main/runs/...`, on Drive), which exists for all 70. c06 needs Drive (long campaign) and resumes per agent (`br_state.json`) after a disconnection. One session of ≈ 10–15 h, or two.

## Update v0.8 (2026-12-03, after c06_full_br at commit 128ae4c)

**Measured on c06 (8 workers).** Source: `results/revision/analysis/c06_audit.json` (`operations`).

- First start 2026-12-03 08:28:21 UTC; final status 20:13:06 UTC: **11 h 45 min elapsed, including one session loss** (≈ 14:30–14:41 UTC; 8 NashGAT-MARL jobs resumed per agent). Forecast v0.7: 9.5–15 h.
- Summed job time 86.3 process-hours (median 1.35 h per job; by method 0.91 h MAPPO … 1.54 h Mix-GAT-MAPPO), i.e. ≈ 10.8 h of ideal 8-way wall-clock.
- Per agent deviation (20 training + 20 evaluation episodes): median 375 s (p90 461 s); **≈ 9.4 s per episode per process** at 8 processes (training 9.5, evaluation 9.3), 25 % above the 7.5 s assumed from c04. By method (training / evaluation s per episode): IPPO 8.0 / 8.0, MAPPO 6.3 / 6.1, NashGAT-MARL 11.6 / 11.3. Baseline evaluation (20 episodes) 128–207 s.

**c07_br_sensitivity re-estimated from these per-method rates** (54 jobs = IPPO, MAPPO, NashGAT-MARL × seeds 0–2 × {b20 init 1, b50 init 0/1, b100 init 0/1, b200 init 0}; per job 12 × (b + 20) + 20 episodes; 70,200 episodes):

- CPU: **≈ 167 process-hours** (median rates), 188 (p90 rates); the protocol's ≈ 166 CPU-h is confirmed.
- Longest job: NashGAT-MARL b200 ≈ 8.5 h (≈ 42 min per agent).
- Wall-clock with 8 workers in the runner's job order (jobs are submitted in definition order, so the b200 jobs start late): **≈ 26 h without interruption**; ideal longest-first order would give ≈ 21 h. Conservative (disconnections, slower VM, ×1.3): **≈ 34 h**. This exceeds one Colab session: plan for two sessions; per-agent resume limits the loss per interruption to one agent per running job (≤ 42 min).

| Campaign | Expected – conservative wall-clock |
|---|---|
| `c07_br_sensitivity` | **≈ 26 – 34 h** (two sessions) |
| `c10_communication` | ≈ 1.5 – 2.5 h |
| `c05_reward_mixing` | ≈ 5 – 7.5 h |
| `c08_ablations` | ≈ 5 – 7.5 h |
| `c09_conflict` (incl. 20 best responses at b = 20, now measured at ≈ 1–1.5 h each) | ≈ 6 – 9 h |
| `c11_scalability` (Hangzhou/New York cost not measured) | ≈ 8 – 12 h (assumed) |
| **Everything still to run** | **≈ 52 – 73 h** (v0.7: 53–81 h) |

## Update v0.9 (2026-12-04, c12_operating_regimes prepared; nothing run)

**New exploratory campaign `c12_operating_regimes`** (pre-registered in `revision/C12_PREREGISTRATION.md`).
- **What it runs:** evaluation only, no training.
  - Frozen c04 policies of NashGAT-MARL, IPPO, MAPPO, Mix-MAPPO and Mix-GAT-MAPPO (10 seeds each), plus MaxPressure and FixedTime.
  - 20 conditions: E1 noise ×5, E3 failures ×10, E4 demand ×5.
  - 10 common episodes per condition.
- **Volume:** 153 jobs, 10,000 learned episodes and 400 rule episodes.

**Cost.**
- **Rates used:** the c06 per-method rates at 8 processes, i.e. job time ÷ 500 episodes. That gives IPPO 8.4, MAPPO 6.6, NashGAT-MARL 9.9, Mix-MAPPO 10.0 and Mix-GAT-MAPPO 11.1 s per episode.
- **Adjustments:**
  - about 1 s per episode to build the environment, since every episode has its own environment seed;
  - ×1.3 for the E4 demand.
- **Process time:** **≈ 31 process-hours** (≈ 2,180 s per model). The rules take ≈ 0.5 h.
- **Wall-clock:** **≈ 4 h expected, ≈ 5 h conservative**, with 8 workers in one session.
- **Longest job:** about 20 min (Mix-GAT-MAPPO, E3: 100 episodes). An interruption loses at most one condition, about 2 min per running job.

**Execution and priority.**
- **Commit:** c12 runs at a new commit (cross-commit provenance checks, `regime_eval.py`). It therefore needs its own notebook session (`REPO_COMMIT` = the c12 commit). The c04–c11 campaigns all run at 128ae4c and can be chained in the c07 sessions.
- **Priority:**
  1. c07 (running, must not be interrupted);
  2. c10;
  3. c05, c08, c11, which answer other reviewer comments;
  4. **c12**;
  5. c09.
- **Effect on the total:** c12 adds 4–5 h (≈ 7 %), from 52–73 h to **≈ 56–78 h**.
- **If the deadline is short:** c12 can run right after c07/c10, because it is a single session and needs no new training. That would move c05/c08/c11 back by about 5 h. The decision is the authors'.

| Campaign | Expected – conservative wall-clock |
|---|---|
| `c07_br_sensitivity` | ≈ 26 – 34 h (running) |
| `c10_communication` | ≈ 1.5 – 2.5 h |
| `c05_reward_mixing` | ≈ 5 – 7.5 h |
| `c08_ablations` | ≈ 5 – 7.5 h |
| `c11_scalability` | ≈ 8 – 12 h (assumed) |
| `c12_operating_regimes` (exploratory) | ≈ 4 – 5 h |
| `c09_conflict` | ≈ 6 – 9 h |
| **Everything still to run** | **≈ 56 – 78 h** |

## Update v1.0 (2026-12-05, after c07_br_sensitivity at commit 128ae4c)

**Measured on c07 (8 workers, two Colab sessions).** Source: `results/revision/analysis/c07_audit.json` (`operations`).
- First start 2026-12-03 23:24:30 UTC, final status 2026-12-05 06:37:29 UTC: **31.2 h elapsed** (forecast v0.8: 26–34 h), including the gap between the two sessions; 16 of 54 jobs were resumed per agent.
- Summed job time **189.8 process-hours** (forecast v0.8: 167 median, 188 p90; +14 % on the median). Median job 3.1 h for each method. Per episode (deviation training + evaluation) 9.6–10.1 s per process, the c06 rate.

**What is left (all at commit 128ae4c, except c12).** The c07 overrun is applied as a sensitivity (×1.14) to the conservative column.

| Order | Campaign | Expected – conservative wall-clock | Answers |
|---|---|---|---|
| 1 | `c10_communication` | ≈ 1.5 – 3 h | R1-04, R2-12/13/14 (p = 1), R2-26 |
| 2 | `c05_reward_mixing` | ≈ 5 – 8.5 h | R2-12/13/14, R2-07/R2-15 (α sweep) |
| 3 | `c08_ablations` | ≈ 5 – 8.5 h | R1-05, R2-13 |
| 4 | `c11_scalability` | ≈ 8 – 14 h (Hangzhou/New York cost assumed) | R2-21/22/24/25 |
| 5 | `c12_operating_regimes` (exploratory, own commit 794f11f) | ≈ 4 – 6 h | R2-07/R2-15 (operating regimes) |
| 6 | `c09_conflict` (exploratory) | ≈ 6 – 10.5 h | R2-23 (stress), discussion |
|  | **Everything still to run** | **≈ 30 – 51 h** (v0.9: 56–78 h, of which c07 26–34 h) | |

- **Sessions.** c10, c05 and c08 run at 128ae4c and can be chained in one session (`REVISION_CAMPAIGNS = ["c10_communication", "c05_reward_mixing", "c08_ablations"]`, ≈ 12–20 h). The runner skips verified complete jobs, so a session loss costs at most the running jobs since their last checkpoint. c11 can follow in the same or the next session. c12 needs its own session at its own commit.
- **Priority unchanged:** c10 first (cheapest, three remaining comments: R1-04, R2-26, and the p = 1 condition of R2-12–R2-14), then c05/c08/c11, then c12, then c09.

## Update v1.1 (2026-12-06, after c10_communication, c05_reward_mixing and c08_ablations at commit 128ae4c)

**Measured** (8 workers, two Colab sessions on 2026-12-05/06). Source: `results/revision/analysis/c05_c08_c10_audit.json` (`operations`).

| Campaign | Elapsed | Summed final-attempt job time | Forecast v1.0 (wall-clock) | Notes |
|---|---|---|---|---|
| `c10_communication` | first attempt 09:57Z; final status 20:31Z | 6.7 process-h (5 trainings ≈ 0.74 h each; 3 frozen-policy evaluations ≈ 1.0 h each) | 1.5–3 h | the 3 evaluation jobs failed at the first attempt (PYTHONPATH, 3.4 s each) and ran in the next session (`SCIENTIFIC_AUDIT.md` §N9) |
| `c05_reward_mixing` | 10.2 h | 26.7 process-h | 5–8.5 h | 7 continuation jobs resumed from checkpoints after the session ended; elapsed time includes the gap between sessions |
| `c08_ablations` | 5.1 h | 39.4 process-h (≈ 0.56 h per 250-episode run; ≈ 8.1 s per episode, evaluation included) | 5–8.5 h | no interruption |

**What is left.** Configurations, commit requirements and provenance constraints are in `revision/NEXT_CAMPAIGNS_COLAB.md`.

| Order | Campaign | Commit | Expected – conservative wall-clock | Answers |
|---|---|---|---|---|
| 1 | `c11_scalability` | 128ae4c | ≈ 8 – 14 h | R2-22, R2-24 (partially resolved), R2-25 (remaining) |
| 2 | `c12_operating_regimes` (exploratory, derived) | pushed commit ≥ 794f11f (**push to be authorised**) | ≈ 4 – 5 h | R2-15/R2-07 (operating regimes) |
| 3 | `c09_conflict` (exploratory) | 128ae4c | ≈ 6 – 10.5 h | R2-23 (stress), discussion |
|  | **Everything still to run** | | **≈ 18 – 30 h** (v1.0: 30–51 h) | |

c11 and c09 share the commit and can be chained in one session; c12 needs its own session.

## Update v1.2 (2026-12-06, after c11_scalability at commit 128ae4c)

**Measured** (8 workers, one Colab session, no interruption). Source: `results/revision/analysis/c11_audit.json` (`operations`).

| Campaign | Elapsed | Summed job time | Forecast (wall-clock) | By part (process-h) |
|---|---|---|---|---|
| `c11_scalability` | 4.26 h (13:35–17:50Z) | 26.0 process-h | 8–14 h | benchmarks 0.16 (run alone); Hangzhou training 13.2 (0.43–0.54 h per 250-episode run); zero-shot transfer 4.1 (5–6 min per Hangzhou file, 76–80 min per New York file); New York fine-tuning 8.4 (1.2–1.4 h per 50-episode run) |

The v0.9 assumptions for Hangzhou and New York per-episode costs were pessimistic. The bench jobs measured 7.6–9.7 s per training episode on Hangzhou and 65–86 s on New York for one process running alone (`benchmark_<city>.json`).

**What is left.** None of the remaining campaigns is needed for any reviewer comment: the matrix has 39/39 resolved. Configurations are in `revision/NEXT_CAMPAIGNS_COLAB.md`.

| Order | Campaign | Commit | Expected – conservative wall-clock | Purpose |
|---|---|---|---|---|
| 1 | `c12_operating_regimes` (exploratory, derived, pre-registered) | `f8a7a5dd2149ccb17baed82a0c06ae218d0ecd65` (to be pushed by the author) | ≈ 4 – 5 h | operating regimes (R2-15 complement) |
| 2 | `c09_conflict` (exploratory, protocol §9) | 128ae4c | ≈ 6 – 10.5 h | demand-stress training and best response (R2-23 complement) |
|  | **Everything still to run** | | **≈ 10 – 15.5 h** | |

## Update v1.3 (2026-12-07, after c12_operating_regimes at commit f8a7a5d)

**Measured** (8 workers, one Colab session). Source: `results/revision/analysis/c12_audit.json` and the job markers.

| Campaign | Elapsed | Summed job time | Forecast (wall-clock) | Notes |
|---|---|---|---|---|
| `c12_operating_regimes` | 2.77 h (attempt 2, 00:20–03:06Z) | 21.7 process-h | 4–5 h (31 process-h) | 150 model jobs + 3 rule jobs; 10,400 episodes. Attempt 1 (00:02–00:07Z) stopped every job at the Jinan data check before any policy was loaded (`SCIENTIFIC_AUDIT.md` §P2), about 5 min. |

**What is left.** Only `c09_conflict` (exploratory, protocol §9, commit 128ae4c, ≈ 6–10.5 h; probably less, given c11 and c12 ran faster than forecast). It is not needed for any reviewer comment (39/39 resolved).

## Update v1.4 (2026-12-08, after c09_conflict at commit 128ae4c)
- Measured: 40/40 jobs, 10.9 h elapsed with 8 workers (12:06Z–23:03Z on 2026-12-07), ≈ 42 process-h (trainings 14.5, best responses 27.5). Estimate v1.3: 45–66 process-h, 6–9 h (conservative 10.5 h).
- 28 session interruptions; 24 jobs resumed (trainings from verified checkpoints, best responses at the next agent). No job had to be rerun from scratch.
- All campaigns of the protocol and the c12 pre-registration are now complete. No further Colab compute is planned for the revision.
