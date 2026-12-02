# Computational budget — mathematics-4691211 major revision

Status: **v0.3 (2026-12-02)**: all campaigns c02–c11 now defined; v0.2, based on the first real Colab execution (campaign `c01_benchmark`, imported in `results/revision/colab/c01_benchmark/`, commit `76336bd`). Parallel scaling has **not** been measured yet. `c02_scaling` measures it, and every wall-clock figure below that depends on it is a range, not an assumption of perfect scaling.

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

## 3. Campaign estimates (all campaigns, v0.3)

CPU-hours are single-process hours computed from the c01 unit costs (training ≈ 9.0–9.3 s/episode, evaluation and best-response episodes ≈ 8.5 s, CityFlow Jinan). Wall-clock time = CPU-h / (k × efficiency_k). Until `c02_scaling` has measured the efficiency on 8 vCPUs, wall-clock is shown for efficiency 1.0 (optimistic) and 0.5 (pessimistic, hyper-threads). **Every figure marked "assumed" rests on a cost that has not been measured yet.**

Best-response cost per model and budget b (12 agents, 20 paired evaluation episodes): 12 × (b + 20) + 20 episodes, i.e. 500 (b = 20), 860 (50), 1,460 (100), 2,660 (200) episodes.

| Campaign | Content | Jobs | CPU-h | Wall-clock, 8 vCPUs (eff. 1.0 – 0.5) | Status |
|---|---|---|---|---|---|
| `c02_scaling` | 1/2/4/8 processes × 3 episodes | 1 | 0.1 | ≈ 5 min | ready |
| `c02_pilot` | 3 pilot runs, resume test, checks | 5 | ≈ 0.6 | 15–25 min | ready |
| `c03_simulator_validation` | metric validation, rules × 2 simulators, 15 QueueSim trainings, cross-evaluation | 23 | ≈ 2.5 | 30–60 min | ready |
| `c04_cityflow_main` | 7 methods × 10 seeds × (250 + 91 eval.) + cross-evaluation | 77 | ≈ 60 | 7.5–15 h | gated |
| `c05_reward_mixing` | α ∈ {0.1, 0.5} × 2 mixing methods × 5 seeds; IPPO + centralised critic × 5; 3 methods × 5 seeds continued 250 → 1000 episodes | 40 | ≈ 46 | 5.7–11.5 h | gated |
| `c06_full_br` | 12-agent best response, budget 20, for the 70 c04 models | 70 | ≈ 80 | 10–20 h | gated |
| `c07_br_sensitivity` | 3 methods × 3 seeds; budgets 50/100/200 × 2 initialisations, plus budget 20 with a second initialisation | 63 | **≈ 222** (12 agents) / ≈ 76 (agents 0,1,5,6) | 28–56 h / 9.5–19 h | gated |
| `c08_ablations` | 5 ablations × 10 seeds; λ ∈ {0.25, 1} and μ ∈ {0.01, 0.2} × 5 seeds | 70 | ≈ 49 | 6–12 h | gated |
| `c09_conflict` | demand × 1.5 (spill-back dominant), 4 methods × 5 seeds + 12-agent best response (budget 20) | 40 | ≈ 58 (**assumed** 1.5× episode cost) | 7–14.5 h | gated |
| `c10_communication` | message loss p ∈ {0, 0.1, 0.3, 0.5, 1} on 30 frozen c04 graph policies × 10 episodes; NashGAT trained with p = 0.3 × 5 seeds | 8 | ≈ 7 | 1–2 h | gated |
| `c11_scalability` | timing on Hangzhou and New York; Hangzhou training 5 methods × 5 seeds; zero-shot transfer of 30 c04 actors to both cities; New York fine-tuning 2 methods × 3 seeds × 50 episodes | 39 | ≈ 40 (**assumed**: Hangzhou ≈ Jinan cost, New York ≈ 16× Jinan per episode); the two `bench_*` jobs measure it first | 5–10 h | gated |

**Totals.**

| Scope | CPU-h | Wall-clock, 8 vCPUs (eff. 1.0 – 0.5) |
|---|---|---|
| Reviewer-critical core (c02, c03, c04, c06) | ≈ 143 | 18–36 h |
| + mechanism, ablations, communication, scalability (c05, c08, c09, c10, c11) | ≈ 200 | 25–50 h |
| + best-response sensitivity, 12 agents (c07) | ≈ 222 | 28–56 h |
| **Everything (c07 with 12 agents)** | **≈ 565** | **71–141 h** |
| Everything with c07 on 4 agents | ≈ 420 | 52–105 h |

On Colab Pro this is several sessions in every case (a session is limited in duration and may be interrupted), so Drive persistence or the ZIP restore path is required for c04–c11. The best-response studies (c06, c07, c09) are about 60 % of the total, which is why the 12-agent versus 4-agent choice for c07 must be made explicitly, before the freeze, in `EXPERIMENTAL_PROTOCOL.md` (`C07_AGENTS` in `run_campaign.py`).

**Not included (not implemented).** A heterogeneous-priority conflict scenario (controllers operated by authorities with different objectives) needs new reward code; it is listed in `REVISION_PLAN.md` as optional and has no cost estimate.

## 4. Order of execution (reviewer-critical first)

1. **Next Colab session:** `c02_scaling`, `c02_pilot`, `c03_simulator_validation` (light, no Drive needed; exported as a ZIP).
2. Analyse c02/c03 locally. Only then: fix the worker count, the c07 agent set and any protocol change, and freeze (`revision/PROTOCOL_FROZEN.json` in a commit). **The protocol is not frozen before the c02/c03 results have been analysed.**
3. `c04_cityflow_main`, then `c06_full_br` (confirmatory).
4. `c10` and `c11` timing jobs (cheap), then `c05`, `c08`, `c09`, `c07`, `c11` training, by decreasing reviewer priority.

## 5. Stopping rules (frozen together with EXPERIMENTAL_PROTOCOL.md)

- Seed counts are fixed **before** a campaign starts and never increased in response to results.
- A run interrupted for technical reasons is resumed from its checkpoint, never re-seeded. Resumption is bit-exact (tests, and the `c02_pilot` resume check on CityFlow).
- A run that finishes but diverges is kept and counted in the collapse rate.
- The worker count does not change results, because every job is a separate process with its own seeds. It only changes the wall-clock time.
