# Computational budget — mathematics-4691211 major revision

Status: **v0.2 (2026-12-02)**, based on the first real Colab execution (campaign `c01_benchmark`, imported in `results/revision/colab/c01_benchmark/`, commit `76336bd`). Parallel scaling has **not** been measured yet. `c02_scaling` measures it, and every wall-clock figure below that depends on it is a range, not an assumption of perfect scaling.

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

## 3. Campaign estimates

CPU-hours are single-process hours. Wall-clock time = CPU-h / (k × efficiency_k). Until c02 has measured the efficiency, it is shown for an efficiency of 1.0 (optimistic) and 0.5 (pessimistic; hyper-threads).

| Campaign | Content | CPU-h | Wall-clock on 8 vCPUs (eff. 1.0 – 0.5) | Class |
|---|---|---|---|---|
| `c02_scaling` | 1+2+4+8 processes × 3 episodes | 0.1 | ≈ 5 min | light |
| `c02_pilot` | 3 pilot runs (6 episodes, full evaluation, 12-agent best response with budget 1), resume test, checks | ≈ 0.6 | ≈ 15–25 min | light |
| `c03_simulator_validation` | metric validation, 24 rule-based episodes × 2 simulators, 15 QueueSim trainings (5 methods × 3 seeds × 250 episodes), 15 frozen policies × 2 simulators × 11 episodes | ≈ 2.5 | ≈ 30–60 min | light |
| `c04_cityflow_main` | 7 methods × 10 seeds × (250 training + 91 evaluation + cross-evaluation) | ≈ 4.3 × 10 + 14 + 2 ≈ 60 | 7.5–15 h | long, gated |
| `c06_full_br` | 12-agent best response, budget 20, for the 70 c04 models | ≈ 80 (≈ 58 for the 5 principal methods only) | 10–20 h (7–15 h) | long, gated |
| `c07_br_sensitivity` | budgets 50/100/200 for 3 methods × 3 seeds, 2 initialisations | ≈ 60–110 | 8–28 h | long, pending |
| `c08_ablations` | 5 variants × 10 seeds × 250 episodes + evaluation | ≈ 40 | 5–10 h | long, pending |

**Training-budget study (IPPO explanation, separate from the main comparison).** Continuing the c04 checkpoints of 3 methods × 5 seeds to 500 and 1000 episodes costs 15 × 750 × 9 s ≈ 28 CPU-h. It is planned as part of `c05` and is exploratory.

**Total for the reviewer-required items** (c02–c04, c06): about 145 CPU-h, i.e. roughly 18–36 h of wall-clock time on one Colab Pro runtime, spread over several sessions. Drive persistence, or the ZIP restore path, is therefore necessary for c04 and c06.

## 4. Order of execution (reviewer-critical first)

1. **Next Colab session:** `c02_scaling`, `c02_pilot`, `c03_simulator_validation`. These are light and run without Drive; the results are exported as a ZIP.
2. Analyse c02/c03 locally. Freeze the protocol (`revision/PROTOCOL_FROZEN.json`, created at a commit) with the worker count and the c03 findings.
3. `c04_cityflow_main`, then `c06_full_br`. Both are confirmatory, need Drive or explicit ZIP recovery, and take several sessions.
4. Mechanism studies (c05, c07), ablations (c08), communication (c10), scalability (c11).

## 5. Stopping rules (frozen together with EXPERIMENTAL_PROTOCOL.md)

- Seed counts are fixed **before** a campaign starts and never increased in response to results.
- A run interrupted for technical reasons is resumed from its checkpoint, never re-seeded. Resumption is bit-exact (tests, and the `c02_pilot` resume check on CityFlow).
- A run that finishes but diverges is kept and counted in the collapse rate.
- The worker count does not change results, because every job is a separate process with its own seeds. It only changes the wall-clock time.
