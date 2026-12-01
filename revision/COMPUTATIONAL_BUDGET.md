# Computational budget — mathematics-4691211 major revision

Status: **v0.1 (2026-12-01)**, based on measured costs. Re-measure on the actual Colab runtime with notebook `01` before freezing the protocol.

## 1. Measured costs

Source: `results/revision/benchmark_docker_{cityflow,queuesim}.json`. Setup: Linux container (Debian, Python 3.10, torch 2.4.1 CPU), 1 torch thread, Jinan 3×4, 2 training episodes per method, median per episode. These are **local smoke measurements**, not Colab measurements.

| Method | CityFlow s/episode | of which simulator | QueueSim s/episode | Actor params | Critic params |
|---|---|---|---|---|---|
| IPPO | 5.64 | 4.87 | 0.59 | 10,952 | 6,921 |
| MAPPO | 5.97 | 5.11 | 0.64 | 10,952 | 59,785 |
| GNN-MAPPO | 6.83 | 5.31 | 1.23 | 19,336 | 36,361 |
| Nash-MAPPO | 6.06 | 5.17 | 0.65 | 10,952 | 59,785 |
| NashGAT-MARL | 7.42 | 5.72 | 1.27 | 27,785 | 36,361 |

- One CityFlow best-response step (1 training episode plus 2 evaluation episodes) costs 18–22 s. QueueSim costs 1.3–2.9 s.
- Peak RSS is about 300–340 MB per process. Memory is not a constraint.
- On the original Windows host, QueueSim training ran at 4.1–8.1 s/episode (from `history.csv`). Linux QueueSim is about 7× faster.

### Implications
1. **CityFlow training is simulator-bound.** At least 75% of the time is spent inside `env.step`. A GPU does not help: the networks have 10⁴ parameters and process 12-node graphs. **CPU runtimes are recommended for every Colab notebook.** A GPU runtime only wastes quota.
2. **Parallelism comes from running independent runs as separate processes.** Each process uses 1 thread (`OMP_NUM_THREADS=1`). Throughput scales with the number of vCPUs.
3. **Profiling target.** `CityFlowBackend.reset()` builds a new `cityflow.Engine` every episode and re-parses the road-network JSON each time. Calling `Engine.reset()` instead should save part of the per-episode cost. This will be measured, not assumed.

## 2. Unit costs (CityFlow, Jinan, 1 vCPU)

| Item | Episodes | Estimated CPU time |
|---|---|---|
| Training run (250 episodes) | 250 | 0.40–0.52 h |
| Evaluation suite (nominal, greedy, 6 robustness conditions, Hangzhou transfer) | ≈ 25 | ≈ 0.05 h |
| Full-network best response, budget 20 (12 agents × (20 train + 2×10 eval)) | 480 | ≈ 0.9 h |
| Best-response budget sensitivity, 200 episodes (12 agents) | ≈ 2,600 | ≈ 5 h per model. **Must be restricted to a subset** |

## 3. Campaign estimate (CityFlow)

| Block | Runs | CPU-h (approx.) |
|---|---|---|
| Main comparison: 9 learned methods × 10 seeds × 250 episodes, plus evaluation | 90 | 45 |
| Full-network best response for the main comparison (budget 20) | 90 models | 80 |
| Ablations and sweeps: 10 variants × 10 seeds | 100 | 50 |
| Reward-mixing and critic mechanism study (staged factorial, about 12 cells × 5 seeds) | 60 | 30 |
| Training budget 500/1000 (continuation of shared checkpoints; 3 methods × 5 seeds) | 15 | 25 |
| Best-response budget sensitivity (3 methods × 3 seeds × 12 agents × budgets up to 200) | 9 models | 45 |
| Strategic-conflict scenarios (3 scenario families × 4 methods × 5 seeds) | 60 | 35 |
| Hangzhou and New York (repeated evaluation; fine-tuning on Hangzhou) | — | 15–30 |
| **Total** | | **≈ 330–350 CPU-h** |

Rough wall-clock time with independent processes:

| Platform | Parallel processes | Wall-clock time |
|---|---|---|
| Colab free CPU runtime (2 vCPU, sessions ≤ 12 h, idle disconnects) | 2 | ≈ 170 h, spread over many sessions. **Impractical for the full matrix** |
| Colab Pro/Pro+ high-RAM CPU runtime (≈ 8 vCPU) | 8 | ≈ 45 h |
| Local workstation (14 logical CPUs; **needs your explicit authorisation**) | 12 | ≈ 30 h |

QueueSim is about 6–10× cheaper, so the QueueSim side of every block adds roughly 10–15% to the totals above.

## 4. Prioritisation if resources are limited (reviewer-critical first)

1. QueueSim–CityFlow validation with rule-based controllers and frozen policies (cheap: < 2 CPU-h).
2. Main comparison in CityFlow: 9 methods × 10 seeds.
3. Full-network best response with a budget of 20, for 5 principal methods.
4. Explicit reward-mixing baselines, plain and gradient-matched.
5. Ablations with 10 seeds.
6. Best-response budget sensitivity on a subset.
7. Strategic-conflict scenarios, scalability, and the optional extension.

## 5. Stopping rules (to be frozen in EXPERIMENTAL_PROTOCOL.md)

- Seed counts are fixed **before** a campaign starts. They are never increased in response to p-values.
- A run that crashes for a technical reason (process killed, Colab disconnect) is resumed from its checkpoint, never re-seeded.
- A run that finishes but diverges is kept and counted in the collapse rate.
