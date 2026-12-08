# Final scientific summary of the major revision (mathematics-4691211)

Written 2026-12-07 after the import and audit of c12; updated 2026-12-08 after c09, the last campaign. It summarises the evidence; it does not add any result. Sources: `revision/SCIENTIFIC_AUDIT.md` (§K–§P), `revision/OPERATING_REGIMES.md` (§7–§8), `results/revision/analysis/*.json`, the frozen protocol v1.1 (`revision/EXPERIMENTAL_PROTOCOL.md`, `PROTOCOL_FROZEN.json`) and the c12 pre-registration (`revision/C12_PREREGISTRATION.md`).

## 1. Evidence base

| Campaign | Status | Commit | Design | Unit |
|---|---|---|---|---|
| c02 (technical gate), c03 (simulator validation) | done | 128ae4c / stock build | technical; c03 exploratory (n = 3 policies) | — |
| **c04** CityFlow training, 7 methods | done, **confirmatory** (F1, F2, F4) | 128ae4c | frozen protocol v1.1, Holm per family | training run, 10 per method |
| **c06** best responses, all 12 agents of 70 models | done, **confirmatory** (F2 exploitability, F3) | 128ae4c | frozen protocol | training run |
| c07 best-response budget and initialisation | done, exploratory | 128ae4c | protocol §9 | training run |
| c05 reward mixing, c08 ablations, c10 communication | done, exploratory (ablation family Holm) | 128ae4c | protocol §9 | training run |
| c11 larger networks, transfer, fine-tuning, costs | done, exploratory | 128ae4c | protocol §9, CIs only | training run (5 / 10 / 3) |
| **c12** operating regimes (evaluation only) | done, exploratory, **pre-registered** separately | f8a7a5d (source models 128ae4c) | 20 conditions, families P and S, Holm | training run, 10 per method |
| c09 demand-stress training (×1.5, ±30 s) + 12-agent best responses | done, exploratory; analysis plan fixed before the run | 128ae4c | protocol §9, CIs only | training run, 5 per method |

All Colab results were imported with manifest and commit verification and independently audited (`*_audit.json`). No training or simulation was run locally for the revision results.

## 2. Theory (unchanged by the experiments)
- For the exact state-level gap of the finite-horizon game: an upper bound on exploitability up to a concentrability factor, equilibrium only under coverage, an additive bound without density ratios, robustness to critic error.
- The observation-level gap used in training is a surrogate and not an upper bound (counterexample).
- With a detached critic, the expected gap-penalty update is the selfish policy gradient: the regulariser is reward mixing with α = λ/(1+λ), up to estimator differences, with no cross-agent NashConv terms even with a shared actor. Confirmed exactly on polymatrix games.

## 3. Confirmatory results (c04, c06; Jinan 3×4, CityFlow, 10 runs per method)
- **F1 (efficiency).** NashGAT-MARL 312.0 s, fourth of seven. Faster than MAPPO (−5.5 s) and GNN-MAPPO; 27.8 s [26.7, 28.8] slower than IPPO.
- **F2 (regulariser vs matched mixing).** Nash-MAPPO 29.0 s [24.1, 33.8] slower than Mix-MAPPO; NashGAT-MARL 26.1 s [25.0, 27.1] slower than Mix-GAT-MAPPO; both regularised methods also more exploitable than their mixing controls (+29.0 and +17.8).
- **F3 (exploitability).** Less exploitable than GNN-MAPPO; more than IPPO and both mixing controls. Exploitability rises with travel time across models. Estimates come from a 20-episode best-response budget; c07 shows they are strongly conservative lower estimates whose order is stable for IPPO, MAPPO and NashGAT-MARL.
- **F4 (simulator ranking).** The seven method means rank identically in CityFlow and QueueSim (τ = 1).
- **Messages.** 54 % fewer than GNN-MAPPO; more than the matched gated mixing control.

## 4. Exploratory results
- **Inside the method (c08, c10).** λ > 0 lowers ATT by 15.1 s (Holm, ablation family), with λ ∈ [0.25, 1] equivalent. Attention, the graph actor and the gates do not change ATT within ±5 s. Removing every message at test time changes ATT by < 1.1 s.
- **Mixing (c05).** Plain mixing is faster than the regulariser at every α tested (by 16.5–30.5 s). The team reward, not the critic, explains most of the IPPO advantage (37 s with the same critic).
- **Budget (c05).** At 1000 episodes NashGAT-MARL loses its advantage over MAPPO (+1.5 s [0.4, 2.7]); the gap to IPPO shrinks to 9.7 s; greedy fragility disappears.
- **Larger networks (c11).** Hangzhou: +15.6 s vs IPPO, equivalent to MAPPO. Zero-shot transfer no better than MLP actors; New York +71.5 s vs IPPO. Fine-tuning on New York degrades NashGAT-MARL (+331 s) while IPPO improves (−68 s). Constant-size graph critic (shared with GNN-MAPPO); slowest inference (1.26 ms per New York decision, negligible).
- **Operating regimes (c12, pre-registered).**
  - Never the fastest of 7 controllers (best rank 4/7). P family: 23 better-practical (20 vs FixedTime, 2 vs MaxPressure, 1 vs MAPPO), 1 better below threshold, 25 not significant, 71 worse.
  - No crossover against IPPO, Mix-MAPPO, Mix-GAT-MAPPO or MAPPO along noise (σ ≤ 0.5), failures (k ≤ 6) or demand (≤ ×1.5).
  - Crossover against MaxPressure with detector noise at σ = 0.3 (−12.0 s), not specific: every learned method overtakes it, the MLP methods from σ = 0.1.
  - Smaller degradation than IPPO under noise and failures, not smaller than MAPPO's: an effect of team-reward training.
  - Heavier and directional demand widen the gap (up to +79.6 s vs IPPO at ×1.5).
  - Limits: Jinan only, 250-episode policies, independent Gaussian noise, unfiltered MaxPressure, unperturbed edge features for the graph actors (an asymmetry that may favour them).
- **Heavy congestion, trained in place (c09; plan fixed before the run).**
  - ATT: IPPO 378.8, Mix-MAPPO 383.5, NashGAT-MARL 447.5, MAPPO 508.9 s.
  - NashGAT-MARL is 61.4 s [35.6, 87.2] faster than MAPPO, but 68.7 s slower than IPPO and 64.0 s slower than Mix-MAPPO.
  - Raw best-response sum (primary): NashGAT-MARL −9.6 [−75.8, 56.6], below MAPPO (140.1), not different from IPPO or Mix-MAPPO.
  - Clipped sum (secondary): 57.1, against 7.7 (Mix-MAPPO) and 21.2 (IPPO).
  - Post hoc, against nominal demand: the advantage over MAPPO grows (ATT gap +56.0 s [30.1, 81.9]; 1.7 % → 12.1 %). The deficit to IPPO and Mix-MAPPO grows too (+41.1 and +35.9 s).
  - By the plan's rule, there is no specific benefit: congestion magnifies the value of individual credit, which plain mixing supplies better.
  - Exploitability still rises with travel time (ρ = 0.67).
  - Each seed uses one fixed ×1.5 demand realisation, shared by all methods, their evaluation and their best responses.
  - No diverging objectives were tested.

## 5. Claims ledger

| Claim | Status |
|---|---|
| The detached-critic regulariser equals reward mixing in expectation | **Proved**; confirmed exactly on polymatrix games |
| NashGAT-MARL beats GNN-MAPPO (ATT, messages, exploitability) | **Demonstrated** (confirmatory) |
| NashGAT-MARL beats MAPPO in ATT | **Demonstrated at 250 episodes only** (confirmatory); reversed at 1000 (exploratory) |
| The regulariser helps relative to λ = 0 | **Demonstrated** inside the method (ablation family, Holm) |
| The regulariser is preferable to plain mixing | **Rejected** (confirmatory F2; c05 at every α) |
| Graph communication improves control | **Rejected** (c08, c10) |
| Bandwidth saving | **Demonstrated vs always-on graph**, without control value |
| Lower exploitability than individual-reward methods | **Rejected** (F3) |
| Better generalisation to larger networks | **Rejected** (c11) |
| A practical operating regime of absolute advantage over IPPO or plain mixing | **Not found** in any tested condition (c04, c09, c11, c12) |
| Larger advantage over MAPPO under heavy congestion | **Observed** (c09, exploratory, post hoc comparison with nominal), explained by individual credit and **shared, more strongly, by plain mixing and IPPO** |
| Graceful degradation under noise and failures | **Demonstrated vs IPPO, shared with MAPPO** (team-reward effect; c12) |
| Advantage over MaxPressure | **Only** under unfiltered detector noise σ ≥ 0.3, shared by all learned methods (c12) |
| Superiority in general | **Not claimed** |

## 6. Integrity record
- Frozen protocol v1.1 and the c12 pre-registration are unchanged (SHA-256 pinned and re-checked).
- No hypothesis, family, threshold or decision rule was modified after seeing results. Negative and positive results are reported alike.
- Documented operational events, none affecting results:
  - N9 (c10): first attempt of three jobs failed on a missing `PYTHONPATH`; rerun identical (SCIENTIFIC_AUDIT §N).
  - P2 (c12): first attempt stopped at the Jinan data check because the manifest pinned CRLF-converted hashes taken from a Windows working copy; the author converted the Colab copies to CRLF without changing any JSON value or disabling the check; deterministic rules reproduce c04 bit for bit (§P).
  - D1 (c12 analysis): a type test (`is not True`) rejected conservation flags stored as 1.0; the rule (no failed episode) is unchanged (§P).
  - Q9 (c09): the frozen code draws the ×1.5/jitter demand once per run seed, so each seed has one realisation shared by the four methods, their evaluation and their best responses. This is a property of the design, stated in the manuscript (§Q).
  - c09 operations: 28 session interruptions, 24 jobs resumed from verified checkpoints or at the next best-response agent; all outputs hash-verified (§Q).
- Exploratory analyses are labelled as such everywhere (manuscript, matrix, audit).

## 7. Bottom line
The surviving contribution is the formal reduction of detached-critic exploitability regularisation to reward mixing, together with a controlled, pre-registered measurement study that confirms its prediction: on this benchmark the direct form (plain reward mixing) is preferable, and no tested operating regime makes NashGAT-MARL the preferable controller. The welfare–stability tension is weak with queue-based individual rewards; a benchmark with genuinely conflicting objectives, and regularisers that act through the other agents' policies, are the open directions.
