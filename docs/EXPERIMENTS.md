# Experiments

> **Environment:** every traffic number in this file comes from **QueueSim**, a separate lightweight simulator, run on the original CoLight Jinan 3×4 roadnet and flow files. These numbers are not comparable with published CityFlow numbers. CityFlow runs are pending (Colab notebook).

## Protocol

| Item | Setting |
|---|---|
| Training scenario | Jinan 3×4, `anon_3_4_jinan_real.json` (6,295 vehicles), horizon 3,600 s, 10 s decisions, 3 s yellow |
| Methods | IPPO, MAPPO, GNN-MAPPO, Nash-MAPPO (λ = 0.5), NashGAT-MARL (λ = 0.5, μ = 0.05) |
| Budget | 250 training episodes (90,000 decisions per agent) per run, identical for every method |
| Seeds | 5 for the main comparison (0–4); 3 for ablations and sweeps (0–2) |
| Shared hyper-parameters | hidden 64, 4 heads, Adam (actor 5e-4, critic 1e-3), γ = 0.99, GAE λ = 0.95, clip 0.2, 4 epochs × 4 minibatches per episode, entropy 0.01, grad-norm 0.5 |
| Evaluation | 3 stochastic episodes (primary: these evaluate the policy profile π itself) and 1 greedy episode |
| Exploitability | approximate BR for agents {0, 1, 5}: 20 PPO episodes, then 5 + 5 evaluation episodes; report Σ max(δ̂, 0) and raw δ̂ |
| Robustness (no retraining) | observation noise σ = 0.1; 30 % message loss; published flows `_2000` and `_2500`; demand ×1.3 with ±30 s jitter; 2 controllers on fixed-time fallback; zero-shot Hangzhou 4×4; zero-shot New York 28×7 |
| Statistics | mean, s.d., Student-t 95 % CI over seeds; NashGAT against each baseline with Welch t-tests (Mann–Whitney U also reported), Holm-corrected per metric |
| Hardware | Intel Core Ultra 5 235H (CPU only), 10 runs in parallel, 1 torch thread each |

The commands that regenerate everything:

```bash
python scripts/launch_grid.py --workers 10
python scripts/run_rule_based.py
python scripts/run_graphical_games.py --steps 1500
python scripts/eval_transfer_newyork.py double
python scripts/aggregate.py && python scripts/make_tables.py
```

## Results: main comparison (n = 5 seeds per method, QueueSim, Jinan 3×4, stochastic evaluation)

Sources: `results/tables/summary_all_methods.csv`, `per_seed_nominal.csv`, `stat_tests_nashgat_vs_baselines.csv`, `rule_based.csv` and `best_response_per_agent.csv`. Values are mean ± s.d. over seeds. 95 % t-intervals are given in the CSV files and in `paper/tables/main_results.tex`.

| Method | ATT (s) ↓ | Wait (s) ↓ | Queue / int. ↓ | Throughput ↑ | Σᵢ Jᵢ ↑ | BR NashConv, clipped ↓ | BR NashConv, raw | Msgs / agent / step | Greedy ATT (s) | Train time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| IPPO | **269.3 ± 0.8** | **38.2** | **5.32** | **5,803** | **−266.3 ± 4.7** | **0.14 ± 0.27** | −1.71 | 0 | **268.0** | 856 |
| MAPPO | 288.1 ± 3.0 | 58.0 | 8.15 | 5,768 | −401.0 ± 23.2 | 2.98 ± 1.44 | 2.35 | 0 | 404.7 | 864 |
| GNN-MAPPO | 297.7 ± 2.6 | 68.1 | 9.60 | 5,749 | −463.3 ± 17.6 | 11.57 ± 3.53 | 11.57 | 2.83 | 413.9 | 1,574 |
| Nash-MAPPO (λ = 0.5) | 287.2 ± 2.4 | 57.1 | 8.03 | 5,770 | −391.4 ± 12.9 | 2.48 ± 2.12 | −1.01 | 0 | 325.7 | 870 |
| NashGAT-MARL (λ = 0.5, μ = 0.05) | 285.1 ± 2.7 | 54.8 | 7.67 | 5,771 | −373.0 ± 16.0 | 2.99 ± 1.39 | 2.04 | 0.90 | 289.8 | 1,788 |
| FixedTime (rule, 30 s per phase) | 384.9 | 161.9 | 23.68 | 5,511 | — | — | — | 0 | — | — |
| MaxPressure (rule) | 265.1 | 33.7 | 4.68 | 5,816 | — | — | — | 2.83 | — | — |

**Statistical tests: NashGAT-MARL against each baseline** (Welch t, Holm-corrected within each metric; Mann–Whitney U gives the same conclusions):

| Metric | vs IPPO | vs MAPPO | vs GNN-MAPPO | vs Nash-MAPPO |
|---|---|---|---|---|
| ATT | +5.9 %, worse, p_Holm = 0.0003 | −1.1 %, p_Holm = 0.26 (n.s.) | −4.3 %, better, p_Holm = 0.0003 | −0.7 %, p_Holm = 0.26 (n.s.) |
| Σᵢ Jᵢ | −40 %, worse, p_Holm < 0.001 | +7.0 %, p_Holm = 0.12 (n.s.) | +19.5 %, better, p_Holm < 0.001 | +4.7 %, p_Holm = 0.12 (n.s.) |
| BR NashConv | higher, p_Holm = 0.027 | ≈, p_Holm = 1.0 | −74 %, better, p_Holm = 0.014 | ≈, p_Holm = 1.0 |
| Messages | — (IPPO sends none) | — | −68 %, p_Holm = 0.0008 | — |

### Findings (verified, QueueSim only)

1. **Independent PPO is the strongest learned controller on every congestion metric.** It is also the *least* exploitable: its unclipped BR gains average −0.57 per agent, which means 20 episodes of best-response training could not improve on it. It trails the MaxPressure rule by 4.2 s of ATT (269.3 against 265.1). The jointly trained team-reward methods are worse **both** in welfare and in exploitability. In this benchmark we therefore observe no welfare-versus-stability tension. The queue reward appears to align individual and collective interests closely, and the team-averaged reward mainly adds a credit-assignment problem: each agent's signal is diluted by a factor of 12.
2. **The exploitability regulariser has no measurable effect at λ = 0.5.** Nash-MAPPO and MAPPO do not differ significantly in ATT, Σ J or BR NashConv. Prop. 4 predicts a pull towards the IPPO direction; at this λ it is too weak to show. The λ = 2.0 sweep, which is still running, tests a stronger mix.
3. **NashGAT-MARL against GNN-MAPPO:** NashGAT has a significantly lower ATT (−4.3 %), higher Σ J, lower BR NashConv (3.0 against 11.6) and **68 % fewer messages**, with a learned transmission rate of about 0.24–0.44. Against MAPPO, which uses no communication, the differences are not significant. Graph communication as implemented here therefore **does not beat** a no-communication MLP actor trained with the same team reward. The static-graph GNN-MAPPO is the worst learned method.
4. **Greedy evaluation collapses for the team-reward MLP and static-GAT policies.** MAPPO's ATT rises from 288 to 405 and GNN-MAPPO's from 298 to 414. IPPO (268) and NashGAT (290) are stable. These policies depend on their own stochasticity; for example, a deterministic argmax may keep an unproductive phase. We treat stochastic evaluation as primary, because it evaluates the profile π itself, and report greedy evaluation as secondary.
5. **The BR exploitability estimates are noisy.** The standard error of a single per-agent gain is about 1.3 (median of 81 estimates). Apart from GNN-MAPPO, whose gains are positive for all three sampled agents, the per-agent gains of every method lie within about 2 standard errors of zero. Summing max(δ̂, 0) biases the clipped NashConv upward, so we report the raw sums as well.

### Robustness (mean ATT in seconds over 5 seeds; no retraining)

| Method | Nominal | Obs. noise 0.1 | 30 % link loss | Flow 2000 | Flow 2500 | Demand ×1.3 | 2 failed controllers | Hangzhou (zero-shot) |
|---|---|---|---|---|---|---|---|---|
| IPPO | **269.3** | **279.9** | **269.1** | **271.3** | **263.1** | **289.0** | **303.4** | **318.6** |
| MAPPO | 288.1 | 290.5 | 288.2 | 289.8 | 280.0 | 313.1 | 320.1 | 336.4 |
| GNN-MAPPO | 297.7 | 299.7 | 297.3 | 299.1 | 289.5 | 325.7 | 327.8 | 346.8 |
| Nash-MAPPO | 287.2 | 289.4 | 287.8 | 289.0 | 279.7 | 313.8 | 319.6 | 335.9 |
| NashGAT-MARL | 285.1 | 286.6 | 284.8 | 284.8 | 276.4 | 315.5 | 317.5 | 335.7 |
| MaxPressure (rule) | 265.1 | — | — | 267.2 | 259.3 | 280.5 | 298.9 | 311.9 |

The ranking is stable across every perturbation. A 30 % loss of messages leaves both graph methods unchanged to within 0.4 s. Their attention therefore carries little decision-relevant information here, which is consistent with finding 3. Zero-shot transfer to Hangzhou costs every learned method about 47–51 s.

## Results: exact graphical games (closed-form NashConv, 5 seeds, 1,500 Adam steps)

Source: `results/graphical_games/summary.csv`; figure: `paper/figures/graphical_games_frontier.png`.

* **Networked PD (3×4 grid; unique NE = all-defect; welfare optimum = all-cooperate).** Welfare-only learning reaches W = 102.0 with NashConv = 68.0. Independent gradient play reaches the NE (W = 34.0, NashConv = 0.003). The semi-gradient gap penalty and reward mixing give **identical results at every λ**, as Prop. 4 states: for example, λ = 1 gives W = 84.7 and NashConv = 22.7. The full-gradient NashConv penalty begins moving at a smaller λ (λ = 0.5: W = 89.4, NashConv = 30.2), but its points lie on essentially the same welfare–NashConv frontier. No better trade-off is observed.
* **Anti-coordination (3×4; the checkerboard profile is an efficient NE).** Every objective except the full-gradient penalty ends at the same profiles (W = 30.0 ± 3.7, NashConv ≈ 0.0007). Some seeds stop at sub-optimal pure equilibria, since the maximum is W = 34. The full-gradient penalty **lowers welfare** as λ grows (λ = 4: W = 21.4) and slightly raises NashConv (0.02). In this game it is harmful.

## Ablations and sweeps (seeds 0–2; NashGAT-MARL restricted to the same seeds)

Source: `results/tables/summary_seeds0-2.csv`; figure: `paper/figures/ablations.png`.

| Variant | ATT (s) | Σᵢ Jᵢ | BR NashConv (clipped) | Msgs / agent | Greedy ATT |
|---|---|---|---|---|---|
| **NashGAT-MARL** (λ = 0.5, μ = 0.05) | 283.8 | −364.6 | 2.94 | 0.71 | — |
| w/o GNN (MLP actor, graph critic) | 287.0 | −389.5 | 4.46 | 0 | 464.7 |
| w/o attention (mean aggregation) | 288.1 | −398.0 | 2.44 | 1.06 | 342.4 |
| **w/o Nash reg. (λ = 0)** | **300.5** | **−483.9** | **20.35** | 0.89 | 389.6 |
| w/o comm. penalty (μ = 0) | 284.5 | −368.5 | 3.97 | 0.93 | 295.7 |
| static graph (no gates, λ = 0.5) | 286.4 | −387.5 | 2.81 | 2.83 | 295.7 |
| λ = 0.1 | 286.0 | −382.0 | 6.25 | 1.05 | 286.9 |
| λ = 2.0 | 282.9 | −361.7 | 2.85 | 1.29 | 299.4 |
| μ = 0.2 | 283.9 | −366.1 | 3.82 | **0.35** | 286.8 |
| GNN-MAPPO (s0–2) | 297.1 | −458.1 | 9.99 | 2.83 | — |
| Nash-MAPPO λ = 0.5 (s0–2) | 287.3 | −390.6 | 2.83 | 0 | — |
| **Nash-MAPPO λ = 2.0** | **478.8** (320 / 342 / 774) | −1432.9 | 122.8 | 0 | 1082.2 |
| MAPPO (s0–2) | 287.4 | −395.3 | 3.29 | 0 | — |

With 3 seeds and 8 ablation comparisons against NashGAT, **no difference survives Holm correction**. The smallest p-values are 0.015 for ATT and 0.030 for NashConv, both from the λ = 0 ablation, which become 0.12 and 0.24 after correction. These findings are therefore *indicative*:

1. **λ is the component that matters.** Removing it gives the largest degradation on every metric and reproduces the GNN-MAPPO behaviour, which is significant with n = 5 in the main table. By Prop. 4, λ adds individual credit to the diluted team signal. We read the effect as credit assignment, not equilibrium selection, which is consistent with IPPO being best.
2. **Attention, the GNN and the gates have small effects** (2–4 s ATT, within seed variability). The gates save bandwidth: the static graph sends 4× more messages for the same ATT.
3. **Communication can be cut further.** μ = 0.2 halves the messages again (0.35 per agent per step) with no ATT change.
4. **Instability with the MLP critic.** Nash-MAPPO at λ = 2.0 is worse than MAPPO on all three seeds, and seed 2 collapses late in training (team return −265 at episode 100, then −1864 at episode 249; critic gap 7.2). With the graph critic, λ = 2.0 is stable. Our hypothesis is a feedback loop between the gap term and an inaccurate Q̂ᵢ. A Q-critic target network or a smaller λ would be the first things to test.

## Zero-shot transfer to New York 28×7 (196 agents)

Source: `results/transfer_newyork_double.csv`. Setup: `anon_28_7_newyork_real_double.json` (11,058 vehicles), QueueSim, horizon 3,600 s, 1 stochastic episode per trained actor, actor weights only.

| Controller | ATT (s), mean ± s.d. over 5 seeds | Throughput | Msgs / agent |
|---|---|---|---|
| MaxPressure (rule) | **884.7** | **5,999** | 3.6 |
| IPPO | 959.2 ± 10.0 | 5,320 | 0 |
| MAPPO | 1,084.1 ± 24.4 | 4,753 | 0 |
| NashGAT-MARL | 1,088.5 ± 44.5 | 4,954 | 1.4 |
| Nash-MAPPO | 1,093.7 ± 33.9 | 4,782 | 0 |
| GNN-MAPPO | 1,125.3 ± 36.2 | 4,614 | 3.6 |
| FixedTime (rule) | 1,336.7 | 3,365 | 0 |

The network is heavily congested (300 m roads; fixed-time ATT 1,337 s), and the Jinan ranking carries over unchanged. Every learned actor runs on 196 agents without modification, but none of them closes the gap to MaxPressure.

## Hypotheses: verdict

| Hypothesis | Verdict (QueueSim, Jinan) |
|---|---|
| H1: graph attention improves congestion over MLP actors | **Not supported.** NashGAT ≈ MAPPO (p_Holm = 0.26); GNN-MAPPO worse than MAPPO |
| H2: the gap regulariser reduces measured exploitability | **Not supported for MLP actors** (λ = 0.5: n.s.; λ = 2.0 unstable). **Directionally supported within the GAT architecture** (λ = 0 → NashConv 20.4 vs 2.9, n = 3, not significant after Holm), explained by Prop. 4 as credit assignment |
| H3: learned gates reduce messages without ATT loss | **Supported** against the always-on graph (−68 %, p_Holm < 0.001, ATT better) and in the μ = 0.2 sweep (−50 % more, ATT unchanged) |
| H4: robustness and transfer | the ranking is stable under all perturbations; no method has a transfer advantage |
| Implicit hypothesis: a welfare-versus-stability tension exists | **Not observed.** The most efficient learned profile (IPPO) is also the least exploitable |

## Pending (not done in this study)

* **CityFlow runs**: the notebook supports them (`BACKEND = "cityflow"` on Colab). None was executed here.
* Best-response exploitability for all 12 agents, not 3, and with longer BR training.
* A Q-critic target network for the λ = 2.0 MLP instability.
* Full-text reading of the closest prior works (see RESEARCH_GAP.md).
