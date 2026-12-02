# Research Gap and Originality Assessment

This assessment draws on two sources: the verified literature in [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md), which covers 49 entries checked against Crossref, OpenAlex, DataCite, arXiv and official proceedings on 2026-10-19, and the analysis in [MATHEMATICAL_MODEL.md](MATHEMATICAL_MODEL.md). Scopus could not be accessed, so all indexing statements are marked "requires verification".

## Does the full combination already exist?

The combination examined is dynamic GAT + multi-agent actor-critic + Nash-exploitability regularisation + communication-constrained decentralised execution.

**Answer:** We found no *verified* paper that combines all four for traffic signal control (TSC). Every pair of components does have precedent, and some recent work comes close:

| Closest work | Overlap | Missing (from abstract/title only) |
|---|---|---|
| Fei et al. 2026, *Eng. Res. Express* (`fei2026gatgame`) | GAT, communication constraint, MADDPG, claimed ε-Nash bound O(δ) | not TSC; no exploitability regulariser stated |
| Al-Qudah et al. 2026, *IJDNS* (`alqudah2026nashhgt`) | "Nash-regularised" graph transformer, MARL | value-based (DQN); 6G offloading; no communication budget |
| Samanta 2026, Research Square **preprint** (`samanta2026gatmappoeig`) | GAT + MAPPO + game on transport networks | content not inspected |
| Zhang et al. 2023, IEEE ITSC (`zhang2023nashdqn`); Yan et al. 2024, *Electronics* (`yan2024dcnpg`) | Nash equilibrium inside deep MARL for TSC | no attention; no exploitability measurement; no communication budget |
| Li et al. 2026, IEEE T-SG (`li2026evpricing`) | attention MARL approximating Nash equilibrium in a general-sum Markov game | not TSC |

Before any "first" claim we must read the full texts of `fei2026gatgame`, `alqudah2026nashhgt`, `samanta2026gatmappoeig` and `shen2023nashstackelberg`, and run a Scopus search. Neither has been done.

## A. What existing methods already solve

* **Graph attention for TSC** is mature. CoLight introduced it in 2019, and more recent work has produced heterogeneous GAT, GATv2, hypergraph and GAT-DDPG variants evaluated on the same Jinan and Hangzhou files. A GAT encoder on CityFlow is not a contribution by itself.
* **Learned or dynamic communication graphs** are well studied: IC3Net (gating), TarMAC (targeted attention), TGCNet (dynamic directed graphs), DDFG in TPAMI 2026 (learned factor graphs) and GS-MARL (restricted communication).
* **Exploitability as a training signal** is established for two-player zero-sum games: exploitability descent, NFSP, PSRO and DeepNash.
* **Equilibrium learning in networked or graphical games** has a theory: graphical games (Kearns et al.), Markov potential games (Leonardos et al.), localised actor-critic with Nash-regret bounds in networked MPGs (preprint), and HDP actor-critic for stochastic graphical games (TCSI 2025).

## B. Limitations in the published evidence

These points come from the abstracts and are flagged where we infer them:

1. No TSC paper we found **measures** exploitability. "Nash-aware" TSC methods compute a neighbourhood equilibrium inside the learner but do not report whether the learned joint policy can be exploited by unilateral deviations.
2. Exploitability objectives are tied to two-player zero-sum games. In n-player general-sum games, exact equilibrium computation is PPAD-hard (Daskalakis et al. 2009), and stationary CCE remain hard even in networked zero-sum games (Park et al. 2023).
3. Cooperative graph-MARL for TSC usually optimises a shared or neighbourhood reward. That reward hides the conflict created by individual rewards and by finite road storage.

## C. What remains open

* **Practical:** a measured trade-off, on a standard TSC benchmark, between collective performance, exploitability (estimated with explicit best responses) and communication volume.
* **Theoretical:** a certificate linking a quantity that is cheap to compute during training to exploitability in a partially observable, communication-constrained, general-sum game.

## D. What we can propose without repackaging known algorithms, revised after the analysis

The brief listed four candidate contributions. Here is what survives.

**C1 — "Strategic" graph attention: weakened.** Our attention conditions on measured traffic-coupling edge features (road occupancy and the queue share from the sender). This is a physically motivated proxy for influence, not an estimate of strategic influence such as $\partial J_i/\partial\pi_j$. GATv2 with edge features is standard. **Claim it only as an engineering choice, and test it with ablations** (`nashgat_no_attention`, `nashgat_static_graph`).

**C2 — Nash-aware policy optimisation: substantially revised.** Proposition 4 shows that the differentiable regulariser $\lambda\sum_i[\max_a\hat Q_i-\pi_i\cdot\hat Q_i]$, with the critic detached, has *exactly* the gradient of independent (selfish) policy improvement. The polymatrix test confirms this numerically to $10^{-10}$. The candidate objective $-\sum_iJ_i+\lambda\hat{\mathcal{E}}$ is therefore **reward mixing** between team and individual rewards, which is not a new optimisation principle. What is defensible:

* (C2a) the **interpretation**: the mixing weight trades welfare against an upper-bound surrogate of exploitability (Prop. 1), with explicit assumptions and failure modes (concentrability, state-level aliasing);
* (C2b) an **evaluation protocol** that measures exploitability with approximate best responses on a TSC benchmark, and checks whether the surrogate moves in the same direction as the measured quantity;
* (C2c) the observation that a *full*-gradient NashConv term, which moves the other agents to remove one agent's incentive to deviate, is **not** reducible to reward mixing. In the exact polymatrix experiments its behaviour differs (see EXPERIMENTS.md). A deep version needs a policy-conditioned critic; this is future work, not a result.

**C3 — Communication-efficient coordination: modest.** Bernoulli message gates with a message-count penalty follow IC3Net-style gating. Our contribution is to measure messages, welfare and exploitability jointly; that is not a new mechanism.

**C4 — Theory: modest but correct.**
* Prop. 1: gap-based upper bound on exploitability in the stated POMG policy class, with a concentrability factor. It is a direct consequence of the performance-difference lemma.
* Prop. 2: $2\varepsilon_Q$ critic-error sensitivity.
* Prop. 3: equality in stateless polymatrix games.
* Prop. 4: semi-gradient equivalence to reward mixing. This is a negative result, and it is useful for the field.

**There is no convergence claim.** Convergence of policy gradient to Nash equilibrium is known only in special classes such as Markov potential games, and we have not shown that the traffic game belongs to one.

## Is Nash equilibrium meaningful here?

With a shared reward (fully cooperative), every unilateral deviation that helps one agent helps all of them. Exploitability then measures only how suboptimal the team is, which adds little. We therefore use **individual** rewards, which makes the game general-sum. The equilibrium question then becomes: would an intersection controller, optimising its own queues, deviate from the jointly trained plan? This is meaningful when controllers belong to different operators or districts, or when a controller is retrained locally. It is less meaningful when a single authority operates all signals; in that case welfare is the natural objective and exploitability is a robustness diagnostic, not a requirement. The manuscript states this limitation.

## Novelty statement to use (provisional)

> We study exploitability-regularised graph-attention actor-critic learning for traffic-signal control under individual rewards and a communication budget. We show that the natural differentiable exploitability surrogate reduces, under a detached critic, to mixing collective and individual rewards. We bound exploitability by this surrogate under explicit assumptions, and we measure welfare, best-response exploitability and message volume jointly on the CoLight Jinan 3×4 data in a lightweight queue simulator.

Any claim beyond this needs both the full-text checks listed above and CityFlow results.

## Empirical outcome (added after the experiments; QueueSim only)

The experiments did **not** support the original novelty hypothesis:
* NashGAT-MARL ≈ MAPPO on congestion (p_Holm = 0.26); independent PPO is better than both and is the least exploitable.
* The regulariser's benefit within the GAT architecture is explained by Prop. 4 (individual credit), not by equilibrium selection.
* The gates reduce messages by 68 % without loss. This is a modest and defensible engineering result.

A submission should be framed as **(i)** the formal reduction (Prop. 4) with its numerical confirmation, **(ii)** an exploitability-measurement protocol for TSC, and **(iii)** the negative empirical finding that welfare and exploitability move together on this benchmark. It should not be framed as a new state-of-the-art controller.
