# Literature Review: NashGAT-MARL

**Project:** NashGAT-MARL: Dynamic Graph Attention and Nash-Aware Deep RL for Strategic Multi-Agent Coordination
**Components:** dynamic GAT encoder, multi-agent actor-critic (MAPPO-style CTDE), Nash-exploitability regularisation, communication-constrained decentralised execution
**Benchmark:** traffic signal control (TSC) on CityFlow, Jinan 3x4 and Hangzhou 4x4
**Compiled:** 2026-10-19
**BibTeX:** `paper/references.bib` (49 entries, all verified)

## Integrity rules used here

- Every entry was checked against live metadata on 2026-10-19 (Crossref, OpenAlex, DataCite, arXiv API, or the official proceedings page). The verification log is at the end of this file.
- Results and limitations are given only as the abstract states them. Where the abstract was not available from open metadata, the field says **"not extracted"**. Full texts were not read, so per-paper "datasets" and "limitations" come only from abstracts.
- **Scopus:** I had no Scopus access. Journal and proceedings venues are marked "venue typically Scopus-indexed (requires record-level verification)". arXiv and Research Square items are marked "not applicable (preprint)". ICLR/NeurIPS/ICML items are marked "requires verification".
- **Quartiles:** none are given, because none were read from a citable source. Every quartile is **requires verification**.
- **Abbreviations:** PR = peer-reviewed; PP = preprint; TSC = traffic signal control; NE = Nash equilibrium; CTDE = centralised training with decentralised execution.

---

## 1. Comparative literature matrix

Legend for the last five columns: **Graph** = uses a GNN or attention over an agent graph. **Dyn** = the graph or attention changes over time. **Nash** = has an explicit equilibrium or exploitability objective or guarantee. **Comm** = models a communication constraint or cost. **TSC** = evaluated on traffic signal control. Y = yes, P = partly, - = no or not stated in the abstract.

| # | Key | Year | Venue | PR/PP | Topic cluster | Graph | Dyn | Nash | Comm | TSC |
|---|-----|------|-------|-------|---------------|-------|-----|------|------|-----|
| 1 | shi2026ddfg | 2026 | IEEE TPAMI | PR | Dynamic coordination graphs | Y (factor graph) | Y | - | - | - |
| 2 | peng2026gde | 2026 | Neural Networks | PR | GNN-MARL + evolution | Y | P | - | - | - (SUMO driving) |
| 3 | gou2026gsmarl | 2026 | Neural Networks | PR | GNN safe MARL, restricted comm. | Y | P | - | Y | - |
| 4 | liu2025distributednash | 2025 | Automatica | PR | Distributed NE via RL | ? | ? | Y | ? | - |
| 5 | zhang2025graphicalgames | 2025 | IEEE TCSI | PR | Graphical games, HDP/actor-critic | Y (graph game) | - | Y | - | - |
| 6 | kuang2026llmgncf | 2026 | Complex & Intell. Syst. | PR | LLM-built dynamic coord. graph | Y | Y | - | P | - |
| 7 | yu2022mappo | 2022 | NeurIPS (D&B) | PR | MAPPO | - | - | - | - | - |
| 8 | schulman2017ppo | 2017 | arXiv | PP | PPO | - | - | - | - | - |
| 9 | velickovic2018gat | 2018 | ICLR | PR | GAT | Y | - | - | - | - |
| 10 | lowe2017maddpg | 2017 | NIPS | PR | MADDPG, CTDE | - | - | - | - | - |
| 11 | lanctot2017psro | 2017 | NIPS | PR | PSRO / meta-game | - | - | Y | - | - |
| 12 | jiang2020dgn | 2020 | ICLR | PR | DGN graph-conv MARL | Y | Y | - | P | - |
| 13 | singh2019ic3net | 2019 | ICLR | PR | Gated comm. (IC3Net) | - | - | - | Y | - |
| 14 | das2019tarmac | 2019 | ICML (PMLR 97) | PR | Targeted attention comm. | P (attention) | Y | - | Y | - (traffic junction toy) |
| 15 | leonardos2022mpg | 2022 | ICLR | PR | Markov potential games | - | - | Y | - | - |
| 16 | kearns2001graphical | 2001 | UAI | PR | Graphical games | Y | - | Y | P (local msg passing) | - |
| 17 | yang2018meanfield | 2018 | ICML (PMLR 80) | PR | Mean-field MARL | P (neighbours) | - | Y | - | - |
| 18 | hu2003nashq | 2003 | JMLR | PR | Nash Q-learning | - | - | Y | - | - |
| 19 | daskalakis2009complexity | 2009 | SIAM J. Comput. | PR | NE complexity (PPAD) | - | - | Y | - | - |
| 20 | lockhart2019exploitability | 2019 | IJCAI | PR | Exploitability descent | - | - | Y | - | - |
| 21 | perolat2022stratego | 2022 | Science | PR | DeepNash / R-NaD | - | - | Y | - | - |
| 22 | heinrich2016nfsp | 2016 | arXiv | PP | NFSP | - | - | Y | - | - |
| 23 | zhou2023networkedmpg | 2023 | arXiv | PP | Networked Markov potential games | Y (network) | - | Y | Y (local info) | - |
| 24 | park2023networkedzerosum | 2023 | NeurIPS | PR | Networked zero-sum Markov games | Y (network) | - | Y | - | - |
| 25 | moghaddam2025nashseeking | 2025 | IEEE TSMC | PR | Actor-critic NE seeking, general-sum | - | - | Y | - | - |
| 26 | wei2019colight | 2019 | CIKM | PR | GAT for TSC | Y | P | - | Y (learned) | Y |
| 27 | zhang2019cityflow | 2019 | WWW | PR | CityFlow simulator | - | - | - | - | Y |
| 28 | wei2019presslight | 2019 | KDD | PR | Max-pressure RL TSC | - | - | - | - | Y |
| 29 | chen2020mplight | 2020 | AAAI | PR | Decentralised large-scale TSC | - | - | - | - | Y |
| 30 | chu2020marltsc | 2020 | IEEE T-ITS | PR | MA2C decentralised TSC | P (neighbours) | - | - | Y (limited) | Y |
| 31 | wei2021tscsurvey | 2021 | SIGKDD Explorations | PR | TSC-RL survey | - | - | - | - | Y |
| 32 | shang2025magsac | 2025 | IEEE IoT-J | PR | Graph + attention SAC, CTDE | Y | P | - | P | Y (CityFlow) |
| 33 | zhai2025hgatmarl | 2025 | IEEE T-ITS | PR | Heterogeneous GAT MARL | Y | P | - | - | Y |
| 34 | wang2025hypergraphtsc | 2025 | IEEE TMC | PR | Spatio-temporal hypergraph MA-SAC | Y | Y | - | P (edge servers) | Y |
| 35 | yang2025gatddpg | 2025 | Transp. Res. Rec. | PR | GAT-DDPG | Y | - | - | - | Y (Jinan, Hangzhou, NY) |
| 36 | yang2025storeforward | 2025 | Eng. Appl. AI | PR | GAT + store-and-forward, emergency TSC | Y | ? | - | ? | Y |
| 37 | yang2026heterodist | 2026 | Expert Syst. Appl. | PR | Hetero-graph distributional RL, OOD TSC | Y | ? | - | ? | Y |
| 38 | zhang2026sanis | 2026 | Scientific Reports | PR | GATv2 + LSTM neighbourhood sharing | Y | Y | - | P | Y |
| 39 | shen2023nashstackelberg | 2023 | IEEE Access | PR | Nash-Stackelberg hierarchical game, MARL (NSHG-QL, NSHG-DQN), network-wide TSC | ? | ? | P (Nash-Stackelberg) | ? | Y |
| 40 | zhang2023nashdqn | 2023 | IEEE ITSC | PR | Nash DQN, fictitious play | - | - | Y | P (action sharing) | Y (SUMO) |
| 41 | yan2024dcnpg | 2024 | Electronics | PR | Mixed-strategy NE policy gradient TSC | P (neighbour aggregation) | - | Y | P | Y |
| 42 | zhang2025tgcnet | 2025 | AAAI | PR | Dynamic directed graph comm. | Y | Y | - | Y | - |
| 43 | zhang2026commprotocols | 2026 | IEEE TMLCN | PR | Communication-efficiency metrics | P (topology) | P | - | Y | - |
| 44 | mcclusky2024dyngraphcomm | 2024 | arXiv | PP | GAT recurrent message passing | Y | Y | - | Y | - |
| 45 | alqudah2026nashhgt | 2026 | Int. J. Data & Netw. Sci. | PR | Nash-regularised hetero graph transformer DQN | Y | ? | Y | - | - (6G offloading) |
| 46 | fei2026gatgame | 2026 | Eng. Res. Express | PR | GAT + epsilon-Nash under bandwidth limits | Y | Y | Y | Y | - (maintenance) |
| 47 | li2026evpricing | 2026 | IEEE T-SG | PR | Hierarchical attention MARL approximating NE | Y | P | Y | - | - (EV pricing) |
| 48 | cheng2026sgasac | 2026 | Information Fusion | PR | Bayesian Stackelberg + graph attention SAC | Y | ? | P (Stackelberg) | ? | - |
| 49 | samanta2026gatmappoeig | 2026 | Research Square | PP | GAT-MAPPO for interdiction games | Y | Y | ? | ? | - (transport networks) |

"?" means the abstract was unavailable or does not say.

---

## 2. Per-paper details

Each entry lists the methodology, the main mathematical contribution, datasets, reported results, explicit limitations, and its relationship to NashGAT-MARL. All DOIs resolve at `https://doi.org/<DOI>`.

### 2.1 Seed papers (the 6 supplied DOIs)

All 6 seed DOIs resolved on Crossref and are on-topic. None failed.

**[1] shi2026ddfg.** Y. Shi, S. Duan, C. Xu, R. Wang, F. Ye, C. Yuen. "Dynamic Deep Factor Graph for Multi-Agent Reinforcement Learning." *IEEE TPAMI* 48(3):3417-3431, 2026 (online 2025). DOI 10.1109/TPAMI.2025.3634378. PR. Scopus: venue typically Scopus-indexed (requires record-level verification). Quartile: requires verification.
- *Method:* value decomposition. The global value is represented as a factor graph, and a graph-generation policy learns the graph structure on the fly. Max-sum is used for inference.
- *Math contribution:* a theoretical upper bound on the approximation error of high-order decompositions. It shows how the maximum factor order D trades accuracy against computation.
- *Data:* higher-order predator-prey and SMAC.
- *Results:* "consistent gains over strong value-decomposition baselines", with better sample efficiency and robustness (abstract).
- *Limitations:* not stated in the abstract.
- *Relation:* the closest dynamic-graph coordination method in a top venue. It learns the structure, but for cooperative value factorisation, not for equilibrium. It is a strong related-work contrast for the dynamic graph component.

**[2] peng2026gde.** K. Peng, H. Qi, T. Ma. "Graph based multi-agent reinforcement learning with evolutionary population for cooperation." *Neural Networks* 196:108437, 2026. DOI 10.1016/j.neunet.2025.108437. PR. Scopus: venue typically indexed (requires verification). Quartile: requires verification.
- *Method:* GDE combines GNN-based value decomposition with staged evolutionary (gradient-free) policy optimisation over a population.
- *Math contribution:* argues that GNN permutation invariance gives stable convergence on dynamic data. The abstract gives no formal theorem.
- *Data:* SMAC, MAMuJoCo, and autonomous driving in SUMO.
- *Results:* "superior performance" over baselines (abstract). The abstract gives no numbers.
- *Limitations:* not stated in the abstract.
- *Relation:* a fully cooperative GNN-MARL baseline with time-varying neighbour weights and no equilibrium objective.

**[3] gou2026gsmarl.** F. Gou, H. Du, Y. Cai. "A graph-based safe reinforcement learning method for multi-agent cooperation." *Neural Networks* 199:108693, 2026. DOI 10.1016/j.neunet.2026.108693. PR. Scopus: venue typically indexed (requires verification). Quartile: requires verification.
- *Method:* GS-MARL. A message-passing GNN aggregates local observations and variable-size communications, combined with constrained joint policy optimisation under local observation.
- *Math contribution:* constrained (safe) policy optimisation in the CTDE setting.
- *Data:* simulation, plus hardware with Mecanum-wheeled vehicles.
- *Results:* "in large-scale communication-limited scenarios GS-MARL achieves a success rate at least 10% higher than the leading baselines" (abstract).
- *Limitations:* not stated in the abstract.
- *Relation:* directly relevant to communication-restricted graph execution. Its safety constraint is the structural analogue of NashGAT's exploitability penalty used as a regulariser.

**[4] liu2025distributednash.** Q. Liu, H. Yan, K. Chen, M. Wang, Z. Li. "Distributed Nash equilibrium solution for multi-agent game in adversarial environment: A reinforcement learning method." *Automatica* 178:112342, 2025. DOI 10.1016/j.automatica.2025.112342. PR. Scopus: venue typically indexed (requires verification). Quartile: requires verification.
- *Abstract:* not available from Crossref, OpenAlex or Semantic Scholar. The publisher page returned HTTP 403.
- *Method, math, data, results and limitations:* **not extracted**. Only the title is verified: distributed NE computation via RL in an adversarial multi-agent game.
- *Relation:* control-theoretic distributed NE learning. Read the full text before making any specific claim about it.

**[5] zhang2025graphicalgames.** H. Zhang, B.-C. Wang, Y. Cao. "Reinforcement Learning Solutions to Stochastic Multi-Agent Graphical Games With Multiplicative Noise." *IEEE TCSI* 72(7):3570-3583, 2025. DOI 10.1109/TCSI.2025.3548900. PR. Scopus: venue typically indexed (requires verification). Quartile: requires verification.
- *Method:* derives the Bellman optimality equation for discrete-time stochastic graphical games. A value-iteration HDP algorithm is used, with an online actor-critic version that approximates the NE.
- *Math contribution:* NE characterised via coupled Bellman equations, and a convergence proof for value-iteration HDP.
- *Data:* two numerical simulation examples.
- *Results:* effectiveness "verified by two numerical simulation examples" (abstract).
- *Limitations:* not stated. The evaluation is small-scale numerical only.
- *Relation:* the most direct formal ancestor of the "graphical Markov game + actor-critic NE approximation" view in NashGAT. It uses fixed graphs and linear-quadratic-type dynamics, not deep GAT.

**[6] kuang2026llmgncf.** Z. Kuang, Z. Xu, L. Wan, C. Zhang. "LLM-guided graph neural coordination framework for cooperative multi-agent reinforcement learning." *Complex & Intelligent Systems* 12(9):225, 2026. DOI 10.1007/s40747-026-02356-7. PR. Scopus: venue typically indexed (requires verification). Quartile: requires verification.
- *Method:* an LLM builds a Team-Adaptive Coordination Graph that guides agent-level and group-level message passing. The framework adds LLM latent reward shaping ("Chain of Aggregation") and two-stage training.
- *Math contribution:* none formal in the abstract. The contribution is architectural.
- *Data:* SMAC.
- *Results:* "competitive performance compared to representative baselines" (abstract).
- *Limitations:* it manages "computational overhead". The abstract states no explicit limitation.
- *Relation:* an alternative way to build dynamic graphs (semantic, via an LLM) instead of NashGAT's learned attention. It is cooperative only.

### 2.2 Foundational MARL, GNN and equilibrium-learning references

**[7] yu2022mappo.** C. Yu, A. Velu, E. Vinitsky, J. Gao, Y. Wang, A. Bayen, Y. Wu. "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games." *NeurIPS 35* (Datasets & Benchmarks), pp. 24611-24624, 2022. DOI 10.52202/068431-1787. PR. Scopus: requires verification.
- *Method:* MAPPO, i.e. PPO with a centralised value function (CTDE).
- *Data:* MPE, SMAC, Google Research Football, Hanabi.
- *Results:* PPO "often achieves competitive or superior results in both final returns and sample efficiency" compared with off-policy methods (abstract).
- *Limitations:* not stated in the abstract.
- *Relation:* the backbone learner for NashGAT-MARL.

**[8] schulman2017ppo.** J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. "Proximal Policy Optimization Algorithms." arXiv:1707.06347, 2017. **Preprint.** Scopus: not applicable (preprint).
- *Method:* clipped surrogate policy optimisation.
- *Relation:* the base optimiser inside MAPPO.

**[9] velickovic2018gat.** P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, Y. Bengio. "Graph Attention Networks." *ICLR 2018*. https://openreview.net/forum?id=rJXMpikCZ (arXiv:1710.10903). PR. Scopus: requires verification.
- *Method:* masked self-attention over graph neighbourhoods.
- *Data:* Cora, Citeseer, Pubmed, PPI.
- *Results:* "achieved or matched state-of-the-art results" on the four benchmarks (abstract).
- *Relation:* the encoder primitive in NashGAT.

**[10] lowe2017maddpg.** R. Lowe, Y. Wu, A. Tamar, J. Harb, P. Abbeel, I. Mordatch. "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments." *NIPS 30*, 2017. https://proceedings.neurips.cc/paper_files/paper/2017/hash/68a9750337a418a86fe06c1991a1d64c-Abstract.html. PR. Scopus: requires verification.
- *Method:* centralised critics conditioned on other agents' actions, plus policy ensembles.
- *Limitation stated:* policy-gradient variance grows with the number of agents, which is the motivation for the method.
- *Relation:* the CTDE origin for mixed-motive settings.

**[11] lanctot2017psro.** M. Lanctot et al. "A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning." *NIPS 30*, 2017. https://proceedings.neurips.cc/paper_files/paper/2017/hash/3323fe11e9595c09af38fe67567a9394-Abstract.html. PR. Scopus: requires verification.
- *Method:* PSRO. Approximate best responses to meta-strategy mixtures, with empirical game-theoretic analysis.
- *Math contribution:* introduces the joint-policy-correlation metric and unifies InRL, iterated best response, double oracle and fictitious play. The paper is also the standard reference for NashConv/exploitability as an evaluation metric (stated in the full text, which I did not read here; check before citing for that point).
- *Data:* gridworld coordination games, poker.
- *Relation:* source of the exploitability metric and the best-response machinery that NashGAT would approximate.

**[12] jiang2020dgn.** J. Jiang, C. Dun, T. Huang, Z. Lu. "Graph Convolutional Reinforcement Learning." *ICLR 2020*. https://openreview.net/forum?id=HkxdQkSYDB. PR. Scopus: requires verification.
- *Method:* convolution over a changing agent graph with relation kernels (attention), plus a temporal relation regulariser.
- *Results:* substantial gains over existing methods in several cooperative scenarios (paraphrase of the abstract on the ICLR page).
- *Relation:* the canonical dynamic-graph attention MARL baseline (DGN). It is cooperative and has no equilibrium term.

**[13] singh2019ic3net.** A. Singh, T. Jain, S. Sukhbaatar. "Learning when to Communicate at Scale in Multiagent Cooperative and Competitive Tasks." *ICLR 2019*. https://iclr.cc/virtual/2019/poster/770. PR. Scopus: requires verification.
- *Method:* IC3Net, gated continuous communication with individualised rewards.
- *Results:* outperforms baselines as the number of agents grows, and agents learn to stop communicating in competitive cases (abstract summary).
- *Relation:* gating baseline for communication-constrained execution. It is one of the few comm-MARL works evaluated in mixed and competitive settings.

**[14] das2019tarmac.** A. Das, T. Gervet, J. Romoff, D. Batra, D. Parikh, M. Rabbat, J. Pineau. "TarMAC: Targeted Multi-Agent Communication." *ICML 2019*, PMLR 97:1538-1546. https://proceedings.mlr.press/v97/das19a.html. PR. Scopus: requires verification.
- *Method:* attention-based targeted, multi-round messaging.
- *Data:* includes "simulated traffic junctions".
- *Relation:* attention-as-communication-routing, the nearest pre-GAT analogue of NashGAT's edge attention.

**[15] leonardos2022mpg.** S. Leonardos, W. Overman, I. Panageas, G. Piliouras. "Global Convergence of Multi-Agent Policy Gradient in Markov Potential Games." *ICLR 2022* (poster page iclr.cc/virtual/2022/poster/7008). PR. Scopus: requires verification.
- *Math contribution:* independent (stochastic) policy gradient converges to Nash policies at rates polynomial in the approximation error. Uses gradient-dominance arguments.
- *Relation:* theoretical anchor. If TSC rewards admit a potential structure, independent PG converges to NE. This motivates analysing NashGAT through the potential-game lens.

**[16] kearns2001graphical.** M. Kearns, M. L. Littman, S. Singh. "Graphical Models for Game Theory." *UAI 2001* (arXiv:1301.2281; arXiv comment: "Appears in Proceedings of ... UAI2001"). DOI 10.48550/arXiv.1301.2281. PR. Scopus: requires verification.
- *Math contribution:* payoffs depend only on graph neighbours. Gives a polynomial-time NE algorithm on trees via local message passing.
- *Relation:* the formal basis of the "graphical game" structure that NashGAT's GAT neighbourhoods instantiate.

**[17] yang2018meanfield.** Y. Yang, R. Luo, M. Li, M. Zhou, W. Zhang, J. Wang. "Mean Field Multi-Agent Reinforcement Learning." *ICML 2018*, PMLR 80:5571-5580. PR. Scopus: requires verification.
- *Method:* each agent interacts with the mean action of its neighbours. The paper analyses convergence to NE.
- *Data:* Gaussian squeeze, Ising model, battle game.
- *Relation:* a scalable Nash-aware alternative to attention aggregation (uniform versus learned weights).

**[18] hu2003nashq.** J. Hu, M. P. Wellman. "Nash Q-Learning for General-Sum Stochastic Games." *JMLR* 4:1039-1069, 2003. https://www.jmlr.org/papers/v4/hu03a.html. PR. Scopus: requires verification.
- *Method:* Q-learning with a stage-game NE backup.
- *Relation:* the classical Nash-aware MARL baseline. It does not scale to many agents.

**[19] daskalakis2009complexity.** C. Daskalakis, P. W. Goldberg, C. H. Papadimitriou. "The Complexity of Computing a Nash Equilibrium." *SIAM J. Comput.* 39(1):195-259, 2009. DOI 10.1137/070699652. PR. Scopus: venue typically indexed (requires verification).
- *Math contribution:* computing NE is PPAD-complete.
- *Relation:* justifies using approximate NE and exploitability penalties instead of exact NE.

**[20] lockhart2019exploitability.** E. Lockhart et al. "Computing Approximate Equilibria in Sequential Adversarial Games by Exploitability Descent." *IJCAI 2019*, pp. 464-470. DOI 10.24963/ijcai.2019/66. PR. Scopus: venue typically indexed (requires verification).
- *Math contribution:* direct policy optimisation against worst-case opponents. Exploitability converges to zero in two-player zero-sum games, for current (not average) policies.
- *Limitation stated:* scope is two-player zero-sum extensive-form games.
- *Relation:* the closest algorithmic precedent for "exploitability as a training objective". NashGAT would extend it to n-player general-sum graphical games, where these guarantees do not carry over.

**[21] perolat2022stratego.** J. Perolat et al. "Mastering the game of Stratego with model-free multiagent reinforcement learning." *Science* 378(6623):990-996, 2022. DOI 10.1126/science.add4679. PR. Scopus: venue typically indexed (requires verification).
- *Method:* DeepNash, a game-theoretic, model-free deep RL method trained by self-play "without search" (abstract). The underlying regularised Nash dynamics are not extracted here; read the paper before naming them.
- *Results:* human-expert level; beat existing Stratego AIs and reached a year-to-date (2022) and all-time top-three ranking (abstract, truncated in metadata).
- *Relation:* the leading evidence that regularised Nash-seeking deep RL scales. It is two-player zero-sum, not graphical or general-sum.

**[22] heinrich2016nfsp.** J. Heinrich, D. Silver. "Deep Reinforcement Learning from Self-Play in Imperfect-Information Games." arXiv:1603.01121, 2016. **Preprint.**
- *Relation:* NFSP. A deep fictitious-play baseline for approximating NE.

**[23] zhou2023networkedmpg.** Z. Zhou, Z. Chen, Y. Lin, A. Wierman. "Convergence Rates for Localized Actor-Critic in Networked Markov Potential Games." arXiv:2303.04865, 2023. **Preprint** (no peer-reviewed version verified).
- *Method:* localized actor-critic with function approximation. Each agent uses only neighbourhood information.
- *Math contribution:* an Õ(ε^-4) sample complexity in averaged Nash regret, "the first finite-sample bound for multi-agent competitive games that does not depend on the number of agents" (abstract).
- *Relation:* **highly relevant theory.** This is the formal counterpart of NashGAT's "local neighbourhood actor-critic + Nash regret". NashGAT should position itself as the deep, attention-based, empirical counterpart.

**[24] park2023networkedzerosum.** C. Park, K. Zhang, A. Ozdaglar. "Multi-Player Zero-Sum Markov Games with Networked Separable Interactions." *NeurIPS 36*, pp. 37354-37369, 2023. DOI 10.52202/075280-1624. PR. Scopus: requires verification.
- *Math contribution:* in this model, Markov CCE collapses to Markov NE. Approximate stationary CCE is PPAD-hard unless the network is a star. The paper gives fictitious-play convergence for star networks and finite-iteration guarantees for non-stationary NE.
- *Relation:* sets the hardness limits for equilibrium learning on networks. NashGAT should not claim exact NE convergence on general graphs.

**[25] moghaddam2025nashseeking.** A. Ramezani Moghaddam, H. Kebriaei. "Multiagent Reinforcement Learning for Nash Equilibrium Seeking in General-Sum Markov Games." *IEEE TSMC: Systems* 55(1):221-227, 2025. DOI 10.1109/TSMC.2024.3462762. PR. Scopus: venue typically indexed (requires verification).
- *Method:* actor-critic NE seeking under incomplete information.
- *Math contribution:* with linear function approximators, policies converge to an approximation of a first-order NE point.
- *Data:* Cloud-RAN case study.
- *Relation:* an equilibrium-convergence result with function approximation, but linear. NashGAT uses non-linear GAT, so this guarantee would not transfer directly.

### 2.3 Traffic signal control: simulator and classic baselines

**[26] wei2019colight.** H. Wei et al. "CoLight: Learning Network-level Cooperation for Traffic Signal Control." *CIKM 2019*, pp. 1913-1922. DOI 10.1145/3357384.3357902. PR. Scopus: venue typically indexed (requires verification).
- *Method:* graph attention networks to learn communication between intersections. The abstract says: "we are the first to use graph attentional networks in the setting of reinforcement learning for traffic signal control".
- *Data:* large-scale road networks with hundreds of signals (Jinan/Hangzhou per the full paper; not confirmed from the abstract).
- *Results:* "superior performance against the state-of-the-art methods" (abstract).
- *Relation:* **the primary baseline.** NashGAT ≈ CoLight-style GAT + MAPPO + Nash regulariser + communication budget.

**[27] zhang2019cityflow.** H. Zhang et al. "CityFlow: A Multi-Agent Reinforcement Learning Environment for Large Scale City Traffic Scenario." *WWW '19*, pp. 3620-3624. DOI 10.1145/3308558.3314139. PR. Scopus: venue typically indexed (requires verification).
- *Results:* "more than twenty times faster than SUMO" (abstract).
- *Relation:* the benchmark simulator.

**[28] wei2019presslight.** H. Wei et al. "PressLight: Learning Max Pressure Control to Coordinate Traffic Signals in Arterial Network." *KDD 2019*, pp. 1290-1298. DOI 10.1145/3292500.3330949. PR. Scopus: venue typically indexed (requires verification).
- *Math contribution:* reward based on max-pressure theory, which "can be proved to be maximizing the throughput" (abstract).
- *Relation:* source of the pressure-based reward and state design, and a baseline.

**[29] chen2020mplight.** C. Chen et al. "Toward A Thousand Lights: Decentralized Deep Reinforcement Learning for Large-Scale Traffic Signal Control." *AAAI* 34(04):3414-3421, 2020. DOI 10.1609/aaai.v34i04.5744. PR. Scopus: venue typically indexed (requires verification).
- *Data:* the first test on networks of more than 1000 lights (abstract claim).
- *Relation:* MPLight baseline, a decentralised parameter-sharing scalability reference.

**[30] chu2020marltsc.** T. Chu, J. Wang, L. Codecà, Z. Li. "Multi-Agent Deep Reinforcement Learning for Large-Scale Traffic Signal Control." *IEEE T-ITS* 21(3):1086-1095, 2020. DOI 10.1109/TITS.2019.2901791. PR. Scopus: venue typically indexed (requires verification).
- *Method:* MA2C, decentralised multi-agent A2C. Two stabilisation methods improve each local agent's observability and reduce its learning difficulty (abstract). The exact mechanisms are not extracted here.
- *Data:* synthetic grid and Monaco (SUMO).
- *Limitation stated:* partial observability "due to limited communication among agents".
- *Relation:* the communication-limited decentralised actor-critic baseline.

**[31] wei2021tscsurvey.** H. Wei, G. Zheng, V. Gayah, Z. Li. "Recent Advances in Reinforcement Learning for Traffic Signal Control." *ACM SIGKDD Explorations* 22(2):12-18, 2021. DOI 10.1145/3447556.3447565. PR. Scopus: requires verification.
- *Relation:* survey that frames the evaluation settings.

### 2.4 Recent graph-MARL TSC (2023-2026)

**[32] shang2025magsac.** J. Shang et al. "Graph-Based Cooperation Multiagent Reinforcement Learning for Intelligent Traffic Signal Control." *IEEE IoT-J* 12(10):14362-14374, 2025. DOI 10.1109/JIOT.2025.3525640. PR. Scopus: venue typically indexed (requires verification).
- *Method:* MAGSAC, graph and attention encoders with multi-agent SAC under CTDE.
- *Data:* CityFlow, synthetic grids and real networks.
- *Results:* outperforms other TSC methods on queue length and waiting time (abstract).
- *Limitation stated (of prior work):* deterministic Q-learning strategies do not scale.
- *Relation:* the most similar recent TSC architecture (GAT + actor-critic + CTDE + CityFlow). It lacks the Nash and communication-budget components.

**[33] zhai2025hgatmarl.** Z. Zhai, R. Hao, B. Cui, S. Wang. "HGAT and Multi-Agent RL-Based Method for Multi-Intersection Traffic Signal Control." *IEEE T-ITS* 26(5):6848-6864, 2025. DOI 10.1109/TITS.2025.3526223. PR. Scopus: venue typically indexed (requires verification).
- *Method:* heterogeneous graph (vehicles and intersections) with attention. Agents share global states and rewards.
- *Data:* real-world traffic datasets.
- *Results:* "significant advantages in reducing vehicle travel time" (abstract).
- *Relation:* heterogeneous-GAT baseline. Sharing the global state conflicts with communication-constrained execution.

**[34] wang2025hypergraphtsc.** K. Wang, Z. Shen, Z. Lei, X. Liu, T. Zhang. "Toward Multi-Agent Reinforcement Learning Based Traffic Signal Control Through Spatio-Temporal Hypergraphs." *IEEE TMC* 24(9):8258-8271, 2025. DOI 10.1109/TMC.2025.3556243. PR. Scopus: venue typically indexed (requires verification).
- *Method:* MA-SAC with a hypergraph and spatio-temporal graph critic, plus edge-server collection.
- *Results:* lower average travel time and high throughput (abstract).
- *Relation:* models higher-order dynamic interactions. Its critic-side graph mirrors NashGAT's centralised critic.

**[35] yang2025gatddpg.** G. Yang, X. Wen, F. Chen. "Multi-Agent Deep Reinforcement Learning with Graph Attention Network for Traffic Signal Control in Multiple-Intersection Urban Areas." *Transp. Res. Rec.* 2679(4):880-898, 2025. DOI 10.1177/03611981241297979. PR. Scopus: venue typically indexed (requires verification).
- *Method:* GAT-DDPG with restart-random-walk attention.
- *Data:* **Hangzhou and Jinan**, New York, and two synthetic networks.
- *Results:* "reduces average vehicle travel time significantly" with the best convergence speed (abstract).
- *Limitation stated:* future work will add more road-environment factors.
- *Relation:* uses the same Jinan and Hangzhou benchmarks, so it is a direct comparison candidate.

**[36] yang2025storeforward.** K. Yang et al. "Store-and-forward with graph attention: Enhanced multi-agent reinforcement learning for emergency-responsive traffic signal control." *Eng. Appl. AI* 159:111602, 2025. DOI 10.1016/j.engappai.2025.111602. PR. Scopus: venue typically indexed (requires verification).
- *Abstract:* not available. Method, results and limitations are **not extracted** beyond the title.

**[37] yang2026heterodist.** S. Yang, Z. Zeng. "Heterogeneous graph distributional reinforcement learning for out-of-distribution traffic signal control." *Expert Syst. Appl.* 325:132707, 2026. DOI 10.1016/j.eswa.2026.132707. PR. Scopus: venue typically indexed (requires verification).
- *Abstract:* not available. **Not extracted** beyond the title.
- *Relation (from title):* robustness to distribution shift, relevant to a robustness evaluation.

**[38] zhang2026sanis.** Y. Zhang et al. "Distributed multi-agent reinforcement learning with neighborhood-aware spatio-temporal coordination for traffic network signal control." *Scientific Reports*, 2026. DOI 10.1038/s41598-026-65802-z. PR. Scopus: venue typically indexed (requires verification).
- *Method:* SANIS-MARL. GATv2 with real-time attention over neighbours, multi-head temporal attention with LSTM, and neighbourhood information sharing.
- *Results:* outperforms conventional and SOTA controllers on queue length, waiting time, travel time and emissions (abstract).
- *Limitation stated (of prior work):* static spatial assumptions and dependence on centralised global information.
- *Relation:* the closest recent "dynamic GAT, decentralised TSC" design. It has no equilibrium term.

**[39] shen2023nashstackelberg.** H. Shen, H. Zhao, Z. Zhang, X. Yang, Y. Song, X. Liu. "Network-wide traffic signal control based on MARL with hierarchical Nash-Stackelberg game model." *IEEE Access* 11:145085-145100 (2023), DOI 10.1109/ACCESS.2023.3345448. Abstract (OpenAlex): important intersections of two sub-areas play the upper-layer game, secondary intersections the lower layer; two RL algorithms (NSHG-QL, NSHG-DQN); compared with basic game-model solvers, lower travel time and time loss. No exploitability measurement is mentioned in the abstract. Replaces the former reference [39] (Ji et al., Applied Soft Computing vol. 204) at the authors' request (revision, 2026-12-02).
- *Abstract:* not available. **Not extracted** beyond the title.
- *Relation:* a game-theoretic (leader-follower) TSC precedent, and an important novelty-check item.

**[40] zhang2023nashdqn.** Y. Zhang, S. Wang, X. Ma, W. Yue, R. Jiang. "Large-Scale Traffic Signal Control by a Nash Deep Q-network Approach." *IEEE ITSC 2023*, pp. 4584-4591. DOI 10.1109/ITSC57777.2023.10422534. PR. Scopus: venue typically indexed (requires verification).
- *Method:* OPNDQN. Fictitious play at each iteration finds the NE among neighbouring intersections, and neighbours share actions.
- *Data:* SUMO.
- *Results:* "dominant superiority" over several MARL approaches on queue length, reward and waiting time (abstract).
- *Relation:* **a close prior work.** It already does neighbourhood-NE for TSC with deep RL, but uses value-based DQN, fixed neighbourhoods, no attention, and no exploitability regulariser.

**[41] yan2024dcnpg.** L. Yan, J. Wang. "Deep Reinforcement Learning for Ecological and Distributed Urban Traffic Signal Control with Multi-Agent Equilibrium Decision Making." *Electronics* 13(10):1910, 2024. DOI 10.3390/electronics13101910. PR. Scopus: venue typically indexed (requires verification).
- *Method:* DCNPG-TSC and MADNPG, a regional mixed-strategy NE combined with MADDPG and an eco-mobility reward.
- *Results:* outperforms SOTA MARL TSC on "almost all performance metrics" (abstract).
- *Relation:* **a close prior work.** It already does Nash policy gradient for TSC with neighbour aggregation, but without GAT, exploitability measurement, or a communication budget.

### 2.5 Communication-aware and dynamic-graph MARL

**[42] zhang2025tgcnet.** Z. Zhang, B. He, B. Cheng, G. Li. "Bridging Training and Execution via Dynamic Directed Graph-Based Communication in Cooperative Multi-Agent Systems." *AAAI* 39(22):23395-23403, 2025. DOI 10.1609/aaai.v39i22.34507. PR. Scopus: venue typically indexed (requires verification).
- *Method:* TGCNet learns a dynamic directed communication graph, uses graph coarsening to approximate the global state in training, and a Transformer decoder at execution.
- *Results:* SOTA on cooperative benchmarks (abstract).
- *Relation:* a learned dynamic topology for communication, which is the strongest comm-graph comparator.

**[43] zhang2026commprotocols.** X. Zhang, J. Yu, Z. Zhong. "Learning Efficient Communication Protocols for Multi-Agent Reinforcement Learning." *IEEE TMLCN* 4:1335-1352, 2026. DOI 10.1109/TMLCN.2026.3719222. PR. Scopus: requires verification.
- *Method:* three Communication Efficiency Metrics (IEI, SEI, TEI). IEI and SEI are used as loss terms, and TEI measures the trade-off between communication volume and performance.
- *Relation:* provides metrics NashGAT can reuse to report communication cost.

**[44] mcclusky2024dyngraphcomm.** B. McClusky. "Dynamic Graph Communication for Decentralised Multi-Agent Reinforcement Learning." arXiv:2501.00165. **Preprint.**
- *Method:* a GAT layer in recurrent message passing with multi-round targeting.
- *Results:* "9.5 percent increase in average rewards and a 6.4 percent reduction in communication overhead" (abstract).
- *Relation:* the GAT + communication-reduction precedent, in packet routing.

### 2.6 Novelty-check matches (graph attention combined with a Nash or game-theoretic objective)

**[45] alqudah2026nashhgt.** R. Al-Qudah, A. Al Tawil, M. AlMuhajiri, L. Almazaydeh, C. Y. Suen. "Nash-regularized heterogeneous graph transformer networks for strategic task offloading in 6G edge computing." *Int. J. Data & Network Science* 10(1):415-432, 2026. DOI 10.5267/j.ijdns.2025.9.009. PR. Scopus: requires verification (venue indexing status uncertain). Quartile: requires verification.
- *Method:* HGT-DQN-NEI, a heterogeneous graph transformer with a deep transformer Q-network and a "distributed Nash equilibrium mechanism ... with provable convergence guarantees".
- *Results:* "23.4% reduction in task completion latency, 31.7% improvement in energy efficiency"; scales to more than 1000 agents (abstract).
- *Relation:* **the closest naming and conceptual match** ("Nash-regularized" + graph attention/transformer + MARL). It is value-based, in a different domain, and published in a lower-profile venue.

**[46] fei2026gatgame.** Q. Fei, W. Zhang, J. Liu. "Graph attention-based distributed game-theoretic framework for elastic collaborative predictive maintenance in communication-constrained production line clusters." *Engineering Research Express* 8(9):095244, 2026. DOI 10.1088/2631-8695/ae67d6. PR. Scopus: venue typically indexed (requires verification).
- *Method:* MADDPG variant with GAT-based feature compression under dynamic attention.
- *Math contribution:* a claimed "communication-constrained Nash approximation theory". Local opponent prediction converges to an ε-Nash equilibrium with error O(δ), where δ is the information loss. The paper also claims GAT compression preserves sufficient statistics.
- *Data:* real manufacturing datasets.
- *Relation:* **the closest match to the full NashGAT hypothesis** (GAT + communication constraint + ε-Nash bound). It is in a different domain and lists no exploitability regulariser in the abstract.

**[47] li2026evpricing.** Y. Li, Q. Xing, S. Lv, Z. Li. "Mixed Competitive-Cooperative Pricing for EV Charging Stations: A Multi-Agent Reinforcement Learning Approach With Heterogeneous Hierarchical Attention." *IEEE T-SG* 17(5):4398-4411, 2026. DOI 10.1109/TSG.2026.3669058. PR. Scopus: venue typically indexed (requires verification).
- *Method:* the problem is formulated as a general-sum Markov game. A hierarchical-graph attention MARL algorithm is "designed to approximate the Nash equilibrium".
- *Data:* coupled power and transportation network, Xi'an.
- *Relation:* attention-graph MARL that approximates NE in a mixed-motive transport-related setting.

**[48] cheng2026sgasac.** X. Cheng et al. "SGA-SAC: Fusing Bayesian Stackelberg games to DRL with graph attention for explainable task offloading in vehicular edge computing." *Information Fusion* 136:104506, 2026. DOI 10.1016/j.inffus.2026.104506. PR. Scopus: venue typically indexed (requires verification).
- *Abstract:* not available. **Not extracted** beyond the title (Stackelberg + graph attention + SAC).

**[49] samanta2026gatmappoeig.** S. Samanta. "GAT-MAPPO-EIG: A Graph Attention Multi-Agent Reinforcement Learning Framework for Escape Interdiction Games on Dynamic Transportation Networks." Research Square, 2026. DOI 10.21203/rs.3.rs-10945491/v1. **Preprint, not peer-reviewed.**
- *Abstract:* not available. **Not extracted.**
- *Relation (from title):* exactly the GAT + MAPPO + game + dynamic transport-network combination. Whether it uses equilibrium or exploitability objectives cannot be confirmed without reading the full text.

---

## 3. Critical synthesis

1. **Graph attention for TSC is mature.** CoLight [26] introduced GAT for TSC in 2019. In 2025-2026 a steady stream of variants appeared: heterogeneous GAT [33], GATv2 with temporal attention [38], hypergraphs [34], GAT-DDPG on the same Jinan and Hangzhou data [35], and graph + attention SAC on CityFlow [32]. A dynamic-GAT encoder on CityFlow is therefore *not* novel by itself. NashGAT's architectural contribution must be framed as an enabler, not the headline.

2. **Actor-critic CTDE is the default.** MAPPO [7] is a well-justified backbone. Several TSC papers already use SAC or DDPG with graph encoders [32, 34, 35]. A MAPPO + GAT baseline without the Nash term is the necessary ablation.

3. **Nash-aware TSC exists but is shallow.** OPNDQN [40] computes a neighbourhood NE by fictitious play inside DQN. DCNPG/MADNPG [41] uses a regional mixed-strategy NE inside MADDPG. Stackelberg prioritisation [39] uses a leader-follower structure. None of these (from abstracts) measures **exploitability**, uses learned attention-based neighbourhoods, or enforces a communication budget. This is the most defensible gap for NashGAT on TSC.

4. **Exploitability as an objective is established only in two-player zero-sum games.** Exploitability descent [20], DeepNash [21], PSRO [11] and NFSP [22] all target two-player zero-sum games. For n-player general-sum games, computing NE is PPAD-hard [19], and even networked zero-sum stationary CCE is PPAD-hard off star graphs [24]. NashGAT must therefore present its regulariser as an *approximate* (e.g. local, neighbourhood best-response) exploitability estimate. It should not claim convergence to NE in general.

5. **Theory that best matches NashGAT.** Networked Markov potential games with localized actor-critic [23] give agent-count-independent Nash-regret bounds using only neighbourhood information. Markov potential game PG convergence [15], graphical games [16], and stochastic graphical-game actor-critic [5] complete the picture. Linear function approximation results exist [25], but nothing found covers GAT-parameterised policies. A modest, honest theoretical contribution could be: a bound on local exploitability in a networked game, where the GAT attention restricts the neighbourhood and the bound is stated with explicit approximation-error terms.

6. **Communication-constrained execution.** Gating (IC3Net [13]), targeting (TarMAC [14]), dynamic directed graphs (TGCNet [42]), GNN under restricted communication (GS-MARL [3]), and explicit efficiency metrics [43] give ready-made baselines and metrics. Few of them (IC3Net is an exception) study mixed-motive settings.

7. **Dynamic graph learning.** DDFG [1] (TPAMI) and LLM-GNCF [6] learn the coordination structure for cooperative value factorisation. DGN [12] uses attention-based relation kernels. None ties the learned structure to equilibrium quality.

8. **Gaps in my evidence.** Five abstracts were unavailable ([4], [36], [37], [39], [48]), and the GAT-MAPPO-EIG preprint [49] could not be inspected. These must be read before the novelty claim is finalised. In particular, [39] and [49] could pre-empt parts of the claim.

---

## 4. Novelty check: graph-attention MARL combined with Nash or exploitability regularisation

**Searches run (2026-10-19):**
- OpenAlex full-text and abstract search: "nash graph attention reinforcement", "nash graph neural multi-agent", "equilibrium graph attention multi-agent", "exploitability graph multi-agent", "potential game traffic signal reinforcement", "nash multi-agent actor-critic graph".
- OpenAlex relevance search (from 2023): "Nash equilibrium traffic signal control multi-agent reinforcement learning", "networked Markov games Nash equilibrium graph", "general-sum Markov games function approximation Nash equilibrium", "graph neural network Nash equilibrium approximation", "exploitability regularization multi-agent policy optimization", "dynamic graph attention multi-agent communication decentralized execution".
- OpenAlex relevance search (from 2025-01-01, articles): GNN, GAT and communication MARL TSC queries.

**Closest prior works, ranked by overlap with the NashGAT hypothesis:**

| Rank | Work | What it already does | What it does not do (per abstract) |
|------|------|----------------------|------------------------------------|
| 1 | fei2026gatgame [46] | GAT feature compression under bandwidth limits; MADDPG; claimed ε-Nash bound O(δ) under communication constraints | Not TSC; no exploitability *regulariser* mentioned; venue is lower-profile; theory not independently checked |
| 2 | alqudah2026nashhgt [45] | "Nash-regularized" heterogeneous graph transformer + DQN, distributed NE mechanism, >1000 agents | Value-based; 6G offloading, not TSC; no communication-constrained execution; venue is lower-profile |
| 3 | samanta2026gatmappoeig [49] (preprint) | GAT + MAPPO for a game on dynamic transportation networks | Content not verified (no abstract); interdiction game, not TSC |
| 4 | zhang2023nashdqn [40] | Neighbourhood NE via fictitious play in deep RL for TSC | DQN; no attention; no exploitability metric or penalty; SUMO not CityFlow |
| 5 | yan2024dcnpg [41] | Regional mixed-strategy NE in MADDPG for TSC with neighbour aggregation | No GAT; no exploitability; no communication budget |
| 6 | li2026evpricing [47] | Hierarchical attention MARL approximating NE of a general-sum Markov game | Not TSC; no exploitability regulariser stated |
| 7 | shen2023nashstackelberg [39] | Hierarchical Nash-Stackelberg game with MARL for network-wide TSC | Abstract available; Stackelberg leaders are important intersections; no exploitability measurement |
| 8 | zhou2023networkedmpg [23] (preprint) | Localized actor-critic with Nash-regret guarantees in networked games | Theory only; no attention; no TSC |
| 9 | lockhart2019exploitability [20] / perolat2022stratego [21] | Exploitability or regularised Nash dynamics as a training objective | Two-player zero-sum; no graph |

**Honest assessment:**
- No verified work was found that combines **all** of the following on **CityFlow TSC**: (a) dynamic GAT, (b) MAPPO-style actor-critic, (c) an explicit exploitability or NashConv regulariser in the loss, and (d) a communication-budgeted decentralised execution.
- However, each pair of these components has precedent, and two 2026 papers ([45], [46]) already pair graph attention with Nash regularisation or ε-Nash guarantees in other domains.
- The novelty claim should therefore be narrow and specific. A defensible version: "first exploitability-regularised graph-attention actor-critic for TSC, with communication-budgeted execution and empirical local-exploitability measurement on CityFlow Jinan and Hangzhou". It must cite [40], [41], [45], [46], [49] explicitly as closest work.
- **Recommended next step:** read the full texts of [39], [45], [46] and [49], and run a Scopus or Google Scholar search, before any claim of "first".

---

## 5. Verification log

All checks ran on 2026-10-19. "CR" = Crossref REST API `api.crossref.org/works/<DOI>`. "OA" = OpenAlex `api.openalex.org/works/doi:<DOI>`. "DC" = DataCite `api.datacite.org/dois/<DOI>`. "S2" = Semantic Scholar Graph API (used only to obtain abstracts). "Web" = official page fetched or found via web search.

| # | Key | DOI / URL | Verified by | Abstract source |
|---|-----|-----------|-------------|-----------------|
| 1 | shi2026ddfg | 10.1109/TPAMI.2025.3634378 | CR + OA (W4416366467) | OA, S2 |
| 2 | peng2026gde | 10.1016/j.neunet.2025.108437 | CR + OA (W4417305198) | S2 |
| 3 | gou2026gsmarl | 10.1016/j.neunet.2026.108693 | CR + OA (W7128066690) | S2 |
| 4 | liu2025distributednash | 10.1016/j.automatica.2025.112342 | CR + OA (W4410418157) | none available (S2 null; publisher 403) |
| 5 | zhang2025graphicalgames | 10.1109/TCSI.2025.3548900 | CR + OA (W4408399536) | S2 |
| 6 | kuang2026llmgncf | 10.1007/s40747-026-02356-7 | CR + OA (W7163892192) | CR |
| 7 | yu2022mappo | 10.52202/068431-1787 | CR + OA (W7133226216) + DC arXiv:2103.01955 | OA |
| 8 | schulman2017ppo | 10.48550/arXiv.1707.06347 | DC | - |
| 9 | velickovic2018gat | openreview rJXMpikCZ | DC arXiv:1710.10903 + OA (W2766453196) + Web (ICLR 2018 via Cambridge repository and mlanthology listing; OpenReview page blocked by bot check) | OA |
| 10 | lowe2017maddpg | proceedings.neurips.cc (2017) | DC arXiv:1706.02275 + Web (NeurIPS proceedings page, curl) | OA |
| 11 | lanctot2017psro | proceedings.neurips.cc (2017) | DC arXiv:1711.00832 + Web (NeurIPS proceedings page, curl) | OA |
| 12 | jiang2020dgn | openreview HkxdQkSYDB | DC arXiv:1810.09202 + OA + Web (iclr.cc/virtual/2020/poster/1548) | Web (ICLR page) |
| 13 | singh2019ic3net | iclr.cc/virtual/2019/poster/770 | DC arXiv:1812.09755 + OA (W2906394285) + Web search | Web |
| 14 | das2019tarmac | PMLR v97 das19a | Web (proceedings.mlr.press citation meta) + DC | OA |
| 15 | leonardos2022mpg | iclr.cc/virtual/2022/poster/7008 | DC arXiv:2106.01969 + Web (ICLR poster page) | Web |
| 16 | kearns2001graphical | 10.48550/arXiv.1301.2281 | DC + arXiv API comment (UAI 2001) + OA (W2160135758) | OA |
| 17 | yang2018meanfield | PMLR v80 yang18d | Web (proceedings.mlr.press citation meta) + DC | OA |
| 18 | hu2003nashq | jmlr.org/papers/v4/hu03a | Web (JMLR citation meta) + OA (W2120846115; note: OpenAlex wrongly lists C. Boutilier as an author, so the JMLR page was used) | - |
| 19 | daskalakis2009complexity | 10.1137/070699652 | CR | CR |
| 20 | lockhart2019exploitability | 10.24963/ijcai.2019/66 | CR | CR |
| 21 | perolat2022stratego | 10.1126/science.add4679 | CR | CR |
| 22 | heinrich2016nfsp | 10.48550/arXiv.1603.01121 | DC | - |
| 23 | zhou2023networkedmpg | 10.48550/arXiv.2303.04865 | OA (W4323921909) + arXiv API | OA |
| 24 | park2023networkedzerosum | 10.52202/075280-1624 | CR + OA (W7133200960) | OA |
| 25 | moghaddam2025nashseeking | 10.1109/TSMC.2024.3462762 | CR + OA (W4403094994) | OA |
| 26 | wei2019colight | 10.1145/3357384.3357902 | CR + OA (W2983178256) + DC arXiv:1905.05717 (full title) | OA |
| 27 | zhang2019cityflow | 10.1145/3308558.3314139 | CR + OA (W2945991855) | OA |
| 28 | wei2019presslight | 10.1145/3292500.3330949 | CR + OA (W2964749398) + Web (pure.psu.edu, full title) | OA |
| 29 | chen2020mplight | 10.1609/aaai.v34i04.5744 | CR | CR |
| 30 | chu2020marltsc | 10.1109/TITS.2019.2901791 | CR + OA (W2915117209) | OA |
| 31 | wei2021tscsurvey | 10.1145/3447556.3447565 | CR | CR |
| 32 | shang2025magsac | 10.1109/JIOT.2025.3525640 | CR + OA (W4406028115) | OA |
| 33 | zhai2025hgatmarl | 10.1109/TITS.2025.3526223 | CR + OA (W4406457539) | OA |
| 34 | wang2025hypergraphtsc | 10.1109/TMC.2025.3556243 | CR + OA (W4409014172) | OA |
| 35 | yang2025gatddpg | 10.1177/03611981241297979 | CR + OA (W4407058066) | OA |
| 36 | yang2025storeforward | 10.1016/j.engappai.2025.111602 | CR + OA (W4412102495) | none available |
| 37 | yang2026heterodist | 10.1016/j.eswa.2026.132707 | CR + OA (W7160396645) | none available |
| 38 | zhang2026sanis | 10.1038/s41598-026-65802-z | CR + OA (W7202366197) | OA |
| 39 | shen2023nashstackelberg | 10.1109/ACCESS.2023.3345448 | CR + OA | abstract (OpenAlex) |
| 40 | zhang2023nashdqn | 10.1109/ITSC57777.2023.10422534 | CR + OA (W4391770468) | OA |
| 41 | yan2024dcnpg | 10.3390/electronics13101910 | CR + OA (W4396858723) | OA |
| 42 | zhang2025tgcnet | 10.1609/aaai.v39i22.34507 | CR + OA (W4409348008) | OA |
| 43 | zhang2026commprotocols | 10.1109/TMLCN.2026.3719222 | CR + OA (W4416236299) | OA |
| 44 | mcclusky2024dyngraphcomm | 10.48550/arXiv.2501.00165 | OA (W4406030907) | OA |
| 45 | alqudah2026nashhgt | 10.5267/j.ijdns.2025.9.009 | CR + OA (W7104177392) | OA |
| 46 | fei2026gatgame | 10.1088/2631-8695/ae67d6 | CR + OA (W7160310166) | OA |
| 47 | li2026evpricing | 10.1109/TSG.2026.3669058 | CR + OA (W7131873644) | OA |
| 48 | cheng2026sgasac | 10.1016/j.inffus.2026.104506 | CR + OA (W7163079619) | none available |
| 49 | samanta2026gatmappoeig | 10.21203/rs.3.rs-10945491/v1 | CR (posted-content) + OA (W7211970186) | none available |

**Failed or unresolved items:**
- None of the six supplied DOIs failed.
- No DOI exists for Nash Q-learning (JMLR 2003). It was verified via the JMLR page instead.
- OpenReview pages could not be fetched (bot challenge). ICLR venues were confirmed via iclr.cc pages, the Cambridge repository and mlanthology listings, so the OpenReview IDs for GAT and DGN rest on secondary sources.
- DBLP was rate-limited (HTTP 429) and was not used.
- Leonardos et al.: one web result listed an ICLR 2022 *workshop* version. The iclr.cc poster page (7008) appears to be the main conference, but its track is not explicitly labelled. Confirm before final submission.
- Not included because they could not be verified this session: DIAL/RIAL, CommNet, IntelliLight, and V-learning/general-sum function-approximation papers by Jin et al. Add them only after verification.
