# Mathematical Model: NashGAT-MARL

Status labels used here: **[Def]** definition, **[Prop]** a statement proved below under the stated assumptions, **[Hyp]** a research hypothesis that has not been validated, and **[Obs]** an observation confirmed numerically by a test or script in this repository.

---

## 1. Partially observable general-sum Markov game

**[Def 1] The game.** The game is the tuple
$$\mathcal{G}=\langle \mathcal{N},\mathcal{S},\{\mathcal{O}_i\},\{\mathcal{A}_i\},P,\{r_i\},Z,\rho,\gamma\rangle$$

* $\mathcal{N}=\{1,\dots,n\}$ is the set of agents, one per signalised intersection ($n=12$ for Jinan 3×4 and $n=16$ for Hangzhou 4×4).
* $s\in\mathcal{S}$ is the network state: every vehicle's position, road and route progress, every movement queue, every light phase and yellow timer, the communication gates $g_{t-1}$, and the time index $t$. Time is part of the state because demand is non-stationary and episodes are time-limited.
* $o_i=Z_i(s)\in\mathbb{R}^{32}$ is agent $i$'s local observation: queue counts on its 12 movements, counts of vehicles approaching each movement, and a one-hot encoding of its current phase. With observation noise, $Z_i$ is a Markov kernel rather than a function.
* $\mathcal{A}_i=\{1,\dots,8\}$ is the set of admissible light phases, as defined by the `lightphases` of the CityFlow roadnet (phase 0 serves only as yellow). For the NashGAT variant the action is extended to $\mathcal{A}_i\times\{0,1\}$, where the second component is the communication gate $g_i$.
* $P(s'\mid s,a)$ is the transition kernel. It is implemented by QueueSim (locally) or by CityFlow (in Colab). One decision lasts $\Delta=10$ s, and a 3 s yellow interval is inserted whenever the phase changes.
* $r_i(s,a)=-\tfrac{1}{20}\sum_{m\in\mathcal{M}_i}q_m(s')$ is the negative queue on agent $i$'s own movements, measured at the end of the interval.
* $\gamma=0.99$ is the discount factor per 10 s decision.

**Why the game is general-sum.** Agent $i$ can raise $r_i$ by discharging its queues into a downstream road whose storage is finite. Doing so moves vehicles into neighbour $j$'s queues and lowers $r_j$. The rewards therefore conflict: no single function $\Phi$ satisfies $r_i=\Phi$ for all $i$. We do **not** claim the game is a Markov potential game; we have not proved that it is or is not one.

**[Def 2] Communication graph.** $E_0$ is the directed road topology between signalised intersections (34 edges in Jinan, 48 in Hangzhou). The active graph is
$$G_t=(\mathcal{V},E_t),\qquad E_t=\{(j\!\to\! i)\in E_0:\ g_{j,t-1}=1\ \wedge\ \xi_{ji,t}=1\},$$
where $g_{j,t-1}$ is sender $j$'s gate decision and $\xi_{ji,t}\sim\mathrm{Bernoulli}(1-p_{\text{fail}})$ models a link failure. The edge features are $x_{ji}(t)=\big(\text{occupancy of road } j\!\to\!i,\ \text{queued vehicles at } i \text{ from } j/20\big)$.

**[Def 3] Information constraint and policy class.** Agent $i$ acts on
$$h_i(t)=\mathrm{GNN}_\phi\big(o_i(t),\{(o_j(t),x_{ji}(t)) : (j\!\to\!i)\in E_t\}\big).$$
This is a single round of message passing, so each agent receives only information from its 1-hop neighbours, and only from those that transmitted. $\Pi_i$ denotes the set of all stochastic maps $h_i\mapsto\Delta(\mathcal{A}_i)$ realisable with this information. Policies are memoryless (they have no recurrent state). All unilateral deviations below range over $\Pi_i$, and **not** over arbitrary history-dependent policies.

**[Def 4] Returns and joint policy.** For a joint policy $\pi=(\pi_1,\dots,\pi_n)$ with shared parameters $\theta$, agent $i$'s return is
$$J_i(\pi)=\mathbb{E}_{s_0\sim\rho,\ a_t\sim\pi}\Big[\sum_{t=0}^{T-1}\gamma^t r_i(s_t,a_t)\Big],\qquad T=360.$$
The social welfare is $W(\pi)=\tfrac1n\sum_i J_i(\pi)$.

## 2. Nash equilibrium and exploitability

**[Def 5] Nash equilibrium.** $\pi^\star$ is a Nash equilibrium **in the class** $\Pi=\times_i\Pi_i$ if, for every agent $i$ and every $\pi_i'\in\Pi_i$,
$$J_i(\pi_i',\pi_{-i}^\star)\le J_i(\pi^\star).$$
It is an $\varepsilon$-NE if each inequality holds up to $\varepsilon$.

**[Def 6] Exploitability (NashConv).**
$$\mathcal{E}(\pi)=\sum_{i=1}^n\Big[\max_{\pi_i'\in\Pi_i}J_i(\pi_i',\pi_{-i})-J_i(\pi)\Big]\ \ge 0.$$
$\mathcal{E}(\pi)=0$ if and only if $\pi$ is a Nash equilibrium in $\Pi$.

**Worked example (verified in `tests/test_games.py`).** Take the Prisoner's Dilemma with $T=5$, $R=3$, $P=1$, $S=0$. At $(C,C)$ each player earns 3. Defecting unilaterally earns 5, so $\mathcal{E}=2+2=4$. At $(D,D)$ the profile is the unique NE and $\mathcal{E}=0$. In Matching Pennies at $x=(0.8,0.2)$, $y=(0.5,0.5)$, player 1 is indifferent, so its gain is 0. Player 2's best response earns $0.6$ against the current payoff of 0, so $\mathcal{E}=0.6$.

**Computing $\mathcal{E}$ exactly.** Computing a Nash equilibrium is PPAD-complete even in two-player games (Daskalakis, Goldberg and Papadimitriou, SIAM J. Comput. 2009). Evaluating $\mathcal{E}$ requires solving a POMDP for every agent. On the traffic game we therefore report only

* $\widehat{\mathcal{E}}_{\text{BR}}$: an approximate best response for a sampled subset of agents, trained with PPO on $r_k$ while $\pi_{-k}$ is frozen. Each per-agent gain $\hat\delta_k=\hat J_k(\pi_k',\pi_{-k})-\hat J_k(\pi)$ is a noisy **lower** bound on that agent's exploitability term, because $\pi_k'$ is only approximately optimal.
* $\widehat G$: the critic-based gap defined below. Under the assumptions of Proposition 1 it is a surrogate for an **upper** bound.

## 3. The local exploitability gap

The individual action-value of agent $i$, with the other agents marginalised out under $\pi_{-i}$, is
$$Q_i^\pi(s,a_i)=\mathbb{E}\Big[\sum_{t\ge0}\gamma^t r_i(s_t,a_t)\ \Big|\ s_0=s,\ a_{i,0}=a_i,\ a_{-i,0}\sim\pi_{-i},\ a_{t>0}\sim\pi\Big].$$
From it define
$$V_i^\pi(s)=\textstyle\sum_{a}\pi_i(a\mid h_i(s))Q_i^\pi(s,a),\qquad A_i^\pi=Q_i^\pi-V_i^\pi,$$
$$\boxed{\ \mathrm{gap}_i^\pi(s)=\max_{a}Q_i^\pi(s,a)-\textstyle\sum_a\pi_i(a\mid h_i)Q_i^\pi(s,a)=\max_a A_i^\pi(s,a)\ \ge 0,\qquad G_i(\pi)=\mathbb{E}_{s\sim d^\pi}\big[\mathrm{gap}_i^\pi(s)\big]\ }$$
Here $d^\pi(s)=(1-\gamma)\sum_t\gamma^t\Pr^\pi(s_t=s)$ is the normalised discounted state-occupancy measure.

**[Prop 1] Gap upper-bounds exploitability.** Fix $\pi_{-i}$. Assume the other agents' policies are Markov in the (gate-augmented) state $s$; memoryless policies of $h_j(s)$ satisfy this. Define the concentrability coefficient
$$C_i(\pi)=\sup_{\pi_i'\in\Pi_i}\big\|d^{(\pi_i',\pi_{-i})}/d^{\pi}\big\|_\infty .$$
If $C_i(\pi)<\infty$, then
$$\max_{\pi_i'\in\Pi_i}J_i(\pi_i',\pi_{-i})-J_i(\pi)\ \le\ \frac{C_i(\pi)}{1-\gamma}\,G_i(\pi),\qquad\text{hence}\qquad \mathcal{E}(\pi)\le\frac{\max_iC_i(\pi)}{1-\gamma}\sum_iG_i(\pi).$$

*Proof.* With $\pi_{-i}$ fixed, agent $i$ faces a single-agent MDP on $s$, and every $\pi_i'\in\Pi_i$ is a (possibly observation-restricted) policy in that MDP. The performance-difference lemma (Kakade and Langford, 2002) gives
$$J_i(\pi_i',\pi_{-i})-J_i(\pi)=\tfrac{1}{1-\gamma}\mathbb{E}_{s\sim d^{\pi'}}\textstyle\sum_a\pi_i'(a\mid h_i)A_i^\pi(s,a).$$
Each inner sum is at most $\max_aA_i^\pi(s,a)$. That maximum is non-negative because $\sum_a\pi_iA_i^\pi=0$, so changing the measure costs at most the factor $C_i$. ∎

*What the proposition does and does not give.*
1. The bound is vacuous when $C_i=\infty$, which happens when $\pi$ never visits states that a deviation reaches. Entropy-regularised stochastic policies make $C_i$ finite but possibly large. We do not estimate $C_i$.
2. Under partial observability, $\mathrm{gap}_i$ is defined at the *state* level. A memoryless $\pi_i\in\Pi_i$ cannot be greedy in every state that shares the same $h_i$, so $G_i(\pi)$ can stay strictly positive even at a Nash equilibrium in $\Pi$. The surrogate is conservative.
3. There is no matching lower bound. A small $\widehat{\mathcal{E}}_{\text{BR}}$ together with a large $G$ is not a contradiction.

**[Prop 2] Error from critic approximation.** If $\|\hat Q_i-Q_i^\pi\|_\infty\le\varepsilon_Q$, then $|\widehat{\mathrm{gap}}_i(s)-\mathrm{gap}_i^\pi(s)|\le2\varepsilon_Q$ for every $s$.

*Proof.* Both $\max_a(\cdot)$ and $\sum_a\pi(a)(\cdot)$ are 1-Lipschitz in the sup-norm. ∎

Combining this with Prop 1:
$$\mathcal{E}(\pi)\le\tfrac{\max_iC_i}{1-\gamma}\big(\textstyle\sum_i\hat G_i+2n\varepsilon_Q+\epsilon_{\text{MC}}\big).$$
Here $\epsilon_{\text{MC}}$ is the Monte-Carlo error of averaging over $M$ visited states. If the states were i.i.d., Hoeffding's inequality would give $\epsilon_{\text{MC}}\le 2nQ_{\max}\sqrt{\ln(2/\delta)/2M}$ with $Q_{\max}=r_{\max}/(1-\gamma)$. Rollout states are correlated, so this rate is optimistic. In our implementation $\varepsilon_Q$ is neither known nor controlled; the critic is trained by regression on $\lambda$-returns.

**[Prop 3] Stateless games: equality.** In a one-shot polymatrix game ($T=1$, one state), $d^{\pi'}=d^\pi$, so $C_i=1$ and the Prop 1 factor $1/(1-\gamma)$ becomes 1 (no discounting is involved). Then $Q_i(a)=b_i[a]+\sum_{j}(A_{ij}x_j)[a]$ exactly, and
$$\mathcal{E}(x)=\textstyle\sum_iG_i(x).$$
**[Obs]** This identity is what `PolymatrixGame.nash_conv` computes. It is cross-checked against brute-force enumeration of pure equilibria in `tests/test_games.py`.

## 4. Candidate training objective and its limitations

**[Hyp] Training objective.** The objective proposed in the research brief is
$$\mathcal{L}(\theta)=-\sum_iJ_i(\pi_\theta)+\lambda\,\widehat{\mathcal{E}}(\pi_\theta)+\mu\,C_{\text{comm}}(\pi_\theta).$$
It is implemented as follows:
* **Welfare term.** We use the PPO clipped surrogate with GAE advantages of the team reward $\bar r=\tfrac1n\sum_ir_i-\mu\,\tfrac1n\sum_i c_i$. Here $c_i=g_i\cdot\mathrm{outdeg}(i)/\max_j\mathrm{outdeg}(j)$ is the cost of the messages agent $i$ chooses to send.
* **Exploitability term.** $\widehat{\mathcal{E}}$ is replaced by $\sum_i\hat G_i$, using a centralised critic $\hat Q_i(s,\cdot)$ of individual rewards. This critic is an MLP for Nash-MAPPO and a GATv2 graph critic for NashGAT. It is trained on TD($\lambda$) targets bootstrapped with $\hat V_i=\sum_a\pi_i\hat Q_i$, and it is **detached** in the actor loss. The term is divided by the batch standard deviation of the welfare advantages so that $\lambda$ is dimensionless relative to the normalised PPO term.
* **Communication term.** $C_{\text{comm}}$ is the expected number of messages, $\sum_ig_i\,\mathrm{outdeg}(i)$. It is non-differentiable in $\theta$ through the environment, so it enters as a reward penalty that is optimised by policy gradient through the Bernoulli gate.

**Non-differentiability.** $\mathcal{E}$ contains $\max_{\pi_i'}$ over a policy class and depends on $\theta$ through $d^\pi$ and $Q^\pi$. Its exact gradient is not available, and $\hat G$ is only a surrogate.

**[Prop 4] The semi-gradient of the gap is selfish policy improvement.** With $\hat Q_i$ held fixed,
$$\nabla_\theta\Big(\lambda\sum_i\mathbb{E}_{s}\big[\max_a\hat Q_i(s,a)-\textstyle\sum_a\pi_i(a\mid h_i)\hat Q_i(s,a)\big]\Big)=-\lambda\sum_i\mathbb{E}_s\textstyle\sum_a\nabla_\theta\pi_i(a\mid h_i)\,\hat Q_i(s,a).$$
This holds because $\max_a\hat Q_i$ does not depend on $\theta$. The right-hand side, with its sign flipped, is the policy gradient of $\sum_iJ_i$ in which each agent credits only **its own** reward. That is the gradient of independent learning, with the state distribution treated as fixed (a semi-gradient). Consequently:

> The detached-critic "Nash-aware" regulariser is, in expectation, **reward mixing**: it interpolates between welfare-maximising MAPPO ($\lambda=0$) and independent/selfish learning ($\lambda\to\infty$).

**[Obs]** `tests/test_games.py::test_semi_gradient_gap_equals_reward_mixing` confirms that the `welfare_gap` and `welfare_mix` learners on the networked PD produce identical iterates, to $10^{-10}$.

This is the most important theoretical finding of the project for the novelty question: mixing collective and individual rewards is a known idea, so C2 cannot be claimed as a new optimisation principle in this form (see RESEARCH_GAP.md). What the exploitability view still adds is:
1. a diagnostic quantity $\hat G$ whose meaning is fixed by Prop 1;
2. a principled direction for the mixing;
3. a separate, BR-based measurement of whether the mixing actually lowers exploitability.

**Alternatives.**
* **Full-gradient NashConv.** Differentiate $\mathrm{gap}_i$ through $Q_i$'s dependence on $\pi_{-i}$, so that the *other* agents also move to remove agent $i$'s incentive to deviate. This is exact in polymatrix games (`welfare_fullgap` in `nashgat/games/polymatrix.py`). In Markov games it requires a critic conditioned on the other agents' policies, $\hat Q_i(s,a_i;\pi_{-i})$, or differentiable models of opponents. It is not implemented for the traffic game.
* **Approximate best-response / PSRO-style outer loop.** Train BR oracles periodically and penalise the measured gains $\hat\delta_k$. This is unbiased but costly; one BR costs about 20 episodes per agent.
* **Regret minimisation.** Local no-regret dynamics (for example, hedge on per-state advantages) converge to coarse correlated equilibria, not to Nash equilibria. In networked games even stationary coarse correlated equilibria can be PPAD-hard to compute (Park et al., NeurIPS 2023).
* **Bilevel formulation.** $\max_\theta W(\pi_\theta)$ subject to $\mathcal{E}(\pi_\theta)\le\epsilon$, solved with a Lagrangian. Here $\lambda$ becomes a dual variable that grows while $\widehat{\mathcal{E}}_{\text{BR}}>\epsilon$. This is the most faithful version of the hypothesis and is listed as future work.

## 5. Encoder and attention

For agent $i$:
$$z_i=\mathrm{ReLU}(W_0o_i).$$
The GATv2 attention logit for edge $j\to i\in E_t\cup\{i\to i\}$ is
$$e_{ij}=\mathbf{a}^\top\mathrm{LeakyReLU}\big(W_sz_j+W_tz_i+W_ex_{ji}\big),\qquad \alpha_{ij}=\frac{\exp e_{ij}}{\sum_{k\in\mathcal{N}_t(i)\cup\{i\}}\exp e_{ik}} .$$
With $H=4$ heads concatenated, the encoder output is
$$h_i=\big[z_i\ \|\ z_i+\mathrm{ReLU}\big(\|_{k=1}^{H}\sum_j\alpha^{(k)}_{ij}W^{(k)}_sz_j\big)\big].$$
The actor is $\pi_\theta(a_i\mid h_i)=\mathrm{softmax}(f_\pi(h_i))$ and the gate is $\Pr(g_i=1)=\sigma(f_g(h_i))$.

The "strategic" content of C1 is limited to this: the attention depends on the measured traffic coupling $x_{ji}$, which is the physical channel through which $j$'s action affects $r_i$. We do **not** estimate a game-theoretic influence measure such as $\partial J_i/\partial\pi_j$. Section 4 of RESEARCH_GAP.md discusses this.

**Complexity.** One actor forward pass costs $O(|E_t|\,Hd+n\,d^2)$. With $d=64$, $|E_t|\le34$ and $n=12$, it takes well under a millisecond on CPU. The graph critic uses two layers over $E_0$. The central MLP critic of MAPPO has an input of size $n\cdot32+n+1$, so it grows linearly in $n$ and cannot transfer between networks of different sizes. Communication per step is $\sum_ig_i\,\mathrm{outdeg}(i)\le|E_0|$.

## 6. Numerical illustration of Prop 1

Consider a 2-state chain with $\gamma=0.9$ and current policy $\pi$, where $\mathrm{gap}=0.1$ in state 1 and $0.4$ in state 2, and $d^\pi=(0.8,0.2)$. Then $G=0.8\cdot0.1+0.2\cdot0.4=0.16$. Suppose the best deviation visits state 2 with probability $0.6$, so $C=\max(0.4/0.8,\ 0.6/0.2)=3$. The bound gives exploitability at most $3\cdot0.16/0.1=4.8$ in return units. The example shows that the bound can be loose by the factor $C/(1-\gamma)$. This is why we also report $\widehat{\mathcal{E}}_{\text{BR}}$.
