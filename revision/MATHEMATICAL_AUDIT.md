# Mathematical audit of Section 4 (2026-12-07)

Scope: every lemma, proposition, corollary, proof and counterexample of `manuscript.tex`, Section "Mathematical Analysis", plus the formulation (Section 2) and the objective (Section 3). For each item: hypotheses, validity of every step, notation, originality, added value, correspondence between theory, code and experiments. Nothing new was proved; no result was strengthened.

## Summary

| Item | Valid | Original? | Changes made |
|---|---|---|---|
| Exploitability (Eq. nashconv) | yes | standard definition | none |
| Lemma 1 (finite-horizon performance difference) | yes | known (Kakade & Langford 2002), finite-horizon form | citation added (the bib entry existed but was never cited) |
| Prop. 1 (gap bound) + coverage counterexample | yes | elementary consequence of Lemma 1; already labelled as not new | counterexample's transitions and zero rewards made explicit |
| Prop. 2 (additive TV bound) | yes | standard simulation-lemma argument, finite-horizon form | none |
| Corollary 1 (mixing dynamics) | yes | standard Dobrushin contraction | signed measure renamed ν (μ is the message-cost weight) |
| Prop. 3 (critic error) | yes | elementary | ε renamed ε_Q (ε, ε_k and the mixture weight collided) |
| Prop. 4 (stateless polymatrix) | yes | elementary, known | none |
| Partial-observability examples 1–2 | yes | illustrative constructions | none |
| Prop. 5 (detached gap = reward mixing) | yes, under stated idealisation | the paper's main analytical observation; the ingredients (policy-gradient theorem, Danskin) are standard | (a) idealisation stated; (b) λ' wording corrected; (d) own-copy component stated, scope of "no regulariser" claim narrowed; proof of (d) completed |

No error invalidating a result was found. Three wording issues were corrected (Prop. 5(a), (b), (d)); one known result was uncited.

## Item by item

**Formulation.** Π_i = memoryless policies of h_i; the induced state policy π_i(a|s) = E[π_i(a|h_i)|s] is well defined because the observation noise is drawn afresh at each step and the previous gates are part of the state. ℰ(π) ≥ 0 holds because π_i ∈ Π_i. Code: `nashgat/graph.py:24,40`, `nashgat/algos/mappo.py:236` implement c_i = g_i·outdeg(i)/max_j outdeg(j) exactly as written.

**Lemma 1.** Hybrid policies π^(k) (π'_i for k steps, then π_i): both π^(k) and π^(k+1) induce d_k^{π'} at step k and continue with π, so the difference is the k-th term; Q_{i,k}^π contains the step-k reward. Telescoping is exact. Valid for time-dependent state policies, hence for the deviation class.

**Proposition 1.** The inner sum of Lemma 1 is ≤ gap ≥ 0; the change of measure needs only d_t^{π'} ≪ d_t^π, encoded in C_{i,t}. Σγ^t C_{i,t} E_{d_t}[gap] ≤ C_i Z_T G_i with the normalised occupancy; Z_T = (1−0.99^360)/0.01 = 97.32 ✓. The path bound C_{i,t} ≤ π_min^{−t} holds because only agent i's action probabilities differ and each is ≥ π_min. Counterexample (T = 2): under "always 0", Q(s_0,0) = Q(s_0,1) = 0 because π plays 0 in B, so the gap is 0 everywhere on-policy; the deviation 1,1 earns γ ✓. Added value: finite horizon (Z_T instead of 1/(1−γ)), the necessity of coverage, and the delimitation of what a gap can certify. Already stated in the paper as not new.

**Proposition 2.** d_t' − d_t = Σ_{k<t} d_k(P'_k − P_k)P'_{k+1}…P'_{t−1} (telescoping) ✓; ‖d_k(P'_k−P_k)‖_1 ≤ 2E[TV(π'_i,π_i)] ✓; since 0 ≤ gap ≤ ḡ_t, |E_{d'}gap − E_d gap| ≤ ḡ_t TV ✓. The worst case ḡ_t = (r_max−r_min)Z_{T−t} is correct. The numerical informativeness study (`scripts/revision/tv_informativeness.py`) is reported as such, and the paper does not use the bound on the traffic controllers.

**Corollary 1.** For zero-mass ν, ‖νP‖_1 ≤ κ(P)‖ν‖_1 with the Dobrushin coefficient (standard). The product is over the deviation kernels P'_m, as defined; the geometric bound ε/(1−κ) is correct.

**Proposition 3.** max and π-expectation are 1-Lipschitz in sup-norm, hence 2ε_Q ✓.

**Proposition 4.** In a one-shot polymatrix game with independent strategies, J_i(x) = x_i·q_i and the best-response value is max_a q_i(a), because q_i depends only on x_{−i}. So ℰ = Σ_i gap_i exactly ✓. Used in the polymatrix experiments, where the full NashConv gradient is exact.

**Partial observability.** Example 1: the observation-based value is 1/2 for every policy, so the profile is an equilibrium in Π; the state gap is 1 − 1/2 = 1/2 ✓. Example 2: under uniform play, every observation-level action value is γ/2 at t = 0 and 1/2 at t = 1, so the gap is 0; the deviation 0,0 earns γ, a gain of γ/2 ✓. Both are verified exactly in `tests/test_revision_math.py`.

**Proposition 5 (the key result).**
- (a) With Q̂ detached, the max term has zero gradient, so ∇gaphat_i = −Σ_a ∇π Q̂_i ✓. With exact Q and discounted weighting, the policy-gradient theorem applied to agent i's own factor gives ∂_iJ_i ✓; the sign is consistent with minimisation. Mixing: Σ_j ∂_j[(1−α)W + αJ_j] ∝ Σ_j ∂_j[W + (α/(1−α))J_j], so α = λ'/(1+λ') and α = 1/3 at λ' = 0.5 ✓.
  - *Correction:* Q̂ in the code takes observations, so "Q̂ = Q^π" is an idealisation; this is now stated in (a).
- (b) Code check (`mappo.py:262–304`): both the clipped surrogate (via the normalised advantage) and the gap term are divided by the same batch σ_Â, and both average over agents, so their ratio is λ before clipping.
  - *Correction:* the text said "normalises by σ_Â (so λ' ≠ λ in general)", which attributed the difference to the wrong cause. It now says λ' = λ before clipping, and that the unclipped gap term makes λ' depart from λ once clipping discards samples.
  - The other estimator differences are confirmed in code: the all-action Q estimate against the sampled GAE advantage; empirical rather than discounted state weighting (common to both terms); no own-reward term on the gate. Q̂ targets use the same λ_GAE = 0.95 as GAE (`mappo.py:57,229,261`).
- (c) The losses differ by (λ/σ_Â)E[max Q̂], which is θ-independent because Q̂ is detached and σ_Â is computed from the batch before the update. Hence gradients, clipping, Adam states and whole runs are identical. This is verified bit for bit by the regression test (`nash_term="matched_pg"`).
- (d) Danskin: when the best response is unique, the gradient of max_{π'_i} J_i(π'_i, π_{−i}) − J_i(π) is ∂_{−i}[J_i(BR, π_{−i}) − J_i(π)] with respect to the others' copies.
  - *Addition (not a new result, a direct reading of the same computation):* with respect to θ_i the gradient is −∂_iJ_i(π), because the BR value does not depend on θ_i. This is exactly what the detached gap supplies. The detached gap is therefore the own-copy part of the NashConv gradient and lacks the cross-agent part.
  - *Correction:* "No detached-critic regulariser contains this term" was too broad. It is now restricted to regularisers that depend on θ only through agent i's own policy evaluated against a detached critic.
- (e) ∇_θF(θ,…,θ) = Σ_j ∂_jF ✓. Parameter tying changes the other agents' policies, but the step is the sum of own-action terms only.

**Theory, code and experiments.**
- Prop. 5(c) holds by test.
- Prop. 5(a) holds exactly in the polymatrix games: the semi-gradient and mixing curves coincide (figures pd and anticoord).
- In traffic, the equality holds in expectation only. Plain mixing was 26–29 s faster (c05) and less exploitable in the c12 regimes. The paper reports this as the estimator differences of (b) mattering, not as a contradiction.
- No bound of Props. 1–2 is used numerically on the traffic controllers; exploitability is always estimated by best responses, which give lower estimates (c07).

## Notation fixes
- λ: regularisation weight (0.5) versus GAE/TD parameter. The latter is now λ_GAE = 0.95, defined where the critics are introduced and in the hyper-parameters.
- μ: message-cost weight versus a signed measure in the proof of Corollary 1. The signed measure is now ν.
- ε: critic error (now ε_Q), per-step policy change ε_k (kept), and deviation mixture weight (now ω).
- Remaining reuse, kept because the context disambiguates: α_{ij} (attention) versus α (mixing); δ̂_k (BR gain) versus δ_t (accumulated TV); C_i (concentrability) versus c_i (message cost).

## Bibliography check (all 50 entries)
All 50 exist, with correct author lists. Corrections:
- Holm: the DOI 10.2307/4615733 does not resolve; replaced by the JSTOR URL.
- Zhang et al., Sci. Rep. 2026: volume 16 and article 37789 added.
- Zhang et al., NeurIPS 2022: pages 1923–1935 added.
- Three preprints replaced by their published versions:
  - GATv2: ICLR 2022;
  - GAE: ICLR 2016;
  - Zhou et al.: UAI 2023, PMLR 216:2563–2573.
- Kakade & Langford: was listed but never cited; it is now cited at Lemma 1.

Sources: Crossref, DataCite, OpenAlex, arXiv, PMLR, JMLR and NeurIPS proceedings. No reference was added or invented.
