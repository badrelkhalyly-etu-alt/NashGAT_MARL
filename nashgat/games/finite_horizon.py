"""Exact finite-horizon computations for the corrected Proposition 1 (revision).

One agent i deviates while pi_{-i} is fixed, so agent i faces a finite-horizon POMDP:
states S, actions A, observations O with emission Z[s, o], kernel P[s, a, s'] (the other
agents' fixed policies are absorbed into P and r), reward r[s, a], horizon T, discount
gamma, initial distribution d0. The traffic game has T = 360 decisions and gamma = 0.99,
and its policies are memoryless and stationary in the observation.

Everything here is exact (dynamic programming / enumeration), so the statements of
revision/MATHEMATICS.md can be checked to machine precision in tests/test_revision_math.py:
  * performance-difference identity, finite horizon (time-indexed Q);
  * the gap bound with per-step concentrability (corrected Proposition 1), its
    normalised form with Z_T = (1 - gamma^T) / (1 - gamma) instead of 1 / (1 - gamma);
  * the additive total-variation bound (no concentrability);
  * C_t <= pi_min^{-t};
  * the two partial-observability counterexamples (state-level gap positive at an
    equilibrium in the observation-based class; observation-level gap zero at an
    exploitable policy).
Policies are arrays pol[t, o, a] (time-dependent) or pol[o, a] (stationary, broadcast).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


@dataclass
class FHPOMDP:
    P: np.ndarray  # (S, A, S)
    r: np.ndarray  # (S, A)
    Z: np.ndarray  # (S, O) emission probabilities
    d0: np.ndarray  # (S,)
    T: int
    gamma: float

    @property
    def S(self) -> int:
        return self.P.shape[0]

    @property
    def A(self) -> int:
        return self.P.shape[1]

    @property
    def O(self) -> int:
        return self.Z.shape[1]

    def _tp(self, pol: np.ndarray) -> np.ndarray:
        """Time-indexed policy (T, O, A)."""
        return np.broadcast_to(pol, (self.T, self.O, self.A)) if pol.ndim == 2 else pol

    def state_policy(self, pol: np.ndarray) -> np.ndarray:
        """pi_t(a | s) = sum_o Z(o | s) pi_t(a | o) -> (T, S, A)."""
        return np.einsum("so,toa->tsa", self.Z, self._tp(pol))

    def occupancy(self, pol: np.ndarray, state_pol: np.ndarray | None = None) -> np.ndarray:
        """d_t(s), t = 0..T-1 (unnormalised by discount) -> (T, S)."""
        sp = self.state_policy(pol) if state_pol is None else state_pol
        d = np.zeros((self.T, self.S))
        d[0] = self.d0
        for t in range(1, self.T):
            d[t] = np.einsum("s,sa,sap->p", d[t - 1], sp[t - 1], self.P)
        return d

    def q_values(self, pol: np.ndarray | None = None, state_pol: np.ndarray | None = None) -> np.ndarray:
        """Q_t(s, a) of the (time-indexed) policy -> (T, S, A); Q_{T-1} = r."""
        sp = self.state_policy(pol) if state_pol is None else state_pol
        Q = np.zeros((self.T, self.S, self.A))
        V = np.zeros(self.S)
        for t in reversed(range(self.T)):
            Q[t] = self.r + self.gamma * self.P @ V
            V = (sp[t] * Q[t]).sum(-1)
        return Q

    def value(self, pol: np.ndarray | None = None, state_pol: np.ndarray | None = None) -> float:
        sp = self.state_policy(pol) if state_pol is None else state_pol
        Q = self.q_values(state_pol=sp)
        return float(self.d0 @ (sp[0] * Q[0]).sum(-1))

    def optimal_state_value(self) -> tuple[float, np.ndarray]:
        """Best response over ALL (time-dependent, state-based) policies: an upper bound on the
        best response within any observation-based class. Returns (value, greedy policy (T,S,A))."""
        V = np.zeros(self.S)
        sp = np.zeros((self.T, self.S, self.A))
        for t in reversed(range(self.T)):
            Q = self.r + self.gamma * self.P @ V
            a = Q.argmax(-1)
            sp[t, np.arange(self.S), a] = 1.0
            V = Q.max(-1)
        return float(self.d0 @ V), sp

    def best_deterministic_obs_policy(self, stationary: bool = True) -> tuple[float, np.ndarray]:
        """Exact maximum over deterministic observation-based policies (enumeration; small cases)."""
        best, arg = -np.inf, None
        n = self.O if stationary else self.T * self.O
        for choice in itertools.product(range(self.A), repeat=n):
            pol = np.zeros((n, self.A))
            pol[np.arange(n), choice] = 1.0
            pol = pol.reshape(self.O, self.A) if stationary else pol.reshape(self.T, self.O, self.A)
            v = self.value(pol)
            if v > best:
                best, arg = v, pol
        return best, arg

    # ------------------------------------------------------------------ gaps
    def state_gap(self, pol: np.ndarray) -> np.ndarray:
        """gap_t(s) = max_a Q_t(s, a) - sum_a pi_t(a|s) Q_t(s, a) -> (T, S)."""
        sp = self.state_policy(pol)
        Q = self.q_values(state_pol=sp)
        return Q.max(-1) - (sp * Q).sum(-1)

    def observation_gap(self, pol: np.ndarray) -> np.ndarray:
        """Observation-level gap under the policy's own state distribution:
        Q_t(o, a) = E[Q_t(s, a) | o, d_t^pi]; gap_t(o) = max_a Q_t(o, a) - sum_a pi_t(a|o) Q_t(o, a) -> (T, O)."""
        tp = self._tp(pol)
        sp = self.state_policy(pol)
        Q = self.q_values(state_pol=sp)
        d = self.occupancy(pol)
        joint = d[:, :, None] * self.Z[None]  # (T, S, O)
        po = joint.sum(1)  # (T, O)
        Qo = np.einsum("tso,tsa->toa", joint, Q) / np.maximum(po[..., None], 1e-300)
        return np.where(po > 0, Qo.max(-1) - (tp * Qo).sum(-1), 0.0)

    # ------------------------------------------------------------------ bounds
    def pdl_terms(self, pol: np.ndarray, sp_dev: np.ndarray) -> np.ndarray:
        """Per-step terms of the finite-horizon performance-difference identity
        J(pi') - J(pi) = sum_t gamma^t E_{d_t^{pi'}}[ sum_a (pi'_t - pi_t)(a|s) Q_t^pi(s, a) ] -> (T,)."""
        sp = self.state_policy(pol)
        Q = self.q_values(state_pol=sp)
        d_dev = self.occupancy(None, state_pol=sp_dev)
        return np.array([self.gamma ** t * d_dev[t] @ ((sp_dev[t] - sp[t]) * Q[t]).sum(-1) for t in range(self.T)])

    def bounds(self, pol: np.ndarray, sp_dev: np.ndarray) -> dict:
        """All the quantities of the corrected Proposition 1 for deviation sp_dev (T, S, A)."""
        sp = self.state_policy(pol)
        gap = self.state_gap(pol)
        d = self.occupancy(pol)
        d_dev = self.occupancy(None, state_pol=sp_dev)
        g = self.gamma ** np.arange(self.T)
        C_t = np.zeros(self.T)  # C_t = sup_s d_t^{pi'}(s) / d_t^{pi}(s) over the support of d_t^{pi'}
        for t in range(self.T):
            m = d_dev[t] > 0
            C_t[t] = np.inf if np.any(d[t][m] == 0) else float((d_dev[t][m] / d[t][m]).max())
        Eg = (d * gap).sum(1)
        ZT = (1 - self.gamma ** self.T) / (1 - self.gamma)
        dbar = g[:, None] * d / ZT  # normalised discounted occupancy over (t, s)
        C = float(np.max(C_t))
        tv_pol = 0.5 * np.abs(sp_dev - sp).sum(-1)  # (T, S)
        delta = np.concatenate([[0.0], np.cumsum((d * tv_pol).sum(1))[:-1]])  # sum_{k<t} E_{d_k} TV
        tv_d = 0.5 * np.abs(d_dev - d).sum(1)
        # mixing refinement (Corollary of Prop. 2): kappa_t = Dobrushin coefficient of the deviated
        # one-step kernel K'_t(s, s') = sum_a pi'_t(a|s) P(s, a, s'); a zero-mass signed measure is
        # contracted by kappa_t, so TV(d'_t, d_t) <= sum_{k<t} eps_k prod_{k<m<t} kappa_m.
        K = np.einsum("tsa,sap->tsp", sp_dev, self.P)
        kappa = np.array([0.5 * np.abs(K[t][:, None, :] - K[t][None, :, :]).sum(-1).max() for t in range(self.T)])
        eps = (d * tv_pol).sum(1)
        delta_mix = np.zeros(self.T)
        for t in range(1, self.T):
            delta_mix[t] = sum(eps[k] * np.prod(kappa[k + 1:t]) for k in range(t))
        gmax = gap.max(1)
        return {
            "gain": self.value(state_pol=sp_dev) - self.value(state_pol=sp),
            "pdl_sum": float(self.pdl_terms(pol, sp_dev).sum()),
            # an infinite ratio (deviation reaches states pi never visits) makes the bound vacuous
            "bound_per_step_C": float(np.inf if np.isinf(C_t).any() else (g * C_t * Eg).sum()),
            "bound_normalised": float(np.inf if np.isinf(C) else ZT * C * (dbar * gap).sum()),
            "bound_tv_additive": float((g * (Eg + gmax * delta)).sum()),
            # TV of two distributions is at most 1: the capped bound is never worse
            "bound_tv_capped": float((g * (Eg + gmax * np.minimum(delta, 1.0))).sum()),
            "bound_tv_mixing": float((g * (Eg + gmax * np.minimum(delta_mix, 1.0))).sum()),
            "kappa_t": kappa, "tv_delta_mixing": delta_mix,
            # data-free bound: |J(pi') - J(pi)| <= sum_t gamma^t (max r - min r)
            "bound_trivial": float(g.sum() * (self.r.max() - self.r.min())),
            "C_t": C_t, "tv_occupancy": tv_d, "tv_delta": delta, "Z_T": ZT,
            "expected_gap_discounted": float((g * Eg).sum()),
        }


# ---------------------------------------------------------------- counterexamples
def aliasing_example(gamma: float = 1.0) -> FHPOMDP:
    """Counterexample 1. Hidden state L/R (prob. 1/2), one uninformative observation,
    T = 1, reward 1 if the action names the state. Every observation-based policy earns
    1/2, so any policy is an equilibrium (exploitability 0) in the observation-based class;
    the uniform policy has state-level gap 1/2 everywhere and observation-level gap 0."""
    P = np.zeros((2, 2, 2))
    P[:, :, :] = 0.5
    r = np.eye(2)
    return FHPOMDP(P=P, r=r, Z=np.ones((2, 1)), d0=np.array([0.5, 0.5]), T=1, gamma=gamma)


def distribution_shift_example(gamma: float = 1.0) -> FHPOMDP:
    """Counterexample 2. T = 2, observation = time step only. State s0 at t = 0; the action
    a0 sets the state s1 = a0; at t = 1 the reward is 1 if a1 = s1. Under the uniform policy
    every action has the same observation-level value at both steps (observation gap 0),
    yet the deterministic policy (a0 = 0, a1 = 0) gains 1/2 (times gamma)."""
    # states: 0 = start, 1 = (t1, s1=0), 2 = (t1, s1=1); observations: 0 = t0, 1 = t1
    P = np.zeros((3, 2, 3))
    P[0, 0, 1] = P[0, 1, 2] = 1.0
    P[1, :, 1] = P[2, :, 2] = 1.0  # absorbing (horizon ends anyway)
    r = np.zeros((3, 2))
    r[1, 0] = r[2, 1] = 1.0
    Z = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    return FHPOMDP(P=P, r=r, Z=Z, d0=np.array([1.0, 0.0, 0.0]), T=2, gamma=gamma)


def random_fhpomdp(rng: np.random.Generator, S=5, A=3, O=3, T=6, gamma=0.9, aliasing=True) -> FHPOMDP:
    P = rng.dirichlet(np.ones(S), size=(S, A))
    r = rng.uniform(-1, 1, size=(S, A))
    Z = rng.dirichlet(np.ones(O), size=S) if aliasing else np.eye(S)
    return FHPOMDP(P=P, r=r, Z=Z, d0=rng.dirichlet(np.ones(S)), T=T, gamma=gamma)
