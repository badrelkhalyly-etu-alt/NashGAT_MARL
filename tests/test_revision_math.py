"""Exact checks of the corrected mathematical statements (revision/MATHEMATICS.md)."""
from __future__ import annotations

import numpy as np
import pytest

from nashgat.games.finite_horizon import aliasing_example, distribution_shift_example, random_fhpomdp


def _random_policy(rng, m, stationary=True):
    shape = (m.O, m.A) if stationary else (m.T, m.O, m.A)
    return rng.dirichlet(np.ones(m.A), size=shape[:-1])


@pytest.mark.parametrize("seed", range(20))
def test_finite_horizon_pdl_and_gap_bounds(seed):
    """Prop. 1 (finite horizon): the performance-difference identity is exact; the gain of ANY
    deviation (here the state-level optimum and a random one) is bounded by the per-step
    concentrability bound, by its normalised form with Z_T, and by the additive TV bound."""
    rng = np.random.default_rng(seed)
    m = random_fhpomdp(rng, aliasing=bool(seed % 2))
    pol = _random_policy(rng, m)
    _, sp_opt = m.optimal_state_value()
    sp_rand = m.state_policy(_random_policy(rng, m, stationary=False))
    for sp_dev in (sp_opt, sp_rand):
        b = m.bounds(pol, sp_dev)
        assert b["gain"] == pytest.approx(b["pdl_sum"], abs=1e-12)
        tol = 1e-12
        assert b["gain"] <= b["bound_per_step_C"] + tol
        assert b["bound_per_step_C"] <= b["bound_normalised"] + 1e-9
        assert b["gain"] <= b["bound_tv_additive"] + tol
        assert b["gain"] <= b["bound_tv_capped"] + tol and b["bound_tv_capped"] <= b["bound_tv_additive"] + tol
        assert b["gain"] <= b["bound_trivial"] + tol
        assert np.all(b["tv_occupancy"] <= b["tv_delta"] + 1e-12)  # simulation lemma
        assert b["Z_T"] == pytest.approx((1 - m.gamma ** m.T) / (1 - m.gamma))


def test_concentrability_grows_at_most_like_pi_min_power_t():
    rng = np.random.default_rng(0)
    m = random_fhpomdp(rng, aliasing=False, T=8)
    pol = _random_policy(rng, m)
    pmin = m.state_policy(pol).min()
    _, sp_opt = m.optimal_state_value()
    C_t = m.bounds(pol, sp_opt)["C_t"]
    assert np.all(C_t <= pmin ** (-np.arange(m.T)) + 1e-9)


def test_traffic_horizon_factor():
    """T = 360 decisions, gamma = 0.99: Z_T = (1 - gamma^T)/(1 - gamma) = 97.3 (not 100)."""
    assert (1 - 0.99 ** 360) / (1 - 0.99) == pytest.approx(97.32, abs=0.01)


def test_counterexample_state_gap_positive_at_equilibrium_in_observation_class():
    m = aliasing_example()
    pol = np.array([[0.5, 0.5]])
    best_obs, _ = m.best_deterministic_obs_policy()
    assert best_obs == pytest.approx(m.value(pol)) == pytest.approx(0.5)  # no profitable deviation in the class
    assert m.state_gap(pol)[0] == pytest.approx([0.5, 0.5])  # state-level gap 1/2 > 0
    assert m.observation_gap(pol)[0] == pytest.approx([0.0])
    # mixed policies cannot do better either (value is 1/2 for every observation policy)
    for p in np.linspace(0, 1, 11):
        assert m.value(np.array([[p, 1 - p]])) == pytest.approx(0.5)


def test_counterexample_observation_gap_zero_at_exploitable_policy():
    for gamma in (1.0, 0.9):
        m = distribution_shift_example(gamma)
        pol = np.array([[0.5, 0.5], [0.5, 0.5]])
        assert np.allclose(m.observation_gap(pol), 0.0)  # observation-level gap vanishes ...
        best, _ = m.best_deterministic_obs_policy()
        assert best - m.value(pol) == pytest.approx(gamma / 2)  # ... yet the policy is exploitable
        assert m.state_gap(pol)[1].max() == pytest.approx(0.5)  # the state-level gap sees it


def test_zero_gap_without_coverage_is_not_an_equilibrium():
    """Manuscript, after Proposition 1: G = 0 but a profitable deviation exists (no coverage)."""
    from nashgat.games.finite_horizon import FHPOMDP

    gamma = 0.9
    P = np.zeros((3, 2, 3))  # states s0, A, B
    P[0, 0, 1] = P[0, 1, 2] = 1.0
    P[1, :, 1] = P[2, :, 2] = 1.0
    r = np.zeros((3, 2))
    r[2, 1] = 1.0  # reward only for action 1 in state B
    m = FHPOMDP(P=P, r=r, Z=np.eye(3), d0=np.array([1.0, 0, 0]), T=2, gamma=gamma)
    pol = np.tile([1.0, 0.0], (3, 1))  # always action 0
    G = (m.occupancy(pol) * m.state_gap(pol)).sum()
    assert G == 0.0
    dev = np.zeros((2, 3, 2))
    dev[:, :, 1] = 1.0
    b = m.bounds(pol, dev)
    assert b["gain"] == pytest.approx(gamma)
    assert np.isinf(b["bound_per_step_C"])  # coverage fails: the concentrability bound is vacuous


@pytest.mark.parametrize("seed", range(20))
def test_mixing_refinement_of_the_additive_bound(seed):
    """Corollary (revision v5, R2-03): with kappa_t the Dobrushin coefficient of the deviated kernel,
    TV(d'_t, d_t) <= sum_{k<t} eps_k prod_{k<m<t} kappa_m <= delta_t, and the resulting bound is valid
    and never looser than the capped additive bound."""
    rng = np.random.default_rng(100 + seed)
    m = random_fhpomdp(rng, aliasing=bool(seed % 2))
    pol = _random_policy(rng, m)
    _, sp_opt = m.optimal_state_value()
    for sp_dev in (sp_opt, m.state_policy(_random_policy(rng, m, stationary=False))):
        b = m.bounds(pol, sp_dev)
        assert np.all((0 <= b["kappa_t"]) & (b["kappa_t"] <= 1 + 1e-12))
        assert np.all(b["tv_occupancy"] <= b["tv_delta_mixing"] + 1e-12)
        assert np.all(b["tv_delta_mixing"] <= b["tv_delta"] + 1e-12)
        assert b["gain"] <= b["bound_tv_mixing"] + 1e-12
        assert b["bound_tv_mixing"] <= b["bound_tv_capped"] + 1e-12
