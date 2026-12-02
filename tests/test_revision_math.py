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
