"""Is the additive (total-variation) bound of Proposition 2 numerically informative?

Exact computation only (small finite-horizon models + closed-form traffic-scale worst case);
no simulation, no training. Writes results/revision/math/tv_informativeness.json.

    python scripts/revision/tv_informativeness.py [--models 200]

Compared quantities, for a policy pi and a deviation pi' of one agent:
  gain         J(pi') - J(pi) (exact)
  trivial      sum_t gamma^t (max r - min r)       (needs no information about pi)
  tv           Proposition 2, uncapped
  tv_capped    Proposition 2 with TV(d', d) <= min(1, delta_t)
  conc         Proposition 1, per-step concentrability (inf if the deviation leaves the support)
  tv_mixing    Corollary (revision v5): Proposition 2 with the deviation term contracted by the
               Dobrushin coefficients kappa_t of the deviated kernel (reduces to tv_capped if kappa = 1)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nashgat.games.finite_horizon import random_fhpomdp  # noqa: E402

EPS = [0.01, 0.05, 0.1, 0.3, 1.0]


def exact_study(n_models: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_models):
        M = random_fhpomdp(rng, S=6, A=3, O=6, T=10, gamma=0.95, aliasing=False)
        logits = rng.normal(size=(M.O, M.A)) * rng.choice([0.5, 2.0, 5.0])
        pol = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
        sp = M.state_policy(pol)
        _, sp_star = M.optimal_state_value()
        for e in EPS:
            b = M.bounds(pol, (1 - e) * sp + e * sp_star)
            rows.append({"model": m, "eps": e, **{k: b[k] for k in
                         ("gain", "bound_trivial", "bound_tv_additive", "bound_tv_capped", "bound_per_step_C",
                          "bound_tv_mixing")}, "kappa_max": float(b["kappa_t"].max())})
    out = {}
    for e in EPS:
        r = [x for x in rows if x["eps"] == e]
        triv = np.array([x["bound_trivial"] for x in r])
        g = np.array([x["gain"] for x in r])
        res = {}
        for k in ("bound_tv_additive", "bound_tv_capped", "bound_per_step_C", "bound_tv_mixing"):
            v = np.array([x[k] for x in r])
            fin = np.isfinite(v)
            res[k] = {"frac_below_trivial": float(np.mean(v < triv)),
                      "median_ratio_to_trivial": float(np.median(v[fin] / triv[fin])) if fin.any() else None,
                      "median_ratio_to_gain": float(np.median(v[fin & (g > 1e-9)] / g[fin & (g > 1e-9)]))
                      if (fin & (g > 1e-9)).any() else None,
                      "frac_finite": float(fin.mean()),
                      "all_valid": bool(np.all(v[fin] >= g[fin] - 1e-9))}
        res["median_gain_to_trivial"] = float(np.median(g / triv))
        cap = np.array([x["bound_tv_capped"] for x in r])
        mix = np.array([x["bound_tv_mixing"] for x in r])
        res["median_ratio_mixing_to_capped"] = float(np.median(mix / cap))
        res["median_kappa_max"] = float(np.median([x["kappa_max"] for x in r]))
        out[str(e)] = res
    return {"setting": "S=6, A=3, T=10, gamma=0.95, full observability, 200 random models; deviation "
                       "pi' = (1-eps) pi + eps pi*, pi* = exact state best response", "by_eps": out}


def traffic_worst_case(T: int = 360, gamma: float = 0.99) -> dict:
    """Closed form with reward range R = 1 and E[gap] = 0: the only remaining term is the TV term
    with the worst-case gbar_t = Z_{T-t} (range of Q_t). If the deviation moves the policy by an
    expected per-step TV of eta, delta_t = eta * t. Returns the eta at which the capped TV term
    alone reaches the trivial bound Z_T."""
    t = np.arange(T)
    g = gamma ** t
    Z_T = g.sum()
    Z_rem = (1 - gamma ** (T - t)) / (1 - gamma)

    def term(eta):
        return float((g * Z_rem * np.minimum(1.0, eta * t)).sum())

    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if term(mid) < Z_T else (lo, mid)
    return {"T": T, "gamma": gamma, "Z_T": float(Z_T), "term_at_eta_1": term(1.0),
            "eta_star": hi, "ratio_term_to_trivial": {str(e): term(e) / Z_T for e in (1e-4, 1e-3, 1e-2, 1e-1)}}


def traffic_worst_case_mixing(T: int = 360, gamma: float = 0.99, kappas=(0.9, 0.99, 0.999)) -> dict:
    """As traffic_worst_case, with a per-decision Dobrushin coefficient kappa < 1 of the deviated
    kernel: delta_t = eta (1 - kappa^t) / (1 - kappa) instead of eta t. Returns, per kappa, the eta
    at which the deviation term alone reaches the trivial bound (None if it never does)."""
    t = np.arange(T)
    g = gamma ** t
    Z_T = g.sum()
    Z_rem = (1 - gamma ** (T - t)) / (1 - gamma)
    out = {}
    for kap in kappas:
        acc = (1 - kap ** t) / (1 - kap)

        def term(eta):
            return float((g * Z_rem * np.minimum(1.0, eta * acc)).sum())
        if term(1.0) < Z_T:
            out[str(kap)] = None
            continue
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if term(mid) < Z_T else (lo, mid)
        out[str(kap)] = hi
    return {"T": T, "gamma": gamma, "eta_star_by_kappa": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "results/revision/math/tv_informativeness.json"))
    a = ap.parse_args()
    res = {"exact": exact_study(a.models), "traffic_worst_case": traffic_worst_case(),
           "traffic_worst_case_mixing": traffic_worst_case_mixing()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
