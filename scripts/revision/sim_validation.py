"""QueueSim vs CityFlow validation with identical demands and identical control policies
(campaign c03_simulator_validation; harmonised metrics from nashgat/envs/accounting.py).

    python scripts/revision/sim_validation.py rules --out <dir>/rules.json
        FixedTime and MaxPressure on both simulators for the original Jinan demand, the two
        other published Jinan flow files, and three seeded +30 % demands with +-30 s jitter.
    python scripts/revision/sim_validation.py cross --runs <run_dir> [<run_dir> ...] --out <file.json>
        Frozen trained policies, each evaluated on BOTH simulators with the same evaluation
        seeds (common random numbers): 1 greedy + --episodes stochastic episodes.
    python scripts/revision/sim_validation.py summarise <campaign_dir>
        Per-controller differences of every harmonised metric, and agreement of the method
        ranking across simulators (Kendall tau with a bootstrap over seeds).
Rule-based policies are deterministic, so their differences are pure simulator
differences; learned policies add the effect of a policy trained in one simulator acting in the other.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, atomic_json, load_run  # noqa: E402

sys.path.insert(0, str(ROOT))
from nashgat.envs.traffic_env import TrafficMAEnv, default_env_config  # noqa: E402
from nashgat.rule_based import run_rule  # noqa: E402

METRICS = ["avg_travel_time", "att_completed", "delay_completed", "avg_wait_all", "avg_halt_in_network",
           "avg_entry_delay", "n_completed", "n_in_network", "n_entry_backlog", "mean_halting", "mean_backlog",
           "spillback_frac", "max_occupancy", "final_movement_queue", "J_sum", "conservation_ok"]
DEMANDS = [("real", "real", None), ("flow_2000", "2000", None), ("flow_2500", "2500", None),
           ("x1.3_j30_s11", "real", 11), ("x1.3_j30_s12", "real", 12), ("x1.3_j30_s13", "real", 13)]
EVAL_SEED_BASE = 70_000


def env_for(backend: str, flow: str, pert_seed: int | None) -> TrafficMAEnv:
    cfg = default_env_config(ROOT, "jinan", flow, backend=backend, seed=pert_seed or 0)
    if pert_seed is not None:
        cfg = replace(cfg, demand_scale=1.3, departure_jitter=30)
    return TrafficMAEnv(cfg)


def cmd_rules(a) -> None:
    rows = []
    for backend in ("queuesim", "cityflow"):
        for name, flow, ps in DEMANDS:
            for pol in ("fixed", "maxpressure"):
                t0 = time.perf_counter()
                r = run_rule(env_for(backend, flow, ps), pol)
                r = {k: v for k, v in r.items() if k != "time"}
                r.update(backend=backend, demand=name, controller=pol, wall_s=round(time.perf_counter() - t0, 2))
                rows.append(r)
                print(json.dumps({k: r[k] for k in ("backend", "demand", "controller", "avg_travel_time",
                                                     "n_entry_backlog", "conservation_ok", "wall_s")}), flush=True)
    atomic_json({"rows": rows}, Path(a.out))


def cmd_cross(a) -> None:
    rows = []
    seeds = [EVAL_SEED_BASE + e for e in range(a.episodes)]
    for rd in a.runs:
        rd = Path(rd)
        if not (rd / "DONE.json").exists():
            sys.exit(f"{rd}: run not complete (no DONE.json)")
        for backend in ("queuesim", "cityflow"):
            tr, conf = load_run(rd, backend=backend)
            for mode, kw in (("greedy", dict(greedy=True, seeds=[EVAL_SEED_BASE - 1])), ("stochastic", dict(seeds=seeds))):
                t0 = time.perf_counter()
                ev = tr.evaluate(**kw)
                row = {k: ev.get(k) for k in METRICS + ["comm_per_agent_step", "avg_queue_per_intersection"]}
                row.update(method=conf["algo"]["name"], seed=tr.seed, trained_on=conf["env"]["backend"],
                           eval_backend=backend, mode=mode, n_episodes=ev["n_episodes"], run=str(rd),
                           wall_s=round(time.perf_counter() - t0, 2))
                rows.append(row)
                print(json.dumps({k: row[k] for k in ("method", "seed", "trained_on", "eval_backend", "mode",
                                                       "avg_travel_time", "wall_s")}), flush=True)
    atomic_json({"rows": rows, "eval_seeds": seeds}, Path(a.out))


def _kendall(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import kendalltau

    return float(kendalltau(x, y).statistic)


def cmd_summarise(a) -> None:
    import pandas as pd

    d = Path(a.campaign_dir)
    out = {"rules": [], "learned": [], "ranking": {}}
    if (d / "rules.json").exists():
        R = pd.DataFrame(json.loads((d / "rules.json").read_text())["rows"])
        for (dem, pol), g in R.groupby(["demand", "controller"]):
            q, c = g[g.backend == "queuesim"].iloc[0], g[g.backend == "cityflow"].iloc[0]
            for m in METRICS:
                if m in g:
                    out["rules"].append({"demand": dem, "controller": pol, "metric": m, "queuesim": q[m],
                                         "cityflow": c[m], "diff_cf_minus_qs": float(c[m]) - float(q[m])})
    rows = []
    for f in sorted(d.glob("cross_*.json")):
        rows += json.loads(f.read_text())["rows"]
    if rows:
        L = pd.DataFrame(rows)
        S = L[L["mode"] == "stochastic"]
        for (meth, tr_on), g in S.groupby(["method", "trained_on"]):
            for m in METRICS:
                if m not in g or g[m].isna().all():
                    continue
                pq = g[g.eval_backend == "queuesim"].sort_values("seed")[m].to_numpy(float)
                pc = g[g.eval_backend == "cityflow"].sort_values("seed")[m].to_numpy(float)
                out["learned"].append({"method": meth, "trained_on": tr_on, "metric": m, "n_seeds": len(pq),
                                       "queuesim_mean": float(pq.mean()), "cityflow_mean": float(pc.mean()),
                                       "paired_diff_mean": float((pc - pq).mean()),
                                       "paired_diff_sd": float((pc - pq).std(ddof=1)) if len(pq) > 1 else None})
        rng = np.random.default_rng(0)
        for tr_on, g in S.groupby("trained_on"):
            piv = {b: g[g.eval_backend == b].pivot_table(index="seed", columns="method", values="avg_travel_time")
                   for b in ("queuesim", "cityflow")}
            meths = sorted(set(piv["queuesim"].columns) & set(piv["cityflow"].columns))
            if len(meths) < 3:
                continue
            mq, mc = piv["queuesim"][meths].mean().to_numpy(), piv["cityflow"][meths].mean().to_numpy()
            taus = []
            for _ in range(2000):  # resample seeds within each method, same resample on both simulators
                idx = {m: rng.integers(0, len(piv["queuesim"][m].dropna()), len(piv["queuesim"][m].dropna()))
                       for m in meths}
                bq = [piv["queuesim"][m].dropna().to_numpy()[idx[m]].mean() for m in meths]
                bc = [piv["cityflow"][m].dropna().to_numpy()[idx[m]].mean() for m in meths]
                taus.append(_kendall(np.array(bq), np.array(bc)))
            out["ranking"][f"trained_on_{tr_on}"] = {
                "methods": meths, "att_queuesim": mq.tolist(), "att_cityflow": mc.tolist(),
                "kendall_tau": _kendall(mq, mc), "kendall_tau_bootstrap_95": np.percentile(taus, [2.5, 97.5]).tolist(),
                "note": "ATT means over seeds; bootstrap resamples seeds within methods (2000 resamples)"}
    atomic_json(out, d / "summary.json")
    print(json.dumps(out["ranking"], indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("rules")
    r.add_argument("--out", required=True)
    c = sp.add_parser("cross")
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--episodes", type=int, default=10)
    c.add_argument("--out", required=True)
    s = sp.add_parser("summarise")
    s.add_argument("campaign_dir")
    a = ap.parse_args()
    {"rules": cmd_rules, "cross": cmd_cross, "summarise": cmd_summarise}[a.cmd](a)


if __name__ == "__main__":
    main()
