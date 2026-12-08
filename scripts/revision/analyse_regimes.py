"""EXPLORATORY operating-regime analysis of existing results (c04_cityflow_main, c06_full_br; commit 128ae4c).

    python scripts/revision/analyse_regimes.py

Post-confirmatory and exploratory (requested after c06 for reviewer comments R2-07 and R2-15). No
simulation is run: only the per-seed outputs already produced are read. Nothing here changes the
confirmatory families F1-F4 or their conclusions.

Unit = training run (c04 seed; 10 per method). For every evaluation condition of the c04 robustness
suite we compare NashGAT-MARL with every other learned method on
  * absolute ATT in the condition (per-seed means), and
  * degradation = ATT(condition) - ATT(nominal stochastic) of the same seed,
with Welch t-tests and Holm correction over ALL comparisons of this analysis (one exploratory family,
reported in full whether favourable or not). Conditions use 10 evaluation episodes, the nominal
condition 20; degradations are therefore differences of per-seed means over different episodes.
Multi-objective view: per-method means on nominal ATT, best-response sum (c06), messages, worst-case ATT
over the robustness conditions, greedy-execution ATT and training time; Pareto dominance is checked on the
means and, more strictly, with every criterion significantly better (Welch, uncorrected 95 % CI).
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
COLAB = ROOT / "results/revision/colab/commit_128ae4c022"
OUT = ROOT / "results/revision/analysis"
METHODS = ["ippo", "mappo", "gnn_mappo", "nash_mappo", "nashgat", "mix_mappo", "mix_gat_mappo"]
OTHERS = [m for m in METHODS if m != "nashgat"]
CONDS = ["obs_noise_0.1", "comm_fail_0.3", "agent_fail_2", "flow_2000", "flow_2500", "demand_x1.3",
         "transfer_hangzhou", "nominal_greedy"]
SEEDS = range(10)
RULE_KEY = {"nominal_stochastic": "real", "flow_2000": "flow_2000", "flow_2500": "flow_2500", "demand_x1.3": "x1.3_j30_s11"}


def holm(p):
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def welch(a, b):
    r = stats.ttest_ind(a, b, equal_var=False)
    ci = r.confidence_interval(0.95)
    return {"diff": float(np.mean(a) - np.mean(b)), "ci95": [float(ci.low), float(ci.high)], "p": float(r.pvalue)}


def main():
    ev = {(m, s): json.loads((COLAB / "c04_cityflow_main/runs" / m / f"seed{s}" / "eval.json").read_text())
          for m in METHODS for s in SEEDS}
    nc = {(m, s): json.loads((COLAB / "c06_full_br" / m / f"seed{s}" / "nashconv.json").read_text())
          for m in METHODS for s in SEEDS}
    rows = json.loads((COLAB / "c02_determinism/rules_patched.json").read_text())
    rows = rows["rows"] if isinstance(rows, dict) else rows
    rules = {(r["demand"], r["controller"]): r["avg_travel_time"] for r in rows if r["backend"] == "cityflow"}

    att = lambda m, c: np.array([ev[(m, s)][c]["avg_travel_time"] for s in SEEDS])
    nom = {m: att(m, "nominal_stochastic") for m in METHODS}
    o = {"label": "EXPLORATORY, post-confirmatory (after c06); not part of F1-F4", "conditions": {}}
    tests = []
    for c in ["nominal_stochastic", *CONDS]:
        a = {m: att(m, c) for m in METHODS}
        d = {m: a[m] - nom[m] for m in METHODS}
        entry = {"mean_att": {m: float(a[m].mean()) for m in METHODS},
                 "sd_att": {m: float(a[m].std(ddof=1)) for m in METHODS},
                 "rank": sorted(METHODS, key=lambda m: a[m].mean()),
                 "backlog_end": {m: float(np.mean([ev[(m, s)][c].get("n_entry_backlog", np.nan) for s in SEEDS])) for m in METHODS},
                 "messages_delivered": {m: float(np.mean([ev[(m, s)][c].get("comm_per_agent_step", 0.0) for s in SEEDS])) for m in METHODS}}
        if c in RULE_KEY:
            entry["maxpressure"] = rules.get((RULE_KEY[c], "maxpressure"))
            entry["fixedtime"] = rules.get((RULE_KEY[c], "fixed"))
        if c != "nominal_stochastic":
            entry["mean_degradation"] = {m: float(d[m].mean()) for m in METHODS}
            entry["degradation_t_ci95"] = {m: [float(x) for x in stats.t.interval(0.95, 9, d[m].mean(), stats.sem(d[m]))]
                                           for m in METHODS}
        entry["nashgat_vs"] = {}
        for x in OTHERS:
            ab = welch(a["nashgat"], a[x])
            entry["nashgat_vs"][x] = {"absolute": ab}
            tests.append((c, x, "absolute", ab["p"]))
            if c != "nominal_stochastic":
                dg = welch(d["nashgat"], d[x])
                entry["nashgat_vs"][x]["degradation"] = dg
                tests.append((c, x, "degradation", dg["p"]))
        o["conditions"][c] = entry
    for (c, x, kind, _), h in zip(tests, holm([t[3] for t in tests])):
        o["conditions"][c]["nashgat_vs"][x][kind]["p_holm_all"] = h
    o["n_tests_in_family"] = len(tests)

    # where is NashGAT-MARL significantly better (after Holm) in absolute ATT or in degradation?
    o["nashgat_significantly_better"] = [
        {"condition": c, "vs": x, "kind": k, **o["conditions"][c]["nashgat_vs"][x][k]}
        for c in o["conditions"] for x in OTHERS for k in ("absolute", "degradation")
        if k in o["conditions"][c]["nashgat_vs"][x] and o["conditions"][c]["nashgat_vs"][x][k]["p_holm_all"] < 0.05
        and o["conditions"][c]["nashgat_vs"][x][k]["diff"] < 0]
    o["nashgat_significantly_worse"] = [
        {"condition": c, "vs": x, "kind": k, **o["conditions"][c]["nashgat_vs"][x][k]}
        for c in o["conditions"] for x in OTHERS for k in ("absolute", "degradation")
        if k in o["conditions"][c]["nashgat_vs"][x] and o["conditions"][c]["nashgat_vs"][x][k]["p_holm_all"] < 0.05
        and o["conditions"][c]["nashgat_vs"][x][k]["diff"] > 0]

    # naive linear crossover in observation noise (one noise level only: a hypothesis generator, not an estimate)
    nz = o["conditions"]["obs_noise_0.1"]
    cross = {}
    for x in ("ippo", "mix_mappo", "mix_gat_mappo"):
        gap = nom["nashgat"].mean() - nom[x].mean()
        slope = (nz["mean_degradation"][x] - nz["mean_degradation"]["nashgat"]) / 0.1
        cross[x] = {"nominal_gap_s": float(gap), "relative_slope_s_per_unit_sd": float(slope),
                    "linear_crossover_noise_sd": float(gap / slope) if slope > 0 else None}
    o["noise_crossover_linear_extrapolation"] = {"note": "two points per method (0 and 0.1); unvalidated extrapolation", **cross}

    # multi-objective
    S = {m: np.array([nc[(m, s)]["sum_gain_raw"] for s in SEEDS]) for m in METHODS}
    msg = {m: np.array([ev[(m, s)]["nominal_stochastic"].get("comm_per_agent_step", 0.0) for s in SEEDS]) for m in METHODS}
    worst = {m: np.array([max(ev[(m, s)][c]["avg_travel_time"] for c in ("obs_noise_0.1", "comm_fail_0.3", "flow_2000",
                                                                          "flow_2500", "demand_x1.3")) for s in SEEDS]) for m in METHODS}
    greedy = {m: att(m, "nominal_greedy") for m in METHODS}
    train = {m: np.array([ev[(m, s)]["train_time_s"] for s in SEEDS]) for m in METHODS}
    hist = {}
    for m in METHODS:
        last = []
        for s in SEEDS:
            import csv
            with open(COLAB / "c04_cityflow_main/runs" / m / f"seed{s}" / "history.csv") as fh:
                r = list(csv.DictReader(fh))
            key = next(k for k in r[0] if "travel" in k)
            last.append(np.std([float(x[key]) for x in r[-25:]], ddof=1))
        hist[m] = np.array(last)
    crit = {"nominal_att": nom, "exploitability_S": S, "messages": msg, "worst_case_att": worst,
            "greedy_att": greedy, "train_time_s": train, "late_training_att_sd": hist}
    o["multi_objective_means"] = {k: {m: float(v[m].mean()) for m in METHODS} for k, v in crit.items()}
    dom = {}
    for x in OTHERS:
        better_mean = [k for k in crit if crit[k][x].mean() < crit[k]["nashgat"].mean()]
        sig = [k for k in crit if crit[k][x].std() + crit[k]["nashgat"].std() > 0
               and stats.ttest_ind(crit[k][x], crit[k]["nashgat"], equal_var=False).confidence_interval(0.95).high < 0]
        tie = [k for k in crit if crit[k][x].std() + crit[k]["nashgat"].std() == 0 and crit[k][x].mean() == crit[k]["nashgat"].mean()]
        dom[x] = {"x_better_on_means": better_mean, "x_significantly_better": sig,
                  "dominates_nashgat_on_means_all_criteria": len(better_mean) + len(tie) == len(crit) and len(better_mean) > 0,
                  "nashgat_better_on_means": [k for k in crit if crit[k]["nashgat"].mean() < crit[k][x].mean()]}
    o["pareto_vs_nashgat"] = dom
    o["collapse_greedy"] = {m: int((greedy[m] > rules[("real", "fixed")]).sum()) for m in METHODS}
    (OUT / "regimes_exploratory.json").write_text(json.dumps(o, indent=1))

    # console summary
    for c, e in o["conditions"].items():
        print(f"{c:18s} rank NashGAT {e['rank'].index('nashgat') + 1}/7 | " + " ".join(
            f"{m[:7]}={e['mean_att'][m]:.1f}" + (f"({e['mean_degradation'][m]:+.1f})" if 'mean_degradation' in e else "")
            for m in METHODS) + (f" | MP={e['maxpressure']:.1f} FT={e['fixedtime']:.1f}" if e.get('maxpressure') else ""))
    print("better:", [(b["condition"], b["vs"], b["kind"], round(b["diff"], 1), round(b["p_holm_all"], 4)) for b in o["nashgat_significantly_better"]])
    print("n worse:", len(o["nashgat_significantly_worse"]))
    print(json.dumps(o["noise_crossover_linear_extrapolation"], indent=0))
    print(json.dumps(o["multi_objective_means"], indent=0))
    print(json.dumps({x: {k: v for k, v in d.items()} for x, d in dom.items()}, indent=0))
    print(o["collapse_greedy"])


if __name__ == "__main__":
    main()
