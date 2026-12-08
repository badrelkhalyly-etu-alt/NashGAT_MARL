"""Analysis of c04_cityflow_main (commit 128ae4c) following the frozen protocol v1.1, section 6.

    python scripts/revision/analyse_c04.py [--campaign results/revision/colab/commit_128ae4c022/c04_cityflow_main]

Outputs: results/revision/analysis/c04_analysis.json and LaTeX tables in results/revision/analysis/
(copied to latex/tables/ by hand). Nothing here is tuned on the results: every test, family,
margin, resampling count and seed is the one fixed in revision/EXPERIMENTAL_PROTOCOL.md (v1.1).

Confirmatory (protocol section 6):
  * unit = training run (seed); per-seed mean ATT over the 20 stochastic CRN evaluation episodes;
  * F1: NashGAT-MARL vs each of the 6 other learned methods, Welch t-test on per-seed means, Holm
    over the 6 comparisons (alpha = 0.05); Mann-Whitney U as sensitivity; Hedges' g with a
    percentile bootstrap CI (10,000 resamples within method, seed 0);
  * F2 (ATT part; the exploitability part needs c06): Nash-MAPPO vs mix_mappo and NashGAT-MARL vs
    mix_gat_mappo, Welch, Holm over 2;
  * equivalence only through TOST with margin +-5 s;
  * F4: Kendall tau between method means of ATT in CityFlow and QueueSim for the same frozen
    policies (cross-evaluation, 10 paired stochastic episodes per policy and simulator), one-sided
    exact permutation test over the 5040 orderings, matched seed-block bootstrap (10,000, seed 0),
    independent within-method bootstrap as sensitivity; "ranking preserved" only for tau = 1;
  * collapse = per-seed nominal ATT above the FixedTime ATT in the same simulator.
Exploratory (labelled as such in the output): all pairwise comparisons, robustness and transfer
conditions, greedy evaluation, communication costs, training curves, timings.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
CAMP = ROOT / "results/revision/colab/commit_128ae4c022/c04_cityflow_main"
RULES = ROOT / "results/revision/colab/commit_128ae4c022/c02_determinism/rules_patched.json"
OUT = ROOT / "results/revision/analysis"
METHODS = ["ippo", "mappo", "gnn_mappo", "nash_mappo", "nashgat", "mix_mappo", "mix_gat_mappo"]
LABEL = {"ippo": "IPPO", "mappo": "MAPPO", "gnn_mappo": "GNN-MAPPO", "nash_mappo": "Nash-MAPPO",
         "nashgat": "NashGAT-MARL", "mix_mappo": "Mix-MAPPO", "mix_gat_mappo": "Mix-GAT-MAPPO"}
GRAPH = ["gnn_mappo", "nashgat", "mix_gat_mappo"]
CONDS = ["nominal_stochastic", "nominal_greedy", "obs_noise_0.1", "comm_fail_0.3", "agent_fail_2",
         "flow_2000", "flow_2500", "demand_x1.3", "transfer_hangzhou"]
SEEDS = list(range(10))
B, MARGIN = 10_000, 5.0


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def hedges_g(a, b) -> float:
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return float((np.mean(a) - np.mean(b)) / sp * (1 - 3 / (4 * (na + nb) - 9)))


def compare(a, b, rng) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = stats.ttest_ind(a, b, equal_var=False)
    ci = r.confidence_interval(0.95)
    gs = [hedges_g(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(B)]
    # TOST, margin +-MARGIN, Welch
    p_lo = stats.ttest_ind(a + MARGIN, b, equal_var=False, alternative="greater").pvalue
    p_hi = stats.ttest_ind(a - MARGIN, b, equal_var=False, alternative="less").pvalue
    return {"mean_a": a.mean(), "mean_b": b.mean(), "diff_a_minus_b": a.mean() - b.mean(),
            "rel_diff_pct": 100 * (a.mean() - b.mean()) / b.mean(), "welch_t": float(r.statistic),
            "welch_df": float(r.df), "welch_ci95": [float(ci.low), float(ci.high)], "p_welch": float(r.pvalue),
            "p_mannwhitney": float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue),
            "hedges_g": hedges_g(a, b), "hedges_g_boot_ci95": np.percentile(gs, [2.5, 97.5]).tolist(),
            "p_tost_margin5": float(max(p_lo, p_hi))}


def tci(x) -> list[float]:
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


def load(camp: Path):
    ev, done = {}, {}
    for m in METHODS:
        for s in SEEDS:
            d = camp / "runs" / m / f"seed{s}"
            ev[(m, s)] = json.loads((d / "eval.json").read_text())
            done[(m, s)] = json.loads((d / "DONE.json").read_text())
    return ev, done


def rules_ref() -> dict:
    rows = json.loads(RULES.read_text())
    rows = rows["rows"] if isinstance(rows, dict) else rows
    return {(r["demand"], r["controller"]): r["avg_travel_time"] for r in rows if r["backend"] == "cityflow"}


def f4(camp: Path) -> dict:
    rows = []
    for m in METHODS:
        rows += [r for r in json.loads((camp / f"cross_{m}.json").read_text())["rows"] if r["mode"] == "stochastic"]
    df = pd.DataFrame(rows)
    P = df.pivot_table(index=["method", "seed"], columns="eval_backend", values="avg_travel_time")
    C = np.array([[P.loc[(m, s), "cityflow"] for s in SEEDS] for m in METHODS])
    Q = np.array([[P.loc[(m, s), "queuesim"] for s in SEEDS] for m in METHODS])
    M, S = C.shape
    tau = lambda x, y: float(stats.kendalltau(x, y).statistic)  # noqa: E731
    t_obs = tau(C.mean(1), Q.mean(1))
    perms = [tau(np.arange(M), np.array(p)) for p in itertools.permutations(range(M))]
    rng = np.random.default_rng(0)
    tb = []
    for _ in range(B):
        ix = rng.integers(0, S, S)
        tb.append(tau(C[:, ix].mean(1), Q[:, ix].mean(1)))
    rng = np.random.default_rng(0)
    ti = []
    for _ in range(B):
        ix = rng.integers(0, S, (M, S))
        ti.append(tau(np.take_along_axis(C, ix, 1).mean(1), np.take_along_axis(Q, ix, 1).mean(1)))
    dist = lambda ts: {"p2.5_p97.5": np.percentile(ts, [2.5, 97.5]).tolist(),  # noqa: E731
                       "P(tau=1)": float(np.mean(np.isclose(ts, 1.0))), "mean": float(np.mean(ts))}
    rc, rq = stats.rankdata(C.mean(1)), stats.rankdata(Q.mean(1))
    pairs = []
    for i, j in itertools.combinations(range(M), 2):
        sc, sq = np.sign(C[i].mean() - C[j].mean()), np.sign(Q[i].mean() - Q[j].mean())
        row = {"a": METHODS[i], "b": METHODS[j], "sign_preserved": bool(sc == sq)}
        for name, X in (("cityflow", C), ("queuesim", Q)):
            r = stats.ttest_ind(X[i], X[j], equal_var=False)
            row[name] = {"diff": float(X[i].mean() - X[j].mean()), "p_welch": float(r.pvalue)}
        pairs.append(row)
    return {"scope": "c04 CityFlow-trained frozen policies, 10 seeds per method, 10 paired stochastic episodes "
                     "per policy in each simulator (seeds 70000-70009)",
            "per_method": [{"method": m, "cityflow_mean": C[i].mean(), "cityflow_sd": C[i].std(ddof=1),
                            "queuesim_mean": Q[i].mean(), "queuesim_sd": Q[i].std(ddof=1),
                            "rank_cityflow": int(rc[i]), "rank_queuesim": int(rq[i]),
                            "offset_mean": float((C[i] - Q[i]).mean())} for i, m in enumerate(METHODS)],
            "kendall_tau": t_obs, "exact_permutation_p_one_sided": float(np.mean([t >= t_obs - 1e-12 for t in perms])),
            "matched_seed_block_bootstrap": dist(tb), "independent_bootstrap_sensitivity": dist(ti),
            "policy_level_pearson_r": float(stats.pearsonr(C.ravel(), Q.ravel()).statistic),
            "policy_level_kendall_tau": tau(C.ravel(), Q.ravel()),
            "pairs_not_significant_in_cityflow_p05": [f"{p['a']}-{p['b']}" for p in pairs if p["cityflow"]["p_welch"] >= 0.05],
            "pairs": pairs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default=str(CAMP))
    camp = Path(ap.parse_args().campaign)
    ev, done = load(camp)
    ref = rules_ref()
    X = lambda m, c, k="avg_travel_time": np.array([ev[(m, s)][c][k] for s in SEEDS], float)  # noqa: E731
    out: dict = {"campaign": "c04_cityflow_main", "commit": "128ae4c022a4c14313676ca47ef672388c274d5b",
                 "protocol": "EXPERIMENTAL_PROTOCOL.md v1.1 (frozen)", "unit": "training run (seed), n = 10 per method",
                 "references_cityflow": {"fixedtime_real": ref[("real", "fixed")], "maxpressure_real": ref[("real", "maxpressure")],
                                         "fixedtime_flow_2000": ref[("flow_2000", "fixed")], "maxpressure_flow_2000": ref[("flow_2000", "maxpressure")],
                                         "fixedtime_flow_2500": ref[("flow_2500", "fixed")], "maxpressure_flow_2500": ref[("flow_2500", "maxpressure")]}}
    # descriptive table per condition
    desc = {}
    for c in CONDS:
        desc[c] = {}
        for m in METHODS:
            x = X(m, c)
            desc[c][m] = {"mean": x.mean(), "sd": x.std(ddof=1), "t_ci95": tci(x), "min": x.min(), "max": x.max(),
                          "per_seed": x.tolist(), "n_episodes": ev[(m, 0)][c]["n_episodes"],
                          "completed_mean": X(m, c, "n_completed").mean(), "in_network_mean": X(m, c, "n_in_network").mean(),
                          "backlog_mean": X(m, c, "n_entry_backlog").mean(), "wait_mean": X(m, c, "avg_wait_all").mean(),
                          "delay_completed_mean": X(m, c, "delay_completed").mean(), "J_sum_mean": X(m, c, "J_sum").mean(),
                          "comm_delivered_mean": X(m, c, "comm_per_agent_step").mean(),
                          "comm_attempted_mean": X(m, c, "comm_attempted_per_agent_step").mean()}
    out["descriptive"] = desc
    nom = {m: X(m, "nominal_stochastic") for m in METHODS}
    order = sorted(METHODS, key=lambda m: nom[m].mean())
    out["ranking_nominal_stochastic"] = [{"rank": i + 1, "method": m, "mean": nom[m].mean()} for i, m in enumerate(order)]
    # collapse
    ft = ref[("real", "fixed")]
    out["collapse"] = {"definition": "per-seed nominal stochastic ATT > FixedTime ATT in CityFlow (%.2f s)" % ft,
                       **{m: int((nom[m] > ft).sum()) for m in METHODS},
                       "greedy": {m: int((X(m, "nominal_greedy") > ft).sum()) for m in METHODS}}
    rng = np.random.default_rng(0)
    # F1
    f1 = [{"a": "nashgat", "b": m, **compare(nom["nashgat"], nom[m], rng)} for m in METHODS if m != "nashgat"]
    for r, p in zip(f1, holm([r["p_welch"] for r in f1])):
        r["p_holm"] = p
        r["significant"] = p < 0.05
    out["F1_confirmatory"] = f1
    # F2 (ATT)
    f2 = [{"a": a, "b": b, **compare(nom[a], nom[b], rng)} for a, b in (("nash_mappo", "mix_mappo"), ("nashgat", "mix_gat_mappo"))]
    for r, p in zip(f2, holm([r["p_welch"] for r in f2])):
        r["p_holm"] = p
        r["significant"] = p < 0.05
    out["F2_confirmatory_att"] = f2
    out["F2_note"] = "The exploitability part of F2 (sum of best-response gains) requires c06."
    # exploratory: all pairs
    allp = [{"a": a, "b": b, **compare(nom[a], nom[b], rng)} for a, b in itertools.combinations(METHODS, 2)]
    for r, p in zip(allp, holm([r["p_welch"] for r in allp])):
        r["p_holm21"] = p
    out["all_pairs_exploratory"] = allp
    # exploratory: robustness = condition minus nominal, paired per seed
    rob = {}
    for c in CONDS[1:]:
        if c == "transfer_hangzhou":
            continue
        rob[c] = {}
        for m in METHODS:
            d = X(m, c) - nom[m]
            rob[c][m] = {"mean_change": d.mean(), "t_ci95": tci(d), "p_paired": float(stats.ttest_1samp(d, 0).pvalue)}
        rk = sorted(METHODS, key=lambda m: X(m, c).mean())
        rob[c]["ranking"] = rk
        rob[c]["nashgat_rank"] = rk.index("nashgat") + 1
    out["robustness_exploratory"] = rob
    out["transfer_hangzhou_ranking"] = sorted(METHODS, key=lambda m: X(m, "transfer_hangzhou").mean())
    # communication
    comm = {}
    for c in ("nominal_stochastic", "nominal_greedy", "comm_fail_0.3"):
        comm[c] = {}
        for m in GRAPH:
            dl, at = X(m, c, "comm_per_agent_step"), X(m, c, "comm_attempted_per_agent_step")
            comm[c][m] = {"delivered_per_agent_decision": dl.mean(), "delivered_sd": dl.std(ddof=1),
                          "attempted_per_agent_decision": at.mean(), "delivered_per_episode": dl.mean() * 12 * 360,
                          "max_possible_per_agent_decision": 34 / 12}
    red = {}
    for a, b in (("nashgat", "gnn_mappo"), ("nashgat", "mix_gat_mappo"), ("mix_gat_mappo", "gnn_mappo")):
        xa, xb = X(a, "nominal_stochastic", "comm_per_agent_step"), X(b, "nominal_stochastic", "comm_per_agent_step")
        bs = []
        r2 = np.random.default_rng(0)
        for _ in range(B):
            bs.append(1 - r2.choice(xa, 10).mean() / r2.choice(xb, 10).mean())
        r = stats.ttest_ind(xa, xb, equal_var=False)
        red[f"{a}_vs_{b}"] = {"reduction_pct": 100 * (1 - xa.mean() / xb.mean()),
                              "boot_ci95_pct": (100 * np.percentile(bs, [2.5, 97.5])).tolist(), "p_welch": float(r.pvalue)}
    comm["reductions_nominal_stochastic"] = red
    comm["mlp_methods_send_no_messages"] = {m: float(X(m, "nominal_stochastic", "comm_per_agent_step").max())
                                            for m in METHODS if m not in GRAPH}
    out["communication"] = comm
    # greedy vs stochastic
    gr = {}
    for m in METHODS:
        g = X(m, "nominal_greedy")
        d = g - nom[m]
        gr[m] = {"greedy_mean": g.mean(), "greedy_sd": g.std(ddof=1), "greedy_min": g.min(), "greedy_max": g.max(),
                 "minus_stochastic_mean": d.mean(), "t_ci95": tci(d), "n_seeds_worse": int((d > 0).sum()),
                 "greedy_backlog_mean": X(m, "nominal_greedy", "n_entry_backlog").mean(),
                 "greedy_completed_mean": X(m, "nominal_greedy", "n_completed").mean(),
                 "rho_greedy_stochastic": float(stats.spearmanr(g, nom[m]).statistic)}
    out["greedy_exploratory"] = gr
    # training curves: last 10 training episodes
    tr = {}
    for m in METHODS:
        last = []
        for s in SEEDS:
            h = pd.read_csv(camp / "runs" / m / f"seed{s}" / "history.csv")
            last.append(h["att_all"].tail(10).mean())
        last = np.array(last)
        tr[m] = {"last10_training_att_mean": last.mean(), "last10_sd": last.std(ddof=1)}
    out["training_last10_exploratory"] = tr
    # timings
    tm = {m: {"train_s_median": float(np.median([done[(m, s)]["timings_s"]["train_s"] for s in SEEDS])),
              "eval_s_median": float(np.median([done[(m, s)]["timings_s"]["eval_s"] for s in SEEDS]))} for m in METHODS}
    out["timings"] = tm
    out["F4_confirmatory"] = f4(camp)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "c04_analysis.json").write_text(json.dumps(out, indent=1, default=float))
    write_tables(out)
    print(json.dumps({"ranking": [(r["method"], round(r["mean"], 3)) for r in out["ranking_nominal_stochastic"]],
                      "F1": [(r["b"], round(r["diff_a_minus_b"], 2), round(r["p_holm"], 4), round(r["hedges_g"], 2)) for r in f1],
                      "F2": [(r["a"], r["b"], round(r["diff_a_minus_b"], 2), round(r["p_holm"], 4)) for r in f2],
                      "F4_tau": out["F4_confirmatory"]["kendall_tau"],
                      "F4_p": out["F4_confirmatory"]["exact_permutation_p_one_sided"]}, indent=0))


def fmt_p(p: float) -> str:
    return "$<10^{-4}$" if p < 1e-4 else f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def write_tables(o: dict) -> None:
    d = o["descriptive"]
    order = [r["method"] for r in o["ranking_nominal_stochastic"]]
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Method & ATT stoch. (s) & 95\% CI & ATT greedy (s) & Completed & Waiting (s) & Messages \\", r"\midrule"]
    for m in order:
        s, g = d["nominal_stochastic"][m], d["nominal_greedy"][m]
        msg = f"{s['comm_delivered_mean']:.2f}" if m in GRAPH else "--"
        lines.append(f"{LABEL[m]} & {s['mean']:.1f} ({s['sd']:.1f}) & [{s['t_ci95'][0]:.1f}, {s['t_ci95'][1]:.1f}] & "
                     f"{g['mean']:.1f} ({g['sd']:.1f}) & {s['completed_mean']:.0f} & {s['wait_mean']:.1f} & {msg} \\\\")
    r = o["references_cityflow"]
    lines += [r"\midrule", f"MaxPressure & {r['maxpressure_real']:.1f} & -- & -- & -- & -- & -- \\\\",
              f"FixedTime & {r['fixedtime_real']:.1f} & -- & -- & -- & -- & -- \\\\", r"\bottomrule", r"\end{tabular}"]
    (OUT / "c04_nominal_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = [r"\begin{tabular}{llcccccc}", r"\toprule",
             r"Family & Comparison & $\Delta$ ATT (s) & Welch 95\% CI & $g$ [95\% CI] & $p$ & $p_{\mathrm{Holm}}$ & $p_{\mathrm{MW}}$ \\",
             r"\midrule"]
    for fam, rows in (("F1", o["F1_confirmatory"]), ("F2", o["F2_confirmatory_att"])):
        for x in rows:
            lines.append(f"{fam} & {LABEL[x['a']]} $-$ {LABEL[x['b']]} & {x['diff_a_minus_b']:+.1f} & "
                         f"[{x['welch_ci95'][0]:+.1f}, {x['welch_ci95'][1]:+.1f}] & {x['hedges_g']:+.2f} "
                         f"[{x['hedges_g_boot_ci95'][0]:+.2f}, {x['hedges_g_boot_ci95'][1]:+.2f}] & {fmt_p(x['p_welch'])} & "
                         f"{fmt_p(x['p_holm'])} & {fmt_p(x['p_mannwhitney'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "c04_tests_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    conds = ["obs_noise_0.1", "comm_fail_0.3", "agent_fail_2", "flow_2000", "flow_2500", "demand_x1.3", "transfer_hangzhou"]
    head = ["Noise", "Msg.\\ loss", "Agent fail.", "Flow 2000", "Flow 2500", "Demand $\\times1.3$", "Hangzhou"]
    lines = [r"\begin{tabular}{l" + "c" * len(conds) + "}", r"\toprule", "Method & " + " & ".join(head) + r" \\", r"\midrule"]
    for m in order:
        lines.append(LABEL[m] + " & " + " & ".join(f"{d[c][m]['mean']:.1f} ({d[c][m]['sd']:.1f})" for c in conds) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "c04_robust_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
