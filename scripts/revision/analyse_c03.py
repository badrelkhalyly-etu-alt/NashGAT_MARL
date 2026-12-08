"""Re-analysis of c03_simulator_validation from the raw Colab files (commit 8035f7e).

    python scripts/revision/analyse_c03.py [--campaign results/revision/colab/c03_simulator_validation]

Scope: FROZEN-POLICY SIMULATOR TRANSFER. 15 policies (5 methods x 3 training seeds) were
trained in QueueSim (250 episodes) and each was evaluated, frozen, in QueueSim and in
CityFlow on the same 10 evaluation seeds (stochastic actions, common random numbers). This
says how a QueueSim-trained policy's measured quality transfers to CityFlow; it says nothing
about policies TRAINED in CityFlow (campaign c04, not executed yet).

Computed here, from cross_*.json only (no number is copied from summary.json):
  * per method: mean and SD over the 3 policies in each simulator, CityFlow-QueueSim offset;
  * Kendall tau between the method means in the two simulators, its exact permutation
    p-value (all 120 orderings of 5 methods) and three resampling distributions:
      A. the original c03 bootstrap (seeds resampled independently within each method,
         2000 draws, seed 0) -- reproduced to check the reported [0.6, 1.0];
      B. matched seed blocks: the same resampled seed indices for every method (training
         seed s of every method shares the environment seed s and the evaluation episodes);
         with 3 seeds there are only 3^3 = 27 equally likely resamples, enumerated exactly;
      C. independent within method, 20000 Monte Carlo draws;
    with n = 3 training runs per method any resampling interval is coarse and unreliable,
    so these are reported as distributions, not as confidence intervals;
  * policy-level agreement over the 15 policies (Kendall tau, Spearman rho, Pearson r);
  * every pairwise method difference in each simulator (Welch t interval, n = 3 + 3), and
    whether its sign is preserved;
  * whether the CityFlow-QueueSim offset depends on the method (one-way ANOVA, 5 x 3).
Writes results/revision/analysis/c03_analysis.json, c03_table.tex and the figure
results/revision/figures/c03_cross_sim.{pdf,png}.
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
NAMES = {"ippo": "IPPO", "mappo": "MAPPO", "gnn_mappo": "GNN-MAPPO", "nash_mappo": "Nash-MAPPO",
         "nashgat": "NashGAT-MARL"}
ORDER = ["ippo", "mappo", "gnn_mappo", "nash_mappo", "nashgat"]
COLORS = dict(zip(ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))  # validated categorical slots


def tau(x, y) -> float:
    return float(stats.kendalltau(x, y).statistic)


def load(camp: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(camp.glob("cross_*.json")):
        rows += json.loads(f.read_text())["rows"]
    d = pd.DataFrame(rows)
    d = d[(d["mode"] == "stochastic") & (d["trained_on"] == "queuesim")]
    assert (d["n_episodes"] == 10).all()
    return d.pivot_table(index=["method", "seed"], columns="eval_backend", values="avg_travel_time")


def analyse(P: pd.DataFrame) -> dict:
    meths = [m for m in ORDER if m in P.index.get_level_values(0)]
    seeds = sorted(set(P.index.get_level_values(1)))
    Q = np.array([[P.loc[(m, s), "queuesim"] for s in seeds] for m in meths])  # (M, S)
    C = np.array([[P.loc[(m, s), "cityflow"] for s in seeds] for m in meths])
    M, S = Q.shape
    out: dict = {"scope": "frozen QueueSim-trained policies evaluated in both simulators (not CityFlow training)",
                 "metric": "avg_travel_time (s), all generated vehicles, 10 stochastic evaluation episodes per policy",
                 "n_methods": M, "n_training_seeds": S, "methods": meths, "seeds": seeds}
    per = []
    rq, rc = stats.rankdata(Q.mean(1)), stats.rankdata(C.mean(1))
    for i, m in enumerate(meths):
        d = C[i] - Q[i]
        per.append({"method": m, "queuesim_mean": Q[i].mean(), "queuesim_sd": Q[i].std(ddof=1),
                    "cityflow_mean": C[i].mean(), "cityflow_sd": C[i].std(ddof=1),
                    "offset_mean": d.mean(), "offset_sd": d.std(ddof=1), "rank_queuesim": int(rq[i]),
                    "rank_cityflow": int(rc[i]), "queuesim_per_seed": Q[i].tolist(), "cityflow_per_seed": C[i].tolist()})
    out["per_method"] = per
    t_obs = tau(Q.mean(1), C.mean(1))
    perms = [tau(np.arange(M), np.array(p)) for p in itertools.permutations(range(M))]
    out["kendall_tau_method_means"] = t_obs
    out["exact_permutation_p_one_sided"] = float(np.mean([t >= t_obs - 1e-12 for t in perms]))
    out["n_discordant_pairs"] = int(round((1 - t_obs) / 2 * M * (M - 1) / 2))

    def dist(ts):
        ts = np.round(np.asarray(ts), 6)
        v, c = np.unique(ts, return_counts=True)
        return {"values": v.tolist(), "probabilities": (c / c.sum()).tolist(),
                "p2.5_p97.5": np.percentile(ts, [2.5, 97.5]).tolist(), "P(tau=1)": float(np.mean(ts == 1.0))}

    rng = np.random.default_rng(0)  # A: reproduce the c03 implementation (same RNG call order)
    ta = []
    for _ in range(2000):
        idx = {m: rng.integers(0, S, S) for m in range(M)}
        ta.append(tau([Q[m][idx[m]].mean() for m in range(M)], [C[m][idx[m]].mean() for m in range(M)]))
    out["resampling_A_original_independent"] = dist(ta)
    tb = [tau(Q[:, list(ix)].mean(1), C[:, list(ix)].mean(1)) for ix in itertools.product(range(S), repeat=S)]
    out["resampling_B_matched_seed_blocks_exact"] = dist(tb) | {"n_resamples": len(tb)}
    rng = np.random.default_rng(1)
    tc = []
    for _ in range(20000):
        ix = rng.integers(0, S, (M, S))
        tc.append(tau(np.take_along_axis(Q, ix, 1).mean(1), np.take_along_axis(C, ix, 1).mean(1)))
    out["resampling_C_independent_mc20000"] = dist(tc)
    q, c = Q.ravel(), C.ravel()
    out["policy_level"] = {"n_policies": len(q), "kendall_tau": tau(q, c),
                           "spearman_rho": float(stats.spearmanr(q, c).statistic),
                           "pearson_r": float(stats.pearsonr(q, c).statistic)}
    pairs = []
    for i, j in itertools.combinations(range(M), 2):
        row = {"a": meths[i], "b": meths[j]}
        for name, X in (("queuesim", Q), ("cityflow", C)):
            r = stats.ttest_ind(X[i], X[j], equal_var=False)
            ci = r.confidence_interval(0.95)
            row[name] = {"diff_a_minus_b": float(X[i].mean() - X[j].mean()), "welch_ci95": [ci.low, ci.high],
                         "p": float(r.pvalue)}
        row["sign_preserved"] = bool(np.sign(row["queuesim"]["diff_a_minus_b"]) ==
                                     np.sign(row["cityflow"]["diff_a_minus_b"]))
        pairs.append(row)
    out["pairwise"] = pairs
    off = C - Q
    out["offset_anova"] = {"F": float(stats.f_oneway(*off).statistic), "p": float(stats.f_oneway(*off).pvalue),
                           "offset_mean_all": float(off.mean())}
    return out


def table(r: dict) -> str:
    L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Method & QueueSim ATT (s) & CityFlow ATT (s) & Offset (s) & Rank QS & Rank CF \\", r"\midrule"]
    for p in r["per_method"]:
        L.append(f"{NAMES[p['method']]} & {p['queuesim_mean']:.1f} $\\pm$ {p['queuesim_sd']:.1f} & "
                 f"{p['cityflow_mean']:.1f} $\\pm$ {p['cityflow_sd']:.1f} & {p['offset_mean']:.1f} $\\pm$ "
                 f"{p['offset_sd']:.1f} & {p['rank_queuesim']} & {p['rank_cityflow']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def counts(camp: Path) -> dict:
    """R2-10: completed trips, mean halting vehicles and entry backlog per method and simulator
    (stochastic evaluation, 10 paired episodes per policy; mean and SD over the three policies)."""
    rows = []
    for f in sorted(camp.glob("cross_*.json")):
        rows += json.loads(f.read_text())["rows"]
    d = pd.DataFrame(rows)
    d = d[(d["mode"] == "stochastic") & (d["trained_on"] == "queuesim")]
    out = {}
    for m in ORDER:
        for b in ("queuesim", "cityflow"):
            x = d[(d["method"] == m) & (d["eval_backend"] == b)]
            out[f"{m}/{b}"] = {k: {"mean": float(x[k].mean()), "sd": float(x[k].std(ddof=1)), "n": int(len(x))}
                               for k in ("n_completed", "mean_halting", "n_entry_backlog")}
    return out


def counts_table(c: dict) -> str:
    L = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{Completed trips} & \multicolumn{2}{c}{Mean halting vehicles} \\",
         r"Method & QueueSim & CityFlow & QueueSim & CityFlow \\", r"\midrule"]
    pm = r" $\pm$ "
    for m in ORDER:
        q, f = c[f"{m}/queuesim"], c[f"{m}/cityflow"]
        cells = [f"{x[k]['mean']:.1f}{pm}{x[k]['sd']:.1f}" for k in ("n_completed", "mean_halting") for x in (q, f)]
        L.append(" & ".join([NAMES[m], *cells]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"



def figure(r: dict, stem: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8a8a", "axes.labelcolor": "#2b2b2b", "xtick.color": "#5a5a5a",
                         "ytick.color": "#5a5a5a"})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
    for p in r["per_method"]:
        col = COLORS[p["method"]]
        a1.scatter(p["queuesim_per_seed"], p["cityflow_per_seed"], s=22, color=col, edgecolor="white",
                   linewidth=1.2, zorder=3, label=NAMES[p["method"]])
        a1.scatter([p["queuesim_mean"]], [p["cityflow_mean"]], s=60, marker="D", facecolor="white", edgecolor=col,
                   linewidth=1.6, zorder=4)
    lo = min(min(p["queuesim_per_seed"]) for p in r["per_method"]) - 3
    hi = max(max(p["queuesim_per_seed"]) for p in r["per_method"]) + 3
    a1.plot([lo, hi], [lo + r["offset_anova"]["offset_mean_all"]] * 1 + [hi + r["offset_anova"]["offset_mean_all"]],
            color="#b0b0b0", lw=1, ls="--", zorder=1)
    a1.set_xlabel("QueueSim average travel time (s)")
    a1.set_ylabel("CityFlow average travel time (s)")
    a1.set_title("(a) 15 frozen policies (diamond: method mean)", loc="left", fontsize=8)
    a1.grid(color="#ececec", lw=0.6)
    a1.legend(frameon=False, fontsize=7, loc="upper left")
    for p in r["per_method"]:  # slopegraph of method means (rank 1 = shortest travel time)
        col = COLORS[p["method"]]
        a2.plot([0, 1], [p["queuesim_mean"] - 0, p["cityflow_mean"] - r["offset_anova"]["offset_mean_all"]],
                color=col, lw=2, marker="o", ms=5, mec="white", mew=1)
        a2.text(1.06, p["cityflow_mean"] - r["offset_anova"]["offset_mean_all"],
                f"{NAMES[p['method']]} ({p['rank_cityflow']})", va="center", fontsize=7, color="#2b2b2b")
        a2.text(-0.06, p["queuesim_mean"], f"({p['rank_queuesim']})", va="center", ha="right", fontsize=7,
                color="#2b2b2b")
    a2.set_xticks([0, 1], ["QueueSim", "CityFlow\n(minus mean offset)"])
    a2.set_xlim(-0.35, 1.9)
    a2.set_ylabel("method mean ATT (s)")
    a2.set_title(f"(b) ranks, Kendall $\\tau$ = {r['kendall_tau_method_means']:.1f}", loc="left", fontsize=8)
    a2.grid(axis="y", color="#ececec", lw=0.6)
    fig.tight_layout()
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default=str(ROOT / "results/revision/colab/c03_simulator_validation"))
    ap.add_argument("--out", default=str(ROOT / "results/revision/analysis"))
    ap.add_argument("--fig", default=str(ROOT / "results/revision/figures/c03_cross_sim"))
    a = ap.parse_args()
    r = analyse(load(Path(a.campaign)))
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "c03_analysis.json").write_text(json.dumps(r, indent=1, default=float))
    (o / "c03_table.tex").write_text(table(r))
    c = counts(Path(a.campaign))
    (o / "c03_counts.json").write_text(json.dumps(c, indent=1))
    (o / "c03_counts_table.tex").write_text(counts_table(c))
    figure(r, Path(a.fig))
    print(json.dumps({k: r[k] for k in ("kendall_tau_method_means", "exact_permutation_p_one_sided",
                                        "policy_level", "offset_anova")}, indent=1))
    for k in ("resampling_A_original_independent", "resampling_B_matched_seed_blocks_exact",
              "resampling_C_independent_mc20000"):
        print(k, r[k])


if __name__ == "__main__":
    main()
