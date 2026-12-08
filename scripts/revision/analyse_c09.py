"""Audit and exploratory analysis of c09_conflict (commit 128ae4c), following revision/C09_ANALYSIS_PLAN.md.

    python scripts/revision/analyse_c09.py

No simulation. Reads the imported campaign and the c04/c06 results of the same commit, writes
results/revision/analysis/c09_analysis.json, c09_table.tex and results/revision/figures/c09_conflict.{pdf,png}.

Plan (fixed 2026-12-07, before the run): exploratory, 95 % intervals only, no Holm family; unit = training run;
primary exploitability = raw best-response sum; clipped sum secondary. Quantities added after the data were seen
are marked "post_hoc" in the output (the difference-in-differences of the gap to MAPPO, requested when the
preliminary results were reported).
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
COLAB = ROOT / "results/revision/colab/commit_128ae4c022"
CAMP = COLAB / "c09_conflict"
C04 = COLAB / "c04_cityflow_main/runs"
C06 = COLAB / "c06_full_br"
OUT = ROOT / "results/revision/analysis"
FIG = ROOT / "results/revision/figures"
COMMIT = "128ae4c022a4c14313676ca47ef672388c274d5b"
MODULE = "a48c34761fd89c97f6f904cbc91430a4ccf9f49da5b0595c6901a74937c5a143"
METHODS = ["ippo", "mappo", "nashgat", "mix_mappo"]
LABEL = {"ippo": "IPPO", "mappo": "MAPPO", "nashgat": "NashGAT-MARL", "mix_mappo": "Mix-MAPPO"}
SEEDS = list(range(5))
N_AGENTS = 12
MARGIN = 5.0
B = 2000
# configuration keys allowed to differ from c04 (protocol section 9 and the run label/output directory)
ALLOWED_DIFF = {"args.env_set", "args.out", "env.demand_scale", "env.departure_jitter", "args.skip_robustness",
                "args.robust_eval_episodes", "algo.name", "args.tag", "identity.config_sha256"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def jl(p: Path):
    return json.loads(p.read_text())


def flat(x: dict, p: str = "") -> dict:
    o = {}
    for k, v in x.items():
        if isinstance(v, dict):
            o.update(flat(v, p + k + "."))
        else:
            o[p + k] = v
    return o


def tci(x) -> list[float]:
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


def welch(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    d = a.mean() - b.mean()
    h = stats.t.ppf(0.975, df) * se
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    g = d / sp * (1 - 3 / (4 * (len(a) + len(b)) - 9)) if sp > 0 else float("nan")
    p_lo = stats.ttest_ind(a + MARGIN, b, equal_var=False, alternative="greater").pvalue
    p_hi = stats.ttest_ind(a - MARGIN, b, equal_var=False, alternative="less").pvalue
    return {"diff": float(d), "ci95": [float(d - h), float(d + h)], "df": float(df), "hedges_g": float(g),
            "p_welch": float(stats.ttest_ind(a, b, equal_var=False).pvalue), "tost_p": float(max(p_lo, p_hi))}


def did(a9, b9, a4, b4) -> dict:
    """(a9 - b9) - (a4 - b4) for four independent groups of runs; Welch-Satterthwaite interval."""
    g = [np.asarray(x, float) for x in (a9, b9, a4, b4)]
    v = [x.var(ddof=1) / len(x) for x in g]
    d = (g[0].mean() - g[1].mean()) - (g[2].mean() - g[3].mean())
    se = np.sqrt(sum(v))
    df = sum(v) ** 2 / sum(vi ** 2 / (len(x) - 1) for vi, x in zip(v, g))
    h = stats.t.ppf(0.975, df) * se
    return {"did": float(d), "ci95": [float(d - h), float(d + h)], "df": float(df)}


def gini(x) -> float:
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())) if x.sum() > 0 else 0.0


def spearman_boot(x, y, seed: int = 0) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    r = stats.spearmanr(x, y).statistic
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x))
        if len(set(x[i])) > 1 and len(set(y[i])) > 1:
            bs.append(stats.spearmanr(x[i], y[i]).statistic)
    return {"rho": float(r), "ci95_boot": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n": len(x)}


# ------------------------------------------------------------------------------------------- audit
def audit() -> dict:
    a: dict = {"checks": {}, "problems": []}
    man = jl(CAMP / "MANIFEST.json")
    bad = [f for f, h in man["files"].items() if not (CAMP / f).exists() or sha(CAMP / f) != (h if isinstance(h, str) else h["sha256"])]
    a["checks"].update(manifest_files=len(man["files"]), manifest_mismatch=bad, manifest_commit=man["git_commit"],
                       manifest_dirty=man["git_dirty"], python=man["python"])
    st = jl(CAMP / "CAMPAIGN_STATUS.json")
    a["checks"]["campaign_status"] = st["counts"] | {"commit": st["commit"], "complete": st["complete"]}
    if st["counts"] != {"jobs": 40, "complete": 40, "failed": 0, "blocked": 0, "pending": 0} or st["commit"] != COMMIT:
        a["problems"].append("campaign status")
    n_out = n_mark = n_cfg = n_src = n_br = 0
    sched: dict = {}
    for m in METHODS:
        for s in SEEDS:
            d = CAMP / "runs" / f"{m}_dx1.5" / f"seed{s}"
            done = jl(d / "DONE.json")
            idn = done["identity"]
            if idn["commit"] != COMMIT or idn["dirty"] or idn["simulator"] != {"cityflow_variant": "deterministic-v1",
                                                                                  "cityflow_module_sha256": MODULE}:
                a["problems"].append(f"{m}/s{s}: run identity")
            if done["episodes"] != 250 or done["eval_protocol"] != "crn":
                a["problems"].append(f"{m}/s{s}: episodes/protocol")
            for f, h in done["outputs"].items():
                if sha(d / f) == h:
                    n_out += 1
                else:
                    a["problems"].append(f"{m}/s{s}/{f}: hash")
            mk = jl(CAMP / "markers" / f"cityflow_{m}_dx1.5_s{s}.json")
            n_mark += mk["rc"] == 0 and mk["commit"] == COMMIT and mk["output_sha256"] == sha(d / "DONE.json")
            fa, fb = flat(jl(d / "config.json")), flat(jl(C04 / m / f"seed{s}" / "config.json"))
            diff = {k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}
            ok = diff <= ALLOWED_DIFF and fa.get("env.demand_scale") == 1.5 and fa.get("env.departure_jitter") == 30
            n_cfg += ok
            if not ok:
                a["problems"].append(f"{m}/s{s}: config differs from c04 in {sorted(diff - ALLOWED_DIFF)}")
            ev = jl(d / "eval.json")["nominal_stochastic"]
            if float(ev["conservation_ok"]) != 1.0 or float(ev["schedule_mismatch"]) != 0.0 or ev["n_episodes"] != 20:
                a["problems"].append(f"{m}/s{s}: conservation/schedule/episodes")
            sched.setdefault(s, set()).add(ev["n_scheduled_total"])
            # best response bound to this model
            bd = CAMP / "br" / m / f"seed{s}"
            bdone, nc, bs = jl(bd / "DONE.json"), jl(bd / "nashconv.json"), jl(bd / "br_state.json")
            for f, h in bdone["outputs"].items():
                if sha(bd / f) == h:
                    n_out += 1
                else:
                    a["problems"].append(f"br {m}/s{s}/{f}: hash")
            mk = jl(CAMP / "markers" / f"br_{m}_s{s}.json")
            n_mark += mk["rc"] == 0 and mk["commit"] == COMMIT and mk["output_sha256"] == sha(bd / "DONE.json")
            bi = bdone["identity"]
            ok = (bi["model_sha256"] == nc["source_model_sha256"] == done["outputs"]["model.pt"] == sha(d / "model.pt")
                  and bi["source_identity"]["config_sha256"] == idn["config_sha256"]
                  and nc["source_run"].endswith(f"c09_conflict/runs/{m}_dx1.5/seed{s}") and bi["commit"] == COMMIT)
            n_src += ok
            if not ok:
                a["problems"].append(f"br {m}/s{s}: not bound to its c09 model")
            per = {r["agent"]: r for r in nc["per_agent"]}
            g = np.array([per[k]["gain"] for k in range(N_AGENTS)])
            ok = (sorted(per) == list(range(N_AGENTS)) and sorted(map(int, bs["agents_done"])) == list(range(N_AGENTS))
                  and (nc["br_episodes"], nc["eval_episodes"], nc["n_agents_total"], nc["protocol"], nc["dev_seed_offset"])
                  == (20, 20, 12, "network_br_v1", 0) and nc["eval_seeds"] == list(range(50000, 50020))
                  and np.isclose(g.sum(), nc["sum_gain_raw"]) and np.isclose(np.maximum(g, 0).sum(), nc["sum_gain_clipped"])
                  and all(len(per[k]["train_curve"]) == 20 for k in per))
            n_br += ok
            if not ok:
                a["problems"].append(f"br {m}/s{s}: protocol or sums")
    a["checks"].update(output_hashes_verified=n_out, markers_verified=n_mark, configs_equal_to_c04_except_demand=n_cfg,
                       br_bound_to_own_model=n_src, br_records_consistent=n_br, agent_best_responses=20 * N_AGENTS,
                       scheduled_vehicles_by_seed={s: sorted(v) for s, v in sched.items()})
    # The frozen code draws the x1.5/jitter demand once per environment, from cfg.seed = the run seed, and never
    # rebuilds it (env.reset() is called without a seed). Each seed index therefore has one demand realisation,
    # shared by the four methods, their evaluation and their best response (load_run rebuilds it from the same seed).
    if any(len(v) != 1 for v in sched.values()):
        a["problems"].append("methods of one seed saw different scheduled vehicles")
    a["ok"] = not a["problems"] and not bad
    return a


# ------------------------------------------------------------------------------------------- data
def load() -> dict:
    D: dict = {}
    for m in METHODS:
        r = D[m] = {k: [] for k in ("att9", "att4", "thr9", "thr4", "backlog9", "spill9", "spill4", "occ9", "jsum9",
                                    "worst9", "spread9", "gini9", "worst4", "gini4", "comm9", "comm4", "raw9", "clip9",
                                    "ci0_9", "raw6", "clip6", "conv_last25_minus_prev25", "train_h", "br_h", "se_raw9")}
        for s in SEEDS:
            e9 = jl(CAMP / "runs" / f"{m}_dx1.5" / f"seed{s}" / "eval.json")["nominal_stochastic"]
            e4 = jl(C04 / m / f"seed{s}" / "eval.json")["nominal_stochastic"]
            n9 = jl(CAMP / "br" / m / f"seed{s}" / "nashconv.json")
            n6 = jl(C06 / m / f"seed{s}" / "nashconv.json")
            r["att9"].append(e9["avg_travel_time"]); r["att4"].append(e4["avg_travel_time"])
            r["thr9"].append(e9["throughput"]); r["thr4"].append(e4["throughput"])
            r["backlog9"].append(e9["n_entry_backlog"]); r["spill9"].append(e9["spillback_frac"]); r["spill4"].append(e4["spillback_frac"])
            r["occ9"].append(e9["max_occupancy"]); r["jsum9"].append(e9["J_sum"])
            q9, q4 = -np.asarray(e9["J_per_agent"], float), -np.asarray(e4["J_per_agent"], float)
            r["worst9"].append(float(-q9.max())); r["spread9"].append(float(q9.max() - q9.min())); r["gini9"].append(gini(q9))
            r["worst4"].append(float(-q4.max())); r["gini4"].append(gini(q4))
            r["comm9"].append(e9["comm_per_agent_step"]); r["comm4"].append(e4["comm_per_agent_step"])
            r["raw9"].append(n9["sum_gain_raw"]); r["clip9"].append(n9["sum_gain_clipped"]); r["ci0_9"].append(n9["n_agents_ci_above_zero"])
            r["se_raw9"].append(n9["sum_gain_raw_se_indep"])
            r["raw6"].append(n6["sum_gain_raw"]); r["clip6"].append(n6["sum_gain_clipped"])
            with open(CAMP / "runs" / f"{m}_dx1.5" / f"seed{s}" / "history.csv") as f:
                att = [float(x["att_all"]) for x in csv.DictReader(f)]
            r["conv_last25_minus_prev25"].append(float(np.mean(att[-25:]) - np.mean(att[-50:-25])))
            r["train_h"].append(jl(CAMP / "runs" / f"{m}_dx1.5" / f"seed{s}" / "DONE.json")["timings_s"]["train_s"] / 3600)
            r["br_h"].append(n9["time_s"] / 3600)
    return D


def analyse(D: dict) -> dict:
    o: dict = {"plan": "revision/C09_ANALYSIS_PLAN.md (2026-12-07, before the run)", "status": "exploratory",
               "unit": "training run (5 per method); 95 % t / Welch intervals; no multiplicity correction"}
    o["per_method"] = {m: {k: {"mean": float(np.mean(v)), "ci95": tci(v) if np.std(v) > 0 else [float(v[0])] * 2,
                               "values": [float(x) for x in v]} for k, v in D[m].items()} for m in METHODS}
    cmp = {}
    for k in ("att9", "raw9", "clip9", "thr9", "worst9", "gini9", "spill9"):
        cmp[k] = {o_: welch(D["nashgat"][k], D[o_][k]) for o_ in METHODS if o_ != "nashgat"}
    o["nashgat_minus_other_c09"] = cmp
    o["nashgat_minus_other_c04_seeds0_4"] = {k: {o_: welch(D["nashgat"][k], D[o_][k]) for o_ in METHODS if o_ != "nashgat"}
                                              for k in ("att4", "raw6", "clip6")}
    o["change_from_nominal"] = {m: {"att": welch(D[m]["att9"], D[m]["att4"]), "raw_br": welch(D[m]["raw9"], D[m]["raw6"]),
                                    "clip_br": welch(D[m]["clip9"], D[m]["clip6"])} for m in METHODS}
    # post hoc (requested after the preliminary results): does the gap to each method change from nominal to x1.5?
    o["post_hoc_did_nashgat_minus_other"] = {
        k: {o_: did(D["nashgat"][a9], D[o_][a9], D["nashgat"][a4], D[o_][a4]) for o_ in METHODS if o_ != "nashgat"}
        for k, (a9, a4) in {"att": ("att9", "att4"), "raw_br": ("raw9", "raw6"), "clip_br": ("clip9", "clip6")}.items()}
    rel = {}
    for tag, (k9, k4) in {"att": ("att9", "att4"), "clip_br": ("clip9", "clip6"), "raw_br": ("raw9", "raw6")}.items():
        rel[tag] = {}
        for c, k in (("x1.5", k9), ("nominal", k4)):
            mp, ng, mx = (np.mean(D[x][k]) for x in ("mappo", "nashgat", "mix_mappo"))
            rel[tag][c] = {"nashgat_vs_mappo_pct": float(100 * (mp - ng) / mp) if mp else None,
                           "share_of_mappo_to_mixmappo_gap_closed": float((mp - ng) / (mp - mx)) if mp != mx else None}
    o["post_hoc_relative"] = rel
    x9 = [v for m in METHODS for v in D[m]["att9"]]
    y9 = [v for m in METHODS for v in D[m]["raw9"]]
    x4 = [v for m in METHODS for v in D[m]["att4"]]
    y4 = [v for m in METHODS for v in D[m]["raw6"]]
    o["welfare_stability"] = {"c09_att_vs_raw_br": spearman_boot(x9, y9), "c04_c06_same_methods_seeds": spearman_boot(x4, y4)}
    # reading rules of the plan, section 4
    a_mp, a_mx = cmp["att9"]["mappo"]["ci95"], cmp["att9"]["mix_mappo"]["ci95"]
    r_mp, r_mx = cmp["raw9"]["mappo"]["ci95"], cmp["raw9"]["mix_mappo"]["ci95"]
    o["reading"] = {
        "att_better_than_mappo_practical": a_mp[1] < -MARGIN, "att_better_than_mixmappo_practical": a_mx[1] < -MARGIN,
        "raw_br_lower_than_mappo": r_mp[1] < 0, "raw_br_lower_than_mixmappo": r_mx[1] < 0,
        "specific_benefit_under_rule": (a_mp[1] < -MARGIN and a_mx[1] < -MARGIN) or (r_mp[1] < 0 and r_mx[1] < 0)}
    o["operations"] = {"train_process_h": float(sum(sum(D[m]["train_h"]) for m in METHODS)),
                       "br_process_h": float(sum(sum(D[m]["br_h"]) for m in METHODS))}
    return o


# ------------------------------------------------------------------------------------------- outputs
def write_table(o: dict) -> None:
    P = o["per_method"]

    def f(m, k, d=1):
        v = P[m][k]
        return f"{v['mean']:.{d}f} [{v['ci95'][0]:.{d}f}, {v['ci95'][1]:.{d}f}]"

    rows = []
    for m in ["ippo", "mix_mappo", "nashgat", "mappo"]:
        rows.append(f"{LABEL[m]} & {f(m, 'att9')} & {P[m]['att4']['mean']:.1f} & {f(m, 'raw9')} & {P[m]['clip9']['mean']:.1f} & "
                    f"{P[m]['raw6']['mean']:.1f} & {f(m, 'worst9', 0)} & {P[m]['gini9']['mean']:.3f} \\\\")
    import re

    rows = [re.sub(r"(?<![\w])-(?=\d)", "$-$", r) for r in rows]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "c09_table.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_figure(o: dict, D: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    col = {"nashgat": "#00b894", "ippo": "#257de0", "mappo": "#f47230", "mix_mappo": "#8a63d2"}
    mk = {"nashgat": "^", "ippo": "o", "mappo": "s", "mix_mappo": "D"}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    order = ["ippo", "mix_mappo", "nashgat", "mappo"]
    for j, m in enumerate(order):
        for i, (k, lab) in enumerate((("att4", "nominal (c04)"), ("att9", r"$\times1.5$ demand (c09)"))):
            v = D[m][k]
            x = j + (i - 0.5) * 0.32
            axs[0].scatter(np.full(len(v), x), v, s=10, color=col[m], alpha=0.45 if i == 0 else 0.9, lw=0, zorder=2)
            c = tci(v)
            axs[0].errorbar(x, np.mean(v), yerr=[[np.mean(v) - c[0]], [c[1] - np.mean(v)]], fmt=mk[m], ms=5,
                            color=col[m], mfc="white" if i == 0 else col[m], capsize=2, lw=1, zorder=3)
    axs[0].set_xticks(range(4), [LABEL[m] for m in order], fontsize=7)
    axs[0].set_ylabel("ATT (s); open: nominal, filled: x1.5")
    axs[0].set_title("(a) Travel time, 5 runs per method (mean, 95% CI)", fontsize=8)
    for m in order:
        axs[1].scatter(D[m]["att4"], D[m]["raw6"], marker=mk[m], s=22, facecolors="white", edgecolors=col[m], lw=1, zorder=2)
        axs[1].scatter(D[m]["att9"], D[m]["raw9"], marker=mk[m], s=24, color=col[m], edgecolors="white", lw=0.5,
                       label=LABEL[m], zorder=3)
    axs[1].axhline(0, color="#999999", lw=0.7, zorder=1)
    axs[1].set_xlabel("ATT (s)")
    axs[1].set_ylabel("raw best-response sum (budget 20)")
    axs[1].set_title("(b) Exploitability vs travel time, per model", fontsize=8)
    for ax in axs:
        ax.grid(color="#e5e5e5", lw=0.6)
    h, lab = axs[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "c09_conflict.pdf")
    fig.savefig(FIG / "c09_conflict.png", dpi=200)


def main() -> None:
    a = audit()
    D = load()
    o = analyse(D)
    o["audit"] = a
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "c09_analysis.json").write_text(json.dumps(o, indent=1), encoding="utf-8")
    write_table(o)
    write_figure(o, D)
    print(json.dumps({"audit_ok": a["ok"], "problems": a["problems"], "checks": a["checks"], "reading": o["reading"]}, indent=1))
    if not a["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
