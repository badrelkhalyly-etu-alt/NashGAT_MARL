"""Audit and analysis of c06_full_br (commit 128ae4c) following the frozen protocol v1.1, sections 4 and 6.

    python scripts/revision/analyse_c06.py [--c04-zip PATH]

Outputs: results/revision/analysis/c06_analysis.json, c06_audit.json and LaTeX tables in
results/revision/analysis/ (copied to latex/tables/). Every test, family, margin, resampling count and
seed is the one fixed in revision/EXPERIMENTAL_PROTOCOL.md (v1.1); nothing is tuned on the results.

Unit of analysis: the training run (c04 seed). Agents and evaluation episodes are never treated as
independent replicates: per-run statistics (the sum over the 12 agents) are computed first, and
between-method tests use the 10 per-run values of each method.

Confirmatory (protocol section 6):
  * statistic: S = sum_k delta_k (raw sum of the 12 paired best-response gains of one run);
  * F2 (exploitability part): Nash-MAPPO vs mix_mappo and NashGAT-MARL vs mix_gat_mappo, Welch on per-seed
    S, Holm over the 2 comparisons (the ATT part of F2 is in c04_analysis.json); Holm over all 4 F2 tests
    (ATT and S) is reported as a sensitivity analysis;
  * F3: S between the methods of RQ1. "Between the methods" is read as all 21 pairs, Holm over 21 (the
    stricter family); NashGAT-MARL vs the 6 others, Holm over 6 (the F1 structure), is a sensitivity
    analysis;
  * Mann-Whitney U as sensitivity; Hedges' g with percentile bootstrap CI (10,000, seed 0);
  * equivalence only through TOST with margin +-0.5 per agent, i.e. +-6 on S (12 agents).
Secondary / exploratory (labelled): clipped sums (biased upwards), number of agents whose interval lies
above / below zero, per-agent analysis, intersection types, the submitted subset {0, 1, 5},
externalities, relation to welfare (ATT and team return), cost per agent, operational recovery.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import sys
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
COLAB = ROOT / "results/revision/colab/commit_128ae4c022"
CAMP = COLAB / "c06_full_br"
C04 = COLAB / "c04_cityflow_main"
OUT = ROOT / "results/revision/analysis"
COMMIT = "128ae4c022a4c14313676ca47ef672388c274d5b"
MODULE = "a48c34761fd89c97f6f904cbc91430a4ccf9f49da5b0595c6901a74937c5a143"
WHEEL = "59d87f03b8b24b36bc3d062e6c3fbfb7db57972a5347afa8ae5559ef3b47a791"
METHODS = ["ippo", "mappo", "gnn_mappo", "nash_mappo", "nashgat", "mix_mappo", "mix_gat_mappo"]
LABEL = {"ippo": "IPPO", "mappo": "MAPPO", "gnn_mappo": "GNN-MAPPO", "nash_mappo": "Nash-MAPPO",
         "nashgat": "NashGAT-MARL", "mix_mappo": "Mix-MAPPO", "mix_gat_mappo": "Mix-GAT-MAPPO"}
SEEDS = list(range(10))
N_AGENTS, B, MARGIN_PER_AGENT = 12, 10_000, 0.5
MARGIN = MARGIN_PER_AGENT * N_AGENTS
SUBSET = [0, 1, 5]  # agents of the submitted best-response protocol


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def holm(p):
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def hedges_g(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return float((np.mean(a) - np.mean(b)) / sp * (1 - 3 / (4 * (na + nb) - 9)))


def compare(a, b, rng, margin=MARGIN):
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = stats.ttest_ind(a, b, equal_var=False)
    ci = r.confidence_interval(0.95)
    gs = [hedges_g(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(B)]
    p_lo = stats.ttest_ind(a + margin, b, equal_var=False, alternative="greater").pvalue
    p_hi = stats.ttest_ind(a - margin, b, equal_var=False, alternative="less").pvalue
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()), "diff_a_minus_b": float(a.mean() - b.mean()),
            "welch_t": float(r.statistic), "welch_df": float(r.df), "welch_ci95": [float(ci.low), float(ci.high)],
            "p_welch": float(r.pvalue),
            "p_mannwhitney": float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue),
            "hedges_g": hedges_g(a, b), "hedges_g_boot_ci95": np.percentile(gs, [2.5, 97.5]).tolist(),
            f"p_tost_margin{margin:g}": float(max(p_lo, p_hi))}


def tci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


def intersection_types():
    from nashgat.envs.roadnet import load_roadnet
    net = load_roadnet(ROOT / "data/raw/colight/data/Jinan/3_4/roadnet_3_4.json")
    deg = Counter(j for _, j, _ in net.neighbour_edges())
    name = {2: "corner", 3: "edge", 4: "interior"}
    return {k: {"id": a, "neighbours": deg[k], "type": name[deg[k]]} for k, a in enumerate(net.agents)}


# --------------------------------------------------------------------------------------- audit
def audit(c04_zip: Path | None) -> dict:
    a: dict = {"checks": {}, "problems": []}
    man = json.loads((CAMP / "MANIFEST.json").read_text())
    files = man["files"] if "files" in man else man
    bad = [f for f, h in files.items() if sha(CAMP / f) != (h if isinstance(h, str) else h["sha256"])]
    a["checks"]["manifest_files"] = len(files)
    a["checks"]["manifest_mismatch"] = bad
    st = json.loads((CAMP / "CAMPAIGN_STATUS.json").read_text())
    a["checks"]["campaign_status"] = st["counts"] | {"commit": st["commit"], "updated_utc": st["updated_utc"]}
    c04_model = {}
    if c04_zip is not None and c04_zip.exists():
        with zipfile.ZipFile(c04_zip) as z:
            for n in z.namelist():
                m = re.search(r"runs/([a-z_]+)/seed(\d+)/model\.pt$", n)
                if m:
                    c04_model[(m[1], int(m[2]))] = hashlib.sha256(z.read(n)).hexdigest()
    a["checks"]["c04_zip"] = str(c04_zip.name) if c04_zip else None
    n_out = n_marker = n_model = n_state = 0
    seeds_ref = None
    for m in METHODS:
        for s in SEEDS:
            d = CAMP / m / f"seed{s}"
            done = json.loads((d / "DONE.json").read_text())
            nc = json.loads((d / "nashconv.json").read_text())
            bs = json.loads((d / "br_state.json").read_text())
            idn = done["identity"]
            for f, h in done["outputs"].items():
                if sha(d / f) != h:
                    a["problems"].append(f"{m}/seed{s}/{f}: output hash mismatch")
                else:
                    n_out += 1
            mk = json.loads((CAMP / "markers" / f"br_{m}_s{s}.json").read_text())
            if mk["rc"] == 0 and mk["commit"] == COMMIT and mk["output_sha256"] == sha(d / "DONE.json"):
                n_marker += 1
            else:
                a["problems"].append(f"marker br_{m}_s{s}")
            if idn["commit"] != COMMIT or idn["source_identity"]["commit"] != COMMIT \
                    or idn["source_identity"]["dirty"] or idn["source_identity"]["simulator"] != {
                        "cityflow_variant": "deterministic-v1", "cityflow_module_sha256": MODULE}:
                a["problems"].append(f"{m}/seed{s}: identity")
            c04done = json.loads((C04 / "runs" / m / f"seed{s}" / "DONE.json").read_text())
            ok = idn["model_sha256"] == nc["source_model_sha256"] == c04done["outputs"]["model.pt"]
            if c04_model:
                ok = ok and c04_model.get((m, s)) == idn["model_sha256"]
            n_model += ok
            if not ok:
                a["problems"].append(f"{m}/seed{s}: source model hash")
            per = {r["agent"]: r for r in nc["per_agent"]}
            ok = (sorted(per) == list(range(N_AGENTS)) and sorted(map(int, bs["agents_done"])) == list(range(N_AGENTS))
                  and all(bs["agents_done"][str(k)] == per[k] for k in per))
            n_state += ok
            if not ok:
                a["problems"].append(f"{m}/seed{s}: br_state vs nashconv")
            if (nc["br_episodes"], nc["eval_episodes"], nc["n_agents_total"], nc["protocol"], nc["dev_seed_offset"]) \
                    != (20, 20, 12, "network_br_v1", 0):
                a["problems"].append(f"{m}/seed{s}: protocol parameters")
            seeds_ref = seeds_ref or nc["eval_seeds"]
            if nc["eval_seeds"] != seeds_ref or seeds_ref != list(range(50000, 50020)):
                a["problems"].append(f"{m}/seed{s}: evaluation seeds")
            g = np.array([per[k]["gain"] for k in range(N_AGENTS)])
            if not (np.isclose(g.sum(), nc["sum_gain_raw"]) and np.isclose(np.maximum(g, 0).sum(), nc["sum_gain_clipped"])):
                a["problems"].append(f"{m}/seed{s}: sums do not recompute")
            if any(len(per[k]["train_curve"]) != 20 for k in per):
                a["problems"].append(f"{m}/seed{s}: training curve length")
    a["checks"].update(run_output_hashes_verified=n_out, markers_verified=n_marker, source_models_verified=n_model,
                       c04_model_pt_hashed_from_zip=len(c04_model), br_state_consistent=n_state,
                       agent_records=70 * N_AGENTS)
    sess = sorted((COLAB / "session_logs").glob("2026-12-03T201322Z"))[0]
    cm = json.loads((sess / "cityflow_module.json").read_text())
    whl = sha(next(sess.glob("*.whl")))
    store = ROOT / "artifacts/cityflow/sha256" / WHEEL / "CityFlow-0.1-cp312-cp312-linux_x86_64.whl"
    build_log = next(sess.glob("cityflow_build_*.log")).read_text(errors="replace")
    a["checks"]["simulator"] = {"module_sha256": cm["module_sha256"], "module_matches_validated": cm["module_sha256"] == MODULE,
                                "session_wheel_sha256": whl, "wheel_matches_content_addressed_store": whl == WHEEL == sha(store),
                                "wheel_reused_from_cache_not_recompiled": "wheel from cache" in build_log}
    a["ok"] = not a["problems"] and not bad
    return a


# ------------------------------------------------------------------------------- operations
def operations() -> dict:
    starts, rows = {}, []
    for f in sorted((CAMP / "logs").glob("br_*.log")):
        t = f.read_text(errors="replace")
        starts[f.stem] = re.findall(r"^=== start (\S+)", t, re.M)
    first = min(min(v) for v in starts.values() if v)
    st = json.loads((CAMP / "CAMPAIGN_STATUS.json").read_text())["updated_utc"]
    parse = lambda x: datetime.fromisoformat(x.replace("Z", "+00:00"))
    tr, ev, base, tot, sess = [], [], [], [], []
    for m in METHODS:
        for s in SEEDS:
            nc = json.loads((CAMP / m / f"seed{s}" / "nashconv.json").read_text())
            tr += [r["train_s"] for r in nc["per_agent"]]
            ev += [r["eval_s"] for r in nc["per_agent"]]
            base.append(nc["base_eval_s"])
            tot.append(nc["time_s"])
            sess.append(nc["time_s_this_session"])
            rows.append({"method": m, "seed": s, "time_s": nc["time_s"], "starts": len(starts[f"br_{m}_s{s}"])})
    multi = {k: len(v) for k, v in starts.items() if len(v) > 1}
    tr, ev = np.array(tr), np.array(ev)
    per_ep = (tr + ev) / 40  # 20 deviation-training + 20 evaluation episodes per agent
    return {"first_start_utc": first, "final_status_utc": st,
            "elapsed_h": (parse(st) - parse(first)).total_seconds() / 3600,
            "jobs_with_multiple_starts": multi, "n_jobs_with_multiple_starts": len(multi),
            "sum_job_time_h": float(np.sum(tot) / 3600),
            "median_job_time_h": float(np.median(tot) / 3600),
            "per_agent_train_s_median": float(np.median(tr)), "per_agent_eval_s_median": float(np.median(ev)),
            "per_agent_total_s_median": float(np.median(tr + ev)), "per_agent_total_s_p90": float(np.percentile(tr + ev, 90)),
            "s_per_episode_median": float(np.median(per_ep)),
            "train_s_per_episode_median": float(np.median(tr / 20)), "eval_s_per_episode_median": float(np.median(ev / 20)),
            "baseline_eval_s_median": float(np.median(base)),
            "by_method_job_h": {m: float(np.median([r["time_s"] for r in rows if r["method"] == m]) / 3600) for m in METHODS},
            "note": "time_s is the sum over sessions of the per-agent work (agents finished before an interruption are "
                    "kept, the interrupted agent is recomputed from scratch); wall-clock is shared by 8 parallel processes."}


# ---------------------------------------------------------------------------------- analysis
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c04-zip", type=Path, default=ROOT.parent / "NashGAT_revision_128ae4c022_20261203T003622Z.zip")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    au = audit(args.c04_zip)
    ops = operations()
    (OUT / "c06_audit.json").write_text(json.dumps({"audit": au, "operations": ops}, indent=1))
    if not au["ok"]:
        raise SystemExit(f"audit failed: {au['problems'][:10]}")

    types = intersection_types()
    rng = np.random.default_rng(0)
    nc = {(m, s): json.loads((CAMP / m / f"seed{s}" / "nashconv.json").read_text()) for m in METHODS for s in SEEDS}
    ev04 = {(m, s): json.loads((C04 / "runs" / m / f"seed{s}" / "eval.json").read_text())["nominal_stochastic"]
            for m in METHODS for s in SEEDS}
    gain = {k: np.array([r["gain"] for r in sorted(v["per_agent"], key=lambda r: r["agent"])]) for k, v in nc.items()}
    lo = {k: np.array([r["gain_ci95"][0] for r in sorted(v["per_agent"], key=lambda r: r["agent"])]) for k, v in nc.items()}
    hi = {k: np.array([r["gain_ci95"][1] for r in sorted(v["per_agent"], key=lambda r: r["agent"])]) for k, v in nc.items()}
    jb = {k: np.array([r["J_base"] for r in sorted(v["per_agent"], key=lambda r: r["agent"])]) for k, v in nc.items()}
    ext = {k: np.array([r["others_J_change"] for r in sorted(v["per_agent"], key=lambda r: r["agent"])]) for k, v in nc.items()}
    S = {m: np.array([gain[(m, s)].sum() for s in SEEDS]) for m in METHODS}
    C = {m: np.array([np.maximum(gain[(m, s)], 0).sum() for s in SEEDS]) for m in METHODS}
    att = {m: np.array([ev04[(m, s)]["avg_travel_time"] for s in SEEDS]) for m in METHODS}

    o: dict = {"campaign": "c06_full_br", "commit": COMMIT, "protocol": "v1.1",
               "statistic": "S = raw sum over 12 agents of the paired best-response gain (20 deviation episodes, 20 CRN evaluation episodes); unit = training run",
               "per_method": {}}
    for m in METHODS:
        above = [(lo[(m, s)] > 0).sum() for s in SEEDS]
        below = [(hi[(m, s)] < 0).sum() for s in SEEDS]
        o["per_method"][m] = {
            "raw_sum_mean": float(S[m].mean()), "raw_sum_sd": float(S[m].std(ddof=1)), "raw_sum_t_ci95": tci(S[m]),
            "raw_sum_per_seed": S[m].tolist(),
            "raw_per_agent_mean": float(S[m].mean() / N_AGENTS),
            "clipped_sum_mean": float(C[m].mean()), "clipped_sum_sd": float(C[m].std(ddof=1)), "clipped_sum_t_ci95": tci(C[m]),
            "n_agents_ci_above_zero_mean": float(np.mean(above)), "n_agents_ci_below_zero_mean": float(np.mean(below)),
            "n_agents_gain_negative_mean": float(np.mean([(gain[(m, s)] < 0).sum() for s in SEEDS])),
            "n_runs_raw_sum_negative": int((S[m] < 0).sum()),
            "sum_within_run_se_indep_mean": float(np.mean([nc[(m, s)]["sum_gain_raw_se_indep"] for s in SEEDS])),
            "externality_sum_mean": float(np.mean([ext[(m, s)].sum() for s in SEEDS])),
            "team_return_base_mean": float(np.mean([jb[(m, s)].sum() for s in SEEDS])),
            "att_c04_mean": float(att[m].mean())}

    # F2 exploitability part
    f2 = {"nash_mappo-mix_mappo": compare(S["nash_mappo"], S["mix_mappo"], rng),
          "nashgat-mix_gat_mappo": compare(S["nashgat"], S["mix_gat_mappo"], rng)}
    for k, h in zip(f2, holm([v["p_welch"] for v in f2.values()])):
        f2[k]["p_holm2"] = h
    c04 = json.loads((OUT / "c04_analysis.json").read_text())
    att_p = [next(r["p_welch"] for r in c04["F2_confirmatory_att"] if (r["a"], r["b"]) == ab)
             for ab in (("nash_mappo", "mix_mappo"), ("nashgat", "mix_gat_mappo"))]
    if att_p:
        h4 = holm(att_p + [v["p_welch"] for v in f2.values()])
        for k, h in zip(f2, h4[2:]):
            f2[k]["p_holm4_with_att_sensitivity"] = h
    o["F2_exploitability"] = f2

    # F3 all 21 pairs (primary reading) and NashGAT vs 6 (sensitivity)
    pairs = list(itertools.combinations(METHODS, 2))
    f3 = {f"{a}-{b}": compare(S[a], S[b], rng) for a, b in pairs}
    for k, h in zip(f3, holm([v["p_welch"] for v in f3.values()])):
        f3[k]["p_holm21"] = h
    for k, h in zip(f3, holm([v["p_mannwhitney"] for v in f3.values()])):
        f3[k]["p_mannwhitney_holm21"] = h
    ng = [k for k in f3 if "nashgat" in k.split("-")]
    for k, h in zip(ng, holm([f3[k]["p_welch"] for k in ng])):
        f3[k]["p_holm6_nashgat_sensitivity"] = h
    o["F3"] = f3
    o["F3_clipped_secondary"] = {}
    for a, b in pairs:
        r = compare(C[a], C[b], rng)
        o["F3_clipped_secondary"][f"{a}-{b}"] = {k: r[k] for k in ("diff_a_minus_b", "welch_ci95", "p_welch")}
    for k, h in zip(o["F3_clipped_secondary"], holm([v["p_welch"] for v in o["F3_clipped_secondary"].values()])):
        o["F3_clipped_secondary"][k]["p_holm21"] = h
    agree = sum((o["F3_clipped_secondary"][k]["p_holm21"] < 0.05) == (f3[k]["p_holm21"] < 0.05) for k in f3)
    o["F3_clipped_agrees_with_raw_on_significance"] = f"{agree}/21"

    # relation to welfare (exploratory): runs as units, then method means
    Sa, Aa = np.concatenate([S[m] for m in METHODS]), np.concatenate([att[m] for m in METHODS])
    Ta = np.concatenate([[jb[(m, s)].sum() for s in SEEDS] for m in METHODS])
    mS, mA = [S[m].mean() for m in METHODS], [att[m].mean() for m in METHODS]
    within = {m: float(stats.spearmanr(S[m], att[m]).statistic) for m in METHODS}
    # partial out method: correlation of within-method deviations
    dS = np.concatenate([S[m] - S[m].mean() for m in METHODS]); dA = np.concatenate([att[m] - att[m].mean() for m in METHODS])
    o["welfare_relation_exploratory"] = {
        "spearman_runs_S_vs_ATT": [float(x) for x in stats.spearmanr(Sa, Aa)],
        "spearman_runs_S_vs_team_return": [float(x) for x in stats.spearmanr(Sa, Ta)],
        "kendall_method_means_S_vs_ATT": [float(x) for x in stats.kendalltau(mS, mA)],
        "pearson_within_method_deviations_S_vs_ATT": [float(x) for x in stats.pearsonr(dS, dA)],
        "spearman_within_method": within,
        "note": "70 runs from 7 methods; between-method structure dominates the pooled correlation. Associations only."}

    # agent-level (exploratory). For every (method, agent): mean over the 10 runs with a t-interval over runs.
    ag: dict = {}
    for m in METHODS:
        G = np.array([gain[(m, s)] for s in SEEDS])  # 10 x 12
        Q = -np.array([jb[(m, s)] for s in SEEDS])  # local congestion: minus the agent's baseline return
        E = np.array([ext[(m, s)] for s in SEEDS])
        L = np.array([lo[(m, s)] for s in SEEDS]); H = np.array([hi[(m, s)] for s in SEEDS])
        rows = []
        for k in range(N_AGENTS):
            rows.append({"agent": k, **types[k], "gain_mean": float(G[:, k].mean()), "gain_t_ci95_over_runs": tci(G[:, k]),
                         "runs_ci_above_zero": int((L[:, k] > 0).sum()), "runs_ci_below_zero": int((H[:, k] < 0).sum()),
                         "runs_gain_negative": int((G[:, k] < 0).sum()),
                         "local_cost_mean": float(Q[:, k].mean()), "externality_mean": float(E[:, k].mean()),
                         "externality_t_ci95_over_runs": tci(E[:, k])})
        by_type = {}
        for t in ("corner", "edge", "interior"):
            idx = [k for k in range(N_AGENTS) if types[k]["type"] == t]
            per_run = G[:, idx].mean(1)  # mean gain per agent of this type, one value per run
            by_type[t] = {"agents": idx, "mean_gain_per_agent": float(per_run.mean()), "t_ci95_over_runs": tci(per_run)}
        sub = G[:, SUBSET].sum(1) * N_AGENTS / len(SUBSET)  # extrapolation of the submitted subset to 12 agents
        rho = [stats.spearmanr(Q[s], G[s]).statistic for s in SEEDS]
        rho_e = [stats.spearmanr(G[s], E[s]).statistic for s in SEEDS]
        ag[m] = {"agents": rows, "by_type": by_type,
                 "subset_015_extrapolated_sum_mean": float(sub.mean()), "subset_015_t_ci95": tci(sub),
                 "subset_minus_full_mean": float((sub - S[m]).mean()), "subset_minus_full_t_ci95": tci(sub - S[m]),
                 "subset_015_rank_of_mean_gain": [int(1 + np.argsort(-G.mean(0)).tolist().index(k)) for k in SUBSET],
                 "spearman_gain_vs_local_cost_mean_over_runs": float(np.nanmean(rho)),
                 "spearman_gain_vs_externality_mean_over_runs": float(np.nanmean(rho_e)),
                 "share_gain_variance_between_agents": float(G.mean(0).var() / G.var()) if G.var() > 0 else None}
    o["agent_level_exploratory"] = ag
    o["intersection_types"] = types
    o["submitted_subset"] = {"agents": SUBSET, "types": [types[k]["type"] for k in SUBSET],
                             "note": "contains one corner and two edge intersections and no interior intersection"}
    # pooled over methods: does the subset differ systematically? (unit = run, 70 runs; descriptive)
    diff = np.concatenate([np.array([gain[(m, s)][SUBSET].mean() - gain[(m, s)].mean() for s in SEEDS]) for m in METHODS])
    o["submitted_subset"]["mean_gain_subset_minus_all_per_agent_pooled"] = float(diff.mean())
    o["submitted_subset"]["pooled_t_ci95_70_runs_descriptive"] = tci(diff)
    o["submitted_subset"]["rank_of_method_means_full_vs_subset_kendall"] = [
        float(x) for x in stats.kendalltau(mS, [ag[m]["subset_015_extrapolated_sum_mean"] for m in METHODS])]
    o["operations"] = ops
    (OUT / "c06_analysis.json").write_text(json.dumps(o, indent=1))
    write_tables(o)
    print(json.dumps({"audit_ok": au["ok"], "checks": au["checks"]}, indent=1))
    print(json.dumps({m: (round(v["raw_sum_mean"], 3), round(v["clipped_sum_mean"], 3)) for m, v in o["per_method"].items()}))
    print(json.dumps({k: {x: (round(v[x], 4) if isinstance(v[x], float) else v[x]) for x in ("diff_a_minus_b", "welch_ci95", "p_welch", "p_holm2", "p_mannwhitney", "hedges_g")} for k, v in f2.items()}, indent=1))


def fmt_p(p):
    return "$<10^{-6}$" if p < 1e-6 else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def _minus(lines):
    return "\n".join(re.sub(r"(?<![\w$])-(\d)", r"$-$\1", x) for x in lines) + "\n"


def write_tables(o):
    pm = o["per_method"]
    order = sorted(METHODS, key=lambda m: pm[m]["raw_sum_mean"])
    L = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
         "Method & $\\hat S$ raw & 95\\% CI & $\\hat S$ clipped$^\\dagger$ & Agents CI$>$0 & Agents CI$<$0 & ATT (s) \\\\", "\\midrule"]
    for m in order:
        v = pm[m]
        L.append(f"{LABEL[m]} & {v['raw_sum_mean']:.1f} & [{v['raw_sum_t_ci95'][0]:.1f}, {v['raw_sum_t_ci95'][1]:.1f}] & "
                 f"{v['clipped_sum_mean']:.1f} & {v['n_agents_ci_above_zero_mean']:.1f} & {v['n_agents_ci_below_zero_mean']:.1f} & "
                 f"{v['att_c04_mean']:.1f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "c06_exploit_table.tex").write_text(_minus(L))
    T = ["\\begin{tabular}{llrrrrr}", "\\toprule",
         "Family & Comparison & $\\Delta\\hat S$ & 95\\% CI & $p_\\text{Holm}$ & $p_\\text{MW}$ & $g$ \\\\", "\\midrule"]
    for k, v in o["F2_exploitability"].items():
        a, b = k.split("-")
        T.append(f"F2 & {LABEL[a]} $-$ {LABEL[b]} & {v['diff_a_minus_b']:+.1f} & [{v['welch_ci95'][0]:.1f}, {v['welch_ci95'][1]:.1f}] & "
                 f"{fmt_p(v['p_holm2'])} & {fmt_p(v['p_mannwhitney'])} & {v['hedges_g']:.2f} \\\\")
    T.append("\\midrule")
    for k, v in o["F3"].items():
        a, b = k.split("-")
        if "nashgat" not in (a, b):
            continue
        if a == "nashgat":
            d, ci = v["diff_a_minus_b"], v["welch_ci95"]
            other = b
        else:
            d, ci = -v["diff_a_minus_b"], [-v["welch_ci95"][1], -v["welch_ci95"][0]]
            other = a
        T.append(f"F3 & NashGAT-MARL $-$ {LABEL[other]} & {d:+.1f} & [{ci[0]:.1f}, {ci[1]:.1f}] & {fmt_p(v['p_holm21'])} & "
                 f"{fmt_p(v['p_mannwhitney'])} & {(v['hedges_g'] if a == 'nashgat' else -v['hedges_g']):.2f} \\\\")
    T += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "c06_tests_table.tex").write_text(_minus(T))
    ag = o["agent_level_exploratory"]
    A = ["\\begin{tabular}{lrrrrr}", "\\toprule",
         "Method & Corner & Edge & Interior & Subset $\\{0,1,5\\}$ scaled to 12 & Full $\\hat S$ \\\\", "\\midrule"]
    for m in order:
        bt = ag[m]["by_type"]
        A.append(f"{LABEL[m]} & {bt['corner']['mean_gain_per_agent']:.2f} & {bt['edge']['mean_gain_per_agent']:.2f} & "
                 f"{bt['interior']['mean_gain_per_agent']:.2f} & {ag[m]['subset_015_extrapolated_sum_mean']:.1f} & {pm[m]['raw_sum_mean']:.1f} \\\\")
    A += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "c06_agent_table.tex").write_text(_minus(A))


if __name__ == "__main__":
    main()
