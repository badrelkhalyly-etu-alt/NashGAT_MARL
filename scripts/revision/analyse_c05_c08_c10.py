"""Audit and analysis of the exploratory campaigns c05_reward_mixing, c08_ablations and c10_communication
(commit 128ae4c, CityFlow deterministic-v1, frozen protocol v1.1). No simulation is run here.

    python scripts/revision/analyse_c05_c08_c10.py

Outputs (results/revision/analysis/): c05_c08_c10_audit.json, c05_analysis.json, c08_analysis.json,
c10_analysis.json, c05_table.tex, c08_table.tex, c10_table.tex; figures in results/revision/figures/.

Statistical status (protocol v1.1). Section 9 makes c05, c08 and c10 exploratory: no confirmatory test, no
Holm family, results with confidence intervals. Section 12 maps reviewer comment R1-05 ("ablation
reliability") to "c08 (10 seeds), Holm within the ablation family, per-seed values shown". The two are read
together as follows, and nothing below depends on the results:
  * c08 stays exploratory. It is not one of the confirmatory families F1-F4 and cannot change their
    conclusions; every comparison is reported with a Welch 95% CI and per-seed values.
  * For R1-05 only, the "ablation family" is the five ablations of the submitted paper (w/o Nash
    regulariser, w/o attention, w/o GNN, static graph, w/o communication penalty), each against the full
    model on the protocol's primary metric (nominal stochastic ATT), 10 vs 10 seeds. Their Welch p-values are
    Holm-adjusted over these 5 tests (alpha = 0.05). This is a multiplicity safeguard, not a confirmatory
    claim. The lambda and mu sweeps (5 seeds) are sweeps, not ablations, and get CIs only, as do all
    secondary quantities (greedy ATT, welfare, messages).
  * Equivalence is claimed only through TOST with the protocol's +-5 s margin (section 6).
Comparisons between methods: Welch t-test on per-seed means, Mann-Whitney as sensitivity, Hedges' g with a
percentile bootstrap (10,000, seed 0); within-run changes (training budget, message loss): paired t-intervals.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyse_c04 import compare, holm  # noqa: E402
from manifest import verify  # noqa: E402

ROOT = HERE.parents[1]
COLAB = ROOT / "results/revision/colab/commit_128ae4c022"
C04 = COLAB / "c04_cityflow_main"
C05, C08, C10 = COLAB / "c05_reward_mixing", COLAB / "c08_ablations", COLAB / "c10_communication"
SESSION = COLAB / "session_logs/2026-12-06T020433Z"
OUT = ROOT / "results/revision/analysis"
FIG = ROOT / "results/revision/figures"
COMMIT = "128ae4c022a4c14313676ca47ef672388c274d5b"
MODULE = "a48c34761fd89c97f6f904cbc91430a4ccf9f49da5b0595c6901a74937c5a143"
WHEEL = "59d87f03b8b24b36bc3d062e6c3fbfb7db57972a5347afa8ae5559ef3b47a791"
FIXEDTIME = 477.2  # CityFlow FixedTime ATT, deterministic build (c04 collapse threshold)
S5, S10 = list(range(5)), list(range(10))
B = 10_000

# training runs: (campaign dir, sub-path, base c04 method, seeds, episodes, expected config changes)
ABL = ["no_nash", "no_attention", "no_gnn", "static_graph", "no_comm_penalty"]
SWEEPS = ["nash_lambda0.25", "nash_lambda1.0", "comm_mu0.01", "comm_mu0.2"]
RUNS = {
    **{f"nashgat_{v}": (C08, f"runs/nashgat_{v}", "nashgat", S10, 250) for v in ABL},
    **{f"nashgat_{v}": (C08, f"runs/nashgat_{v}", "nashgat", S5, 250) for v in SWEEPS},
    "ippo_central": (C05, "runs/ippo_central", "ippo", S5, 250),
    **{f"{m}_a{a}": (C05, f"runs/{m}_a{a}", m, S5, 250) for m in ("mix_mappo", "mix_gat_mappo") for a in ("0.1", "0.5")},
    **{f"{m}_ep1000": (C05, f"budget/{m}_ep1000", m, S5, 1000) for m in ("ippo", "mappo", "nashgat")},
    "nashgat_fail0.3": (C10, "runs/nashgat_fail0.3", "nashgat", S5, 250),
}
EXPECTED = {  # scientific config entries that must differ from the c04 run of the same seed, and nothing else
    "nashgat_no_nash": {"algo.nash_lambda": 0.0},
    "nashgat_no_attention": {"algo.actor_encoder": "mean", "algo.edge_features": False},
    "nashgat_no_gnn": {"algo.actor_encoder": "mlp", "algo.edge_features": False, "algo.comm_gate": False, "algo.comm_mu": 0.0},
    "nashgat_static_graph": {"algo.comm_gate": False, "algo.comm_mu": 0.0},
    "nashgat_no_comm_penalty": {"algo.comm_mu": 0.0},
    "nashgat_nash_lambda0.25": {"algo.nash_lambda": 0.25},
    "nashgat_nash_lambda1.0": {"algo.nash_lambda": 1.0},
    "nashgat_comm_mu0.01": {"algo.comm_mu": 0.01},
    "nashgat_comm_mu0.2": {"algo.comm_mu": 0.2},
    "ippo_central": {"algo.critic": "central"},
    "mix_mappo_a0.1": {"algo.mix_alpha": 0.1}, "mix_mappo_a0.5": {"algo.mix_alpha": 0.5},
    "mix_gat_mappo_a0.1": {"algo.mix_alpha": 0.1}, "mix_gat_mappo_a0.5": {"algo.mix_alpha": 0.5},
    "ippo_ep1000": {"algo.episodes": 1000}, "mappo_ep1000": {"algo.episodes": 1000},
    "nashgat_ep1000": {"algo.episodes": 1000},
    "nashgat_fail0.3": {"algo.comm_fail_prob": 0.3},
}
# entries that legitimately differ (labels, output paths, the evaluation-suite switch, provenance)
NON_SCIENTIFIC = {"algo.name", "args.method", "args.tag", "args.set", "args.out", "args.robust_eval_episodes",
                  "args.skip_robustness", "args.episodes", "args.init_state", "identity.config_sha256",
                  "identity.init_state_sha256"}
LABEL = {"ippo": "IPPO", "mappo": "MAPPO", "gnn_mappo": "GNN-MAPPO", "nash_mappo": "Nash-MAPPO",
         "nashgat": "NashGAT-MARL", "mix_mappo": "Mix-MAPPO", "mix_gat_mappo": "Mix-GAT-MAPPO",
         "nashgat_no_nash": "w/o Nash reg. ($\\lambda=0$)", "nashgat_no_attention": "w/o attention (mean agg.)",
         "nashgat_no_gnn": "w/o GNN (MLP actor)", "nashgat_static_graph": "static graph (no gates)",
         "nashgat_no_comm_penalty": "w/o comm.\\ penalty ($\\mu=0$)",
         "nashgat_nash_lambda0.25": "$\\lambda=0.25$", "nashgat_nash_lambda1.0": "$\\lambda=1.0$",
         "nashgat_comm_mu0.01": "$\\mu=0.01$", "nashgat_comm_mu0.2": "$\\mu=0.2$"}
GATED = ["nashgat", "mix_gat_mappo", "gnn_mappo"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tci(x) -> list[float]:
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


def flat(d: dict, p: str = "") -> dict:
    o = {}
    for k, v in d.items():
        if isinstance(v, dict) and k != "simulator":
            o.update(flat(v, f"{p}{k}."))
        else:
            o[f"{p}{k}"] = v
    return o


def run_dir(key: str, s: int) -> Path:
    camp, sub, *_ = RUNS[key]
    return camp / sub / f"seed{s}"


def ev(d: Path, cond: str = "nominal_stochastic", k: str = "avg_travel_time") -> float:
    return json.loads((d / "eval.json").read_text())[cond][k]


# ------------------------------------------------------------------------------------------ audit
def audit() -> dict:
    a: dict = {"checks": {}, "problems": [], "notes": []}
    P = a["problems"]

    def check(name, ok, detail=""):
        a["checks"][name] = bool(ok)
        if not ok:
            P.append(f"{name}: {detail}")

    for camp in (C05, C08, C10):
        bad = verify(camp, allow_missing_checkpoints=True)
        check(f"{camp.name}: manifest hashes", not bad, bad[:3])
        m = json.loads((camp / "MANIFEST.json").read_text())
        check(f"{camp.name}: manifest commit {COMMIT[:10]}, clean checkout",
              m["git_commit"] == COMMIT and m["git_dirty"] is False, (m["git_commit"], m["git_dirty"]))
        st = json.loads((camp / "CAMPAIGN_STATUS.json").read_text())
        c = st["counts"]
        check(f"{camp.name}: all jobs complete", st["complete"] and c["complete"] == c["jobs"] and not st["failed"]
              and not st["blocked"], c)
        ident = json.loads((camp / "CAMPAIGN_IDENTITY.json").read_text())
        check(f"{camp.name}: campaign identity commit", COMMIT in json.dumps(ident), ident)
        nbad = 0
        for mk in sorted((camp / "markers").glob("*.json")):
            k = json.loads(mk.read_text())
            o = camp / k["output"]
            nbad += not (k["rc"] == 0 and k["commit"] == COMMIT and o.exists() and sha(o) == k["output_sha256"])
        check(f"{camp.name}: markers (rc 0, commit, output hash)", nbad == 0, f"{nbad} bad markers")
        a["checks"][f"{camp.name}: n_markers"] = len(list((camp / "markers").glob("*.json")))
    # training runs
    n_runs, n_pt = 0, 0
    for key, (camp, sub, base, seeds, episodes) in RUNS.items():
        for s in seeds:
            d, b = run_dir(key, s), C04 / "runs" / base / f"seed{s}"
            n_runs += 1
            done = json.loads((d / "DONE.json").read_text())
            idn = done["identity"]
            ok = (idn["commit"] == COMMIT and idn["dirty"] is False and idn["simulator"] ==
                  {"cityflow_variant": "deterministic-v1", "cityflow_module_sha256": MODULE}
                  and done["eval_protocol"] == "crn" and done["episodes"] == episodes)
            check(f"{key}/seed{s}: identity", ok, idn)
            # *.pt are not versioned (.gitignore); they are verified when present (local import), as in manifest.verify
            miss = [f for f, h in done["outputs"].items()
                    if ((d / f).exists() and sha(d / f) != h) or (not (d / f).exists() and not f.endswith(".pt"))]
            check(f"{key}/seed{s}: DONE outputs", not miss, miss)
            n_pt += sum((d / f).exists() for f in done["outputs"] if f.endswith(".pt"))
            ri = json.loads((d / "RUN_IDENTITY.json").read_text())
            check(f"{key}/seed{s}: RUN_IDENTITY", ri["commit"] == COMMIT and ri["config_sha256"] == idn["config_sha256"], ri)
            cf, cb = flat(json.loads((d / "config.json").read_text())), flat(json.loads((b / "config.json").read_text()))
            diff = {k: cf.get(k) for k in set(cf) | set(cb) if cf.get(k) != cb.get(k) and k not in NON_SCIENTIFIC}
            check(f"{key}/seed{s}: config = c04 {base} seed{s} + {EXPECTED[key]}", diff == EXPECTED[key], diff)
            e = json.loads((d / "eval.json").read_text())
            check(f"{key}/seed{s}: evaluation (20 stochastic + 1 greedy, conservation)",
                  e["nominal_stochastic"]["n_episodes"] == 20 and e["nominal_greedy"]["n_episodes"] == 1
                  and e["nominal_stochastic"]["conservation_ok"] == 1 and e["nominal_greedy"]["conservation_ok"] == 1
                  and e["nominal_stochastic"]["n_scheduled_total"] == 6295, "")
            h = pd.read_csv(d / "history.csv")
            check(f"{key}/seed{s}: history length {episodes}", len(h) == episodes and h.episode.tolist() == list(range(episodes)), len(h))
            if key.endswith("_ep1000"):
                c04_state = (b / "training_state.sha256").read_text().split()[0]
                check(f"{key}/seed{s}: continued from the c04 checkpoint", cf["identity.init_state_sha256"] == c04_state,
                      (cf["identity.init_state_sha256"], c04_state))
                hb = pd.read_csv(b / "history.csv")
                cols = [c for c in hb.columns if not c.endswith("_s")]  # timings differ, nothing else may
                check(f"{key}/seed{s}: episodes 0-249 bit-identical to c04", (h[cols].iloc[:250].values == hb[cols].values).all(), "")
    a["checks"]["n_training_runs"] = n_runs
    a["checks"]["n_checkpoints_verified_locally"] = n_pt
    # c10 frozen-policy evaluation: identity of the evaluated runs and p = 0 against the c04 cross-evaluation
    for m in GATED:
        c = json.loads((C10 / f"comm_{m}.json").read_text())
        check(f"comm_{m}: design (p, seeds)", c["fail_probs"] == [0.0, 0.1, 0.3, 0.5, 1.0]
              and c["seeds"] == list(range(70000, 70010)), (c["fail_probs"], c["seeds"]))
        cross = {r["seed"]: r for r in json.loads((C04 / f"cross_{m}.json").read_text())["rows"]
                 if r["mode"] == "stochastic" and r["eval_backend"] == "cityflow"}
        nb, nid = 0, 0
        for s in S10:
            r = c["runs"][next(k for k in c["runs"] if k.endswith(f"/{m}/seed{s}"))]
            done = json.loads((C04 / "runs" / m / f"seed{s}" / "DONE.json").read_text())
            nid += r["identity"] != done["identity"]
            p0 = r["by_fail_prob"]["0.0"]
            nb += not all(p0[k] == cross[s][k] for k in ("avg_travel_time", "n_completed", "J_sum", "comm_per_agent_step"))
        check(f"comm_{m}: evaluated runs are the c04 runs (DONE identity)", nid == 0, nid)
        check(f"comm_{m}: p = 0 bit-identical to the c04 cross-evaluation in CityFlow (same seeds)", nb == 0, nb)
        if m != "gnn_mappo":  # post hoc link to the c06 baseline costs: same frozen models
            nm = sum(json.loads((COLAB / "c06_full_br" / m / f"seed{s}" / "nashconv.json").read_text())["source_model_sha256"]
                     != json.loads((C04 / "runs" / m / f"seed{s}" / "DONE.json").read_text())["outputs"]["model.pt"] for s in S10)
            check(f"comm_{m}: c06 baseline costs come from the same c04 models", nm == 0, nm)
    # session build
    mod = json.loads((SESSION / "cityflow_module.json").read_text())
    check("session: CityFlow module and wheel", mod["module_sha256"] == MODULE and mod["variant"] == "deterministic-v1"
          and list(mod["wheels"].values()) == [WHEEL], mod)
    log = next(SESSION.glob("cityflow_build_*.log")).read_text()
    check("session: wheel installed from the content-addressed cache", "installed from cache" in log, "")
    a["ok"] = not P
    return a


def operations() -> dict:
    o = {}
    for camp in (C05, C08, C10):
        starts, ends, attempts, resumes = [], [], {}, {}
        for f in sorted((camp / "logs").glob("*.log")):
            t = f.read_text(errors="replace")
            st = re.findall(r"^=== start (\S+)", t, re.MULTILINE)
            starts += st
            ends += [(f.stem, int(x)) for x in re.findall(r"^=== end rc=(-?\d+)", t, re.MULTILINE)]
            if len(st) > 1:
                attempts[f.stem] = st
            r = re.findall(r'"resumed_at_episode": (\d+)', t)
            if r:
                resumes[f.stem] = [int(x) for x in r]
        proc = 0.0
        for mk in (camp / "markers").glob("*.json"):
            proc += json.loads(mk.read_text())["wall_s"]
        last = json.loads((camp / "CAMPAIGN_STATUS.json").read_text())["updated_utc"]
        p = lambda x: datetime.fromisoformat(x.replace("Z", "+00:00"))  # noqa: E731
        o[camp.name] = {"first_start_utc": min(starts), "final_status_utc": last,
                        "elapsed_h": (p(last) - p(min(starts))).total_seconds() / 3600,
                        "sum_final_attempt_wall_h": proc / 3600,
                        "failed_attempts": [k for k, rc in ends if rc != 0], "jobs_with_several_attempts": attempts,
                        "resumed_from_checkpoint_at_episode": resumes}
    o["note"] = ("c05: 7 continuation jobs (mappo_ep1000 s3, s4; nashgat_ep1000 s0-s4) were interrupted with the "
                 "Colab session and resumed from their verified checkpoints at episodes 820-970 (bit-exact path, "
                 "c02_pilot). c10: the three comm_eval jobs failed at their first attempt (rc 1 after 3.4 s, "
                 "ModuleNotFoundError: No module named 'nashgat') and succeeded unchanged in the next session; "
                 "see the PYTHONPATH note in the audit.")
    return o


# --------------------------------------------------------------------------------------- loading
def X(key_or_c04: str, seeds, cond="nominal_stochastic", k="avg_travel_time") -> np.ndarray:
    if key_or_c04 in RUNS:
        return np.array([ev(run_dir(key_or_c04, s), cond, k) for s in seeds], float)
    return np.array([ev(C04 / "runs" / key_or_c04 / f"seed{s}", cond, k) for s in seeds], float)


def desc(x) -> dict:
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "t_ci95": tci(x), "per_seed": x.tolist()}


def welch(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = stats.ttest_ind(a, b, equal_var=False)
    ci = r.confidence_interval(0.95)
    return {"diff": float(a.mean() - b.mean()), "welch_ci95": [float(ci.low), float(ci.high)], "p_welch": float(r.pvalue)}


def paired(a, b) -> dict:
    d = np.asarray(a, float) - np.asarray(b, float)
    r = stats.ttest_1samp(d, 0)
    lo = stats.ttest_1samp(d, -5.0, alternative="greater").pvalue
    hi = stats.ttest_1samp(d, 5.0, alternative="less").pvalue
    return {"mean_change": float(d.mean()), "t_ci95": tci(d), "p_paired": float(r.pvalue),
            "p_tost_margin5": float(max(lo, hi)), "n_runs_lower": int((d < 0).sum()), "per_run": d.tolist()}


def profile(key: str, seeds) -> dict:
    o = {"att": desc(X(key, seeds)), "greedy_att": desc(X(key, seeds, "nominal_greedy")),
         "J_sum": desc(X(key, seeds, k="J_sum")), "msgs_delivered": desc(X(key, seeds, k="comm_per_agent_step")),
         "completed": desc(X(key, seeds, k="n_completed")), "wait": desc(X(key, seeds, k="avg_wait_all"))}
    g = X(key, seeds, "nominal_greedy")
    o["greedy_above_fixedtime"] = int((g > FIXEDTIME).sum())
    o["greedy_minus_stochastic"] = desc(g - X(key, seeds))
    return o


# -------------------------------------------------------------------------------------------- c08
def analyse_c08() -> dict:
    rng = np.random.default_rng(0)
    full10, full5 = X("nashgat", S10), X("nashgat", S5)
    o = {"campaign": "c08_ablations", "commit": COMMIT, "status": "exploratory (protocol section 9)",
         "reference": "NashGAT-MARL of c04, same seeds (ablations 0-9, sweeps 0-4), same 20 CRN evaluation seeds",
         "multiplicity": "R1-05 (protocol section 12): Holm over the 5 ablations on nominal stochastic ATT; "
                         "sweeps and secondary quantities: CIs only",
         "profiles": {"nashgat_s0-9": profile("nashgat", S10), "nashgat_s0-4": profile("nashgat", S5)}}
    fam = []
    for v in ABL:
        k = f"nashgat_{v}"
        o["profiles"][k] = profile(k, S10)
        fam.append({"variant": k, "vs": "nashgat", **compare(X(k, S10), full10, rng)})
    for r, p in zip(fam, holm([r["p_welch"] for r in fam])):
        r["p_holm5"] = p
        r["significant_holm5"] = p < 0.05
        r["equivalent_tost5"] = r["p_tost_margin5"] < 0.05
    o["R1_05_ablation_family_att"] = fam
    sw = []
    for v in SWEEPS:
        k = f"nashgat_{v}"
        o["profiles"][k] = profile(k, S5)
        sw.append({"variant": k, "vs": "nashgat seeds 0-4", **compare(X(k, S5), full5, rng)})
    o["sweeps_att_ci_only"] = sw
    sec = {}
    for v in ABL + SWEEPS:
        k = f"nashgat_{v}"
        seeds, ref = (S10, "nashgat") if v in ABL else (S5, "nashgat")
        sec[k] = {"greedy_att": welch(X(k, seeds, "nominal_greedy"), X(ref, seeds, "nominal_greedy")),
                  "greedy_mannwhitney_p": float(stats.mannwhitneyu(X(k, seeds, "nominal_greedy"),
                                                                   X(ref, seeds, "nominal_greedy")).pvalue),
                  "J_sum": welch(X(k, seeds, k="J_sum"), X(ref, seeds, k="J_sum")),
                  "msgs_delivered": welch(X(k, seeds, k="comm_per_agent_step"), X(ref, seeds, k="comm_per_agent_step"))}
    o["secondary_ci_only"] = sec
    # dose-response of the regulariser and of the message penalty (descriptive)
    lam = {"0 (no_nash)": X("nashgat_no_nash", S5), "0.25": X("nashgat_nash_lambda0.25", S5), "0.5 (c04)": full5,
           "1.0": X("nashgat_nash_lambda1.0", S5)}
    o["lambda_curve_seeds0-4"] = {k: desc(v) for k, v in lam.items()}
    mu = {"0 (no_comm_penalty)": "nashgat_no_comm_penalty", "0.01": "nashgat_comm_mu0.01", "0.05 (c04)": "nashgat",
          "0.2": "nashgat_comm_mu0.2"}
    o["mu_curve_seeds0-4"] = {k: {"att": desc(X(v, S5)), "msgs": desc(X(v, S5, k="comm_per_agent_step"))} for k, v in mu.items()}
    # c04 GNN-MAPPO against the no_nash ablation (same lambda = 0; differ in gates, mu and edge features)
    o["no_nash_vs_gnn_mappo"] = welch(X("nashgat_no_nash", S10), X("gnn_mappo", S10))
    return o


# -------------------------------------------------------------------------------------------- c05
def analyse_c05() -> dict:
    o = {"campaign": "c05_reward_mixing", "commit": COMMIT, "status": "exploratory (protocol section 9): CIs only",
         "reference": "c04 runs of the same seeds 0-4 and the same 20 CRN evaluation seeds"}
    bud = {}
    for m in ("ippo", "mappo", "nashgat"):
        k = f"{m}_ep1000"
        a250, a1000 = X(m, S5), X(k, S5)
        g250, g1000 = X(m, S5, "nominal_greedy"), X(k, S5, "nominal_greedy")
        bud[m] = {"att_250": desc(a250), "att_1000": desc(a1000), "change_1000_minus_250": paired(a1000, a250),
                  "greedy_250": desc(g250), "greedy_1000": desc(g1000),
                  "greedy_change": paired(g1000, g250),
                  "greedy_above_fixedtime_250": int((g250 > FIXEDTIME).sum()),
                  "greedy_above_fixedtime_1000": int((g1000 > FIXEDTIME).sum()),
                  "J_sum_250": desc(X(m, S5, k="J_sum")), "J_sum_1000": desc(X(k, S5, k="J_sum")),
                  "msgs_250": desc(X(m, S5, k="comm_per_agent_step")), "msgs_1000": desc(X(k, S5, k="comm_per_agent_step")),
                  "training_att_last10_at_1000": desc([pd.read_csv(run_dir(k, s) / "history.csv")["att_all"].tail(10).mean() for s in S5]),
                  "training_att_ep240_249": desc([pd.read_csv(run_dir(k, s) / "history.csv")["att_all"].iloc[240:250].mean() for s in S5])}
    o["budget"] = bud
    o["budget_between_methods"] = {}
    for a, b in (("nashgat", "mappo"), ("nashgat", "ippo"), ("mappo", "ippo")):
        o["budget_between_methods"][f"{a}_minus_{b}"] = {"at_250": welch(X(a, S5), X(b, S5)),
                                                         "at_1000": welch(X(f"{a}_ep1000", S5), X(f"{b}_ep1000", S5))}
    # reward versus critic (IPPO with a central critic)
    o["critic_vs_reward"] = {
        "ippo_central": desc(X("ippo_central", S5)), "ippo": desc(X("ippo", S5)), "mappo": desc(X("mappo", S5)),
        "central_minus_local_critic_individual_reward": welch(X("ippo_central", S5), X("ippo", S5)),
        "team_minus_individual_reward_central_critic": welch(X("mappo", S5), X("ippo_central", S5)),
        "greedy": {k: desc(X(k, S5, "nominal_greedy")) for k in ("ippo_central", "ippo", "mappo")},
        "J_sum": {k: desc(X(k, S5, k="J_sum")) for k in ("ippo_central", "ippo", "mappo")}}
    # alpha sweep
    al = {}
    for m, gap in (("mix_mappo", "nash_mappo"), ("mix_gat_mappo", "nashgat")):
        cur = {"0.1": X(f"{m}_a0.1", S5), "1/3 (c04)": X(m, S5), "0.5": X(f"{m}_a0.5", S5)}
        al[m] = {"att": {k: desc(v) for k, v in cur.items()},
                 "msgs": {k: desc(X(kk, S5, k="comm_per_agent_step")) for k, kk in
                          (("0.1", f"{m}_a0.1"), ("1/3 (c04)", m), ("0.5", f"{m}_a0.5"))},
                 "J_sum": {k: desc(X(kk, S5, k="J_sum")) for k, kk in
                           (("0.1", f"{m}_a0.1"), ("1/3 (c04)", m), ("0.5", f"{m}_a0.5"))},
                 "greedy": {k: desc(X(kk, S5, "nominal_greedy")) for k, kk in
                            (("0.1", f"{m}_a0.1"), ("1/3 (c04)", m), ("0.5", f"{m}_a0.5"))},
                 f"gap_method_{gap}_minus_mixing": {k: welch(X(gap, S5), v) for k, v in cur.items()},
                 "vs_alpha_1/3": {k: welch(cur[k], cur["1/3 (c04)"]) for k in ("0.1", "0.5")}}
    o["alpha_sweep"] = al
    # second matched pair (Proposition 5(a): alpha = lambda / (1 + lambda)): lambda = 1.0 <-> alpha = 0.5
    o["matched_pair_lambda1_alpha0.5"] = {
        "nashgat_lambda1.0": desc(X("nashgat_nash_lambda1.0", S5)), "mix_gat_mappo_a0.5": desc(X("mix_gat_mappo_a0.5", S5)),
        "gap_minus_mixing": welch(X("nashgat_nash_lambda1.0", S5), X("mix_gat_mappo_a0.5", S5)),
        "note": "lambda = 1.0 (c08 sweep) and alpha = 0.5 (c05 sweep) are matched by Proposition 5(a); exploratory, "
                "5 vs 5 seeds; the c04 pair (lambda = 0.5, alpha = 1/3) is the confirmatory F2 comparison."}
    return o


# -------------------------------------------------------------------------------------------- c10
def _seed_of(key: str) -> int:
    return int(key.rsplit("seed", 1)[1])


def mean_pairwise_spearman(M: np.ndarray) -> float:
    v = [stats.spearmanr(M[i], M[j]).statistic for i, j in itertools.combinations(range(len(M)), 2)]
    return float(np.mean(v))


def stability(M: np.ndarray, n_perm: int = B) -> dict:
    """Mean pairwise Spearman correlation between seeds of a per-edge (or per-agent) rate vector, with the
    seed-permutation reference of protocol v1.1: each seed's vector is permuted independently (10,000, seed 0)."""
    obs = mean_pairwise_spearman(M)
    pw = [stats.spearmanr(M[i], M[j]).statistic for i, j in itertools.combinations(range(len(M)), 2)]
    rng = np.random.default_rng(0)
    R = np.argsort(np.argsort(M, axis=1), axis=1).astype(float)  # ranks (no ties in these rates)
    ref = np.empty(n_perm)
    for b in range(n_perm):
        P = np.array([rng.permutation(r) for r in R])
        C = np.corrcoef(P)
        ref[b] = C[np.triu_indices(len(P), 1)].mean()
    return {"mean_pairwise_spearman": obs, "permutation_ref_p2.5_p97.5": np.percentile(ref, [2.5, 97.5]).tolist(),
            "permutation_p_one_sided": float((1 + (ref >= obs).sum()) / (n_perm + 1)),
            "pairwise_min_max": [float(min(pw)), float(max(pw))]}


def structure_post_hoc(m: str, G: np.ndarray) -> dict:
    """POST HOC, descriptive (added after seeing that the mean pairwise correlation of NashGAT-MARL was near zero
    while single pairs reached +-0.99). (i) Principal axis of the within-run deviations of the 12 agent
    transmission rates, and the sign of each run on it; (ii) per run, Spearman correlation between an agent's
    transmission rate (c10, seeds 70000-70009) and its local queue cost -J_i of the same frozen policy in the
    c06 baseline evaluation (seeds 50000-50019, other episodes); (iii) stability of that load pattern."""
    Z = G - G.mean(1, keepdims=True)
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    score = u[:, 0] * s[0]
    cost = np.array([[-a["J_base"] for a in json.loads((COLAB / "c06_full_br" / m / f"seed{k}" / "nashconv.json")
                                                         .read_text())["per_agent"]] for k in S10])
    rho = np.array([stats.spearmanr(G[k], cost[k]).statistic for k in S10])
    absr = [abs(stats.spearmanr(G[i], G[j]).statistic) for i, j in itertools.combinations(S10, 2)]
    return {"status": "post hoc, descriptive",
            "pc1_share_of_within_run_variance": float(s[0] ** 2 / (s ** 2).sum()),
            "pc1_loadings": vt[0].tolist(), "run_scores_on_pc1": score.tolist(),
            "mean_abs_pairwise_spearman": float(np.mean(absr)),
            "spearman_rate_vs_local_cost_per_run": rho.tolist(),
            "spearman_rate_vs_local_cost": desc(rho),
            "n_runs_rate_vs_cost_positive": int((rho > 0).sum()), "n_runs_rate_vs_cost_negative": int((rho < 0).sum()),
            "n_runs_abs_rho_ge_0.6": int((np.abs(rho) >= 0.6).sum()),
            "local_cost_pattern_mean_pairwise_spearman": mean_pairwise_spearman(cost),
            "local_cost_mean_by_agent": cost.mean(0).tolist()}


def analyse_c10() -> dict:
    o = {"campaign": "c10_communication", "commit": COMMIT, "status": "exploratory (protocol section 9): CIs only; "
         "equivalence only by TOST, margin +-5 s",
         "design": "frozen c04 policies, 10 runs per method, 10 stochastic episodes (seeds 70000-70009), the same "
                   "episodes for every message-loss probability p (paired)"}
    types = json.loads((OUT / "c06_analysis.json").read_text())["intersection_types"]
    loss, ta = {}, {}
    for m in GATED:
        c = json.loads((C10 / f"comm_{m}.json").read_text())
        runs = sorted(c["runs"].items(), key=lambda kv: _seed_of(kv[0]))
        P = [str(p) for p in c["fail_probs"]]
        A = np.array([[r["by_fail_prob"][p]["avg_travel_time"] for p in P] for _, r in runs])
        Mg = np.array([[r["by_fail_prob"][p]["comm_per_agent_step"] for p in P] for _, r in runs])
        J = np.array([[r["by_fail_prob"][p]["J_sum"] for p in P] for _, r in runs])
        loss[m] = {"att_by_p": {p: desc(A[:, j]) for j, p in enumerate(P)},
                   "msgs_delivered_by_p": {p: float(Mg[:, j].mean()) for j, p in enumerate(P)},
                   "change_vs_p0": {p: paired(A[:, j], A[:, 0]) for j, p in enumerate(P) if j},
                   "J_sum_change_p1_vs_p0": desc(J[:, -1] - J[:, 0]),
                   "spearman_att_vs_p_per_run_mean": float(np.mean([stats.spearmanr(c["fail_probs"], a).statistic for a in A]))}
        T = [r["traffic_analysis"] for _, r in runs]
        t = {"n_agent_decisions_per_run": T[0]["n_agent_decisions"],
             "transmit_rate": desc([x["transmit_rate"] for x in T]),
             "share_decisions_with_messages": desc([x["share_decisions_with_messages"] for x in T])}
        if any(x["corr_transmit_vs_local_queue"] is not None for x in T):
            Qr = np.array([x["transmit_rate_by_queue_quintile"] for x in T], float)
            t["transmit_rate_by_queue_quintile"] = {f"Q{j + 1}": desc(Qr[:, j]) for j in range(5)}
            t["Q5_minus_Q1"] = desc(Qr[:, 4] - Qr[:, 0])
            t["queue_quintile_edges_mean"] = np.mean([x["queue_quintile_edges"] for x in T], 0).tolist()
            t["pointbiserial_transmit_vs_local_queue"] = desc([x["corr_transmit_vs_local_queue"] for x in T])
            t["n_runs_negative_correlation"] = int(sum(x["corr_transmit_vs_local_queue"] < 0 for x in T))
            sw = np.array([[x["switch_rate_with_messages"], x["switch_rate_without_messages"]] for x in T], float)
            t["switch_rate_with_messages"] = desc(sw[:, 0])
            t["switch_rate_without_messages"] = desc(sw[:, 1])
            t["switch_with_minus_without"] = paired(sw[:, 0], sw[:, 1])
            E = np.array([x["edge_activation_rate"] for x in T], float)
            G = np.array([x["agent_transmission_rate"] for x in T], float)
            t["R1_04_edge_stability"] = stability(E)
            t["R1_04_agent_stability"] = stability(G)
            t["between_seed_sd_of_overall_rate"] = float(G.mean(1).std(ddof=1))
            t["mean_within_seed_sd_of_agent_rates"] = float(G.std(1, ddof=1).mean())
            t["rate_by_intersection_type"] = {ty: desc(G[:, [int(i) for i, v in types.items() if v["type"] == ty]].mean(1))
                                              for ty in ("corner", "edge", "interior")}
            t["agent_rate_mean_over_seeds"] = G.mean(0).tolist()
            t["post_hoc_structure"] = structure_post_hoc(m, G)
        else:
            sw = np.array([x["switch_rate_with_messages"] for x in T], float)
            t["switch_rate_with_messages"] = desc(sw)
            t["note"] = "no gate: every agent transmits at every decision, so the gate analyses are undefined"
        ta[m] = t
    o["message_loss"] = loss
    o["traffic_analysis"] = ta
    o["traffic_analysis_caveat"] = ("Associations in the learned stochastic policy on 10 episodes (p = 0); not causal. "
                                    "Switching and received messages are both related to traffic, so the switch-rate "
                                    "difference is not an effect of the messages; the p = 1 evaluation is the "
                                    "interventional test of whether messages change control.")
    # NashGAT-MARL trained with 30% message loss (5 seeds); its nominal evaluation runs at p = 0.3
    f, ref = "nashgat_fail0.3", X("nashgat", S5, "comm_fail_0.3")
    o["trained_with_loss"] = {
        "att_eval_p0.3": desc(X(f, S5)), "c04_nashgat_eval_p0.3_s0-4": desc(ref),
        "c04_nashgat_nominal_p0_s0-4": desc(X("nashgat", S5)),
        "trained_minus_c04_both_at_p0.3": welch(X(f, S5), ref),
        "trained_minus_c04_nominal": welch(X(f, S5), X("nashgat", S5)),
        "msgs_attempted": desc(X(f, S5, k="comm_attempted_per_agent_step")),
        "msgs_delivered": desc(X(f, S5, k="comm_per_agent_step")),
        "c04_msgs_attempted_at_p0.3": desc(X("nashgat", S5, "comm_fail_0.3", "comm_attempted_per_agent_step")),
        "greedy": desc(X(f, S5, "nominal_greedy")), "greedy_above_fixedtime": int((X(f, S5, "nominal_greedy") > FIXEDTIME).sum()),
        "note": "c04 p = 0.3 condition: 10 episodes (seeds 23000-23009); the trained-with-loss runs: 20 episodes "
                "(seeds 20000-20019) at p = 0.3. Unpaired; Welch on run means."}
    return o


# ------------------------------------------------------------------------------------- practical
def practical(c05, c08, c10) -> dict:
    c04 = json.loads((OUT / "c04_analysis.json").read_text())
    f1 = {r["b"]: {"diff": r["diff_a_minus_b"], "p_holm": r["p_holm"]} for r in c04["F1_confirmatory"]}
    return {
        "internal_component_effects": {
            "regulariser_lambda_gt_0_vs_0": next(r for r in c08["R1_05_ablation_family_att"] if r["variant"] == "nashgat_no_nash"),
            "gates_vs_static_graph": {"att": next(r for r in c08["R1_05_ablation_family_att"] if r["variant"] == "nashgat_static_graph"),
                                      "msgs": c08["secondary_ci_only"]["nashgat_static_graph"]["msgs_delivered"]},
            "attention_vs_mean": next(r for r in c08["R1_05_ablation_family_att"] if r["variant"] == "nashgat_no_attention"),
            "attention_vs_mean_greedy": c08["secondary_ci_only"]["nashgat_no_attention"]["greedy_att"],
            "gnn_vs_mlp_actor": next(r for r in c08["R1_05_ablation_family_att"] if r["variant"] == "nashgat_no_gnn"),
            "messages_removed_at_test_time": c10["message_loss"]["nashgat"]["change_vs_p0"]["1.0"]},
        "against_baselines": {
            "c04_F1_confirmatory_250_episodes": f1,
            "c05_at_1000_episodes": c05["budget_between_methods"],
            "messages_vs_gnn_mappo_c04": c04["communication"]["reductions_nominal_stochastic"]["nashgat_vs_gnn_mappo"],
            "messages_vs_mix_gat_mappo_c04": c04["communication"]["reductions_nominal_stochastic"]["nashgat_vs_mix_gat_mappo"]}}


# ---------------------------------------------------------------------------------------- tables
def fm(d, nd=1):
    lo, hi = d["t_ci95"]
    return f"{d['mean']:.{nd}f}\\ci{{{lo:.{nd}f}}}{{{hi:.{nd}f}}}".replace("-", "$-$")


def fd(w, nd=1, key="welch_ci95"):
    lo, hi = w[key]
    v = w.get("diff", w.get("diff_a_minus_b", w.get("mean_change")))
    return f"{v:+.{nd}f}\\ci{{{lo:.{nd}f}}}{{{hi:.{nd}f}}}".replace("-", "$-$")


def fp(p):
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return f"${p / 10 ** e:.0f}\\times10^{{{e}}}$"
    return f"{p:.3f}"


def write_tables(c05, c08, c10) -> None:
    L = ["\\begin{tabular}{lccccc}", "\\toprule",
         ("\\textbf{Variant} ($n$) & \\textbf{ATT (s)} & $\\boldsymbol{\\Delta}$ \\textbf{vs.\\ full (s)} & "
          "$\\boldsymbol{p_{\\mathrm{Holm}}}$ / TOST & \\textbf{Greedy ATT (s)} & \\textbf{Msgs/agent} \\\\"), "\\midrule"]
    pr = c08["profiles"]
    L.append(f"NashGAT-MARL, full (10) & {fm(pr['nashgat_s0-9']['att'])} & --- & --- & "
             f"{pr['nashgat_s0-9']['greedy_att']['mean']:.0f} ({pr['nashgat_s0-9']['greedy_above_fixedtime']}) & {pr['nashgat_s0-9']['msgs_delivered']['mean']:.2f} \\\\")
    for r in c08["R1_05_ablation_family_att"]:
        k = r["variant"]
        tag = fp(r["p_holm5"]) + (" / eq." if r["equivalent_tost5"] else "")
        L.append(f"{LABEL[k]} (10) & {fm(pr[k]['att'])} & {fd(r, key='welch_ci95')} & {tag} & "
                 f"{pr[k]['greedy_att']['mean']:.0f} ({pr[k]['greedy_above_fixedtime']}) & {pr[k]['msgs_delivered']['mean']:.2f} \\\\")
    L.append("\\midrule")
    L.append(f"NashGAT-MARL, full, seeds 0--4 (5) & {fm(pr['nashgat_s0-4']['att'])} & --- & --- & "
             f"{pr['nashgat_s0-4']['greedy_att']['mean']:.0f} ({pr['nashgat_s0-4']['greedy_above_fixedtime']}) & {pr['nashgat_s0-4']['msgs_delivered']['mean']:.2f} \\\\")
    for r in c08["sweeps_att_ci_only"]:
        k = r["variant"]
        tag = "CI only" + (" / eq." if r["p_tost_margin5"] < 0.05 else "")
        L.append(f"{LABEL[k]} (5) & {fm(pr[k]['att'])} & {fd(r, key='welch_ci95')} & {tag} & "
                 f"{pr[k]['greedy_att']['mean']:.0f} ({pr[k]['greedy_above_fixedtime']}) & {pr[k]['msgs_delivered']['mean']:.2f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "c08_table.tex").write_text("\n".join(L) + "\n")

    L = ["\\begin{tabular}{llccc}", "\\toprule",
         "\\textbf{Question} & \\textbf{Condition} ($n=5$) & \\textbf{ATT (s)} & $\\boldsymbol{\\Delta}$ \\textbf{(s)} & \\textbf{Greedy ATT (s)} \\\\",
         "\\midrule"]
    for m in ("ippo", "mappo", "nashgat"):
        b = c05["budget"][m]
        L.append(f"{'Training budget' if m == 'ippo' else ''} & {LABEL[m]}, 250 episodes (c04) & {fm(b['att_250'])} & & {b['greedy_250']['mean']:.0f} ({b['greedy_above_fixedtime_250']}) \\\\")
        L.append(f" & {LABEL[m]}, 1000 episodes & {fm(b['att_1000'])} & {fd(b['change_1000_minus_250'], key='t_ci95')}$^a$ & "
                 f"{b['greedy_1000']['mean']:.0f} ({b['greedy_above_fixedtime_1000']}) \\\\")
    L.append("\\midrule")
    cr = c05["critic_vs_reward"]
    L.append(f"Reward vs.\\ critic & IPPO, local critic (c04) & {fm(cr['ippo'])} & & {cr['greedy']['ippo']['mean']:.0f} \\\\")
    L.append(f" & IPPO, central critic & {fm(cr['ippo_central'])} & {fd(cr['central_minus_local_critic_individual_reward'])}$^b$ & {cr['greedy']['ippo_central']['mean']:.0f} \\\\")
    L.append(f" & MAPPO, team reward, central critic (c04) & {fm(cr['mappo'])} & {fd(cr['team_minus_individual_reward_central_critic'])}$^c$ & {cr['greedy']['mappo']['mean']:.0f} \\\\")
    L.append("\\midrule")
    for m, gap in (("mix_mappo", "nash_mappo"), ("mix_gat_mappo", "nashgat")):
        a = c05["alpha_sweep"][m]
        for k in ("0.1", "1/3 (c04)", "0.5"):
            lab = "$\\alpha=" + k.replace(" (c04)", "$ (c04)") + ("$" if "c04" not in k else "")
            first = "Mixing coefficient" if (m == "mix_mappo" and k == "0.1") else ""
            L.append(f"{first} & {LABEL[m]}, {lab} & {fm(a['att'][k])} & {fd(a[f'gap_method_{gap}_minus_mixing'][k])}$^d$ & {a['greedy'][k]['mean']:.0f} \\\\")
    mp = c05["matched_pair_lambda1_alpha0.5"]
    L.append(f" & NashGAT-MARL $\\lambda=1$ vs.\\ Mix-GAT-MAPPO $\\alpha=0.5$ & {fm(mp['nashgat_lambda1.0'])} & {fd(mp['gap_minus_mixing'])}$^e$ & \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "c05_table.tex").write_text("\n".join(L) + "\n")

    L = ["\\begin{tabular}{lccccc}", "\\toprule",
         "\\textbf{Message loss} $p$ & \\textbf{0} & \\textbf{0.1} & \\textbf{0.3} & \\textbf{0.5} & \\textbf{1 (no messages)} \\\\", "\\midrule"]
    for m in ("nashgat", "mix_gat_mappo", "gnn_mappo"):
        lo = c10["message_loss"][m]
        L.append(f"{LABEL[m]}: ATT (s) & {lo['att_by_p']['0.0']['mean']:.1f} & " +
                 " & ".join(fd(lo['change_vs_p0'][p], 2, 't_ci95') for p in ("0.1", "0.3", "0.5", "1.0")) + " \\\\")
        L.append("\\quad messages/agent & " + " & ".join(f"{lo['msgs_delivered_by_p'][p]:.2f}" for p in ("0.0", "0.1", "0.3", "0.5", "1.0")) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "c10_table.tex").write_text("\n".join(L) + "\n")


# --------------------------------------------------------------------------------------- figures
def write_figures(c05, c08, c10) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    ink, grid, ref = "#1a1a1a", "#e5e5e5", "#9c9c9c"
    col = {"ippo": "#257de0", "mappo": "#f47230", "nashgat": "#00b894", "mix_gat_mappo": "#257de0", "gnn_mappo": "#f47230"}
    mk = {"ippo": "o", "mappo": "s", "nashgat": "^", "mix_gat_mappo": "o", "gnn_mappo": "s"}
    FIG.mkdir(parents=True, exist_ok=True)

    def save(fig, stem):
        fig.tight_layout()
        fig.savefig(FIG / f"{stem}.pdf")
        fig.savefig(FIG / f"{stem}.png", dpi=300)
        plt.close(fig)

    # c08: per-seed ATT of the full model, the ablations and the sweeps
    rows = [("NashGAT-MARL (full)", c08["profiles"]["nashgat_s0-9"]["att"])]
    rows += [(LABEL[r["variant"]].replace("$", "").replace("\\lambda", "λ").replace("\\mu", "μ").replace("\\ ", " "),
              c08["profiles"][r["variant"]]["att"]) for r in c08["R1_05_ablation_family_att"]]
    rows += [(LABEL[r["variant"]].replace("$", "").replace("\\lambda", "λ").replace("\\mu", "μ") + " (5 seeds)",
              c08["profiles"][r["variant"]]["att"]) for r in c08["sweeps_att_ci_only"]]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    full = c08["profiles"]["nashgat_s0-9"]["att"]["mean"]
    ax.axvline(full, color=ref, lw=0.8, zorder=0)
    ax.axvspan(full - 5, full + 5, color="#f2f2f2", zorder=0, lw=0)
    for i, (lab, d) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.scatter(d["per_seed"], [y] * len(d["per_seed"]), s=14, color=col["nashgat"] if i else ink, alpha=0.7, lw=0)
        lo, hi = d["t_ci95"]
        ax.plot([lo, hi], [y + 0.28] * 2, color=ink, lw=1.2)
        ax.plot([d["mean"]] * 2, [y + 0.18, y + 0.38], color=ink, lw=1.6)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlabel("Average travel time, stochastic evaluation (s)")
    ax.grid(axis="x", color=grid, lw=0.6)
    save(fig, "c08_ablations")

    # c05: training budget 250 -> 1000, per seed
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    for m in ("ippo", "mappo", "nashgat"):
        b = c05["budget"][m]
        for y0, y1 in zip(b["att_250"]["per_seed"], b["att_1000"]["per_seed"]):
            ax.plot([250, 1000], [y0, y1], color=col[m], lw=0.8, alpha=0.45)
        ax.plot([250, 1000], [b["att_250"]["mean"], b["att_1000"]["mean"]], color=col[m], lw=2, marker=mk[m], ms=6, mec="white", mew=1)
        ax.annotate(LABEL[m], (1000, b["att_1000"]["mean"]), xytext=(8, {"ippo": -4, "mappo": -2, "nashgat": 6}[m]),
                    textcoords="offset points", va="center", color=ink)
    ax.set_xscale("log")
    ax.set_xticks([250, 1000], ["250", "1000"])
    ax.minorticks_off()
    ax.set_xlim(200, 2200)
    ax.set_xlabel("Training episodes")
    ax.set_ylabel("ATT, stochastic evaluation (s)")
    ax.grid(axis="y", color=grid, lw=0.6)
    save(fig, "c05_budget")

    # c10: (a) ATT change against message loss; (b) transmission rate by sender-queue quintile
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.8))
    ps = [0.0, 0.1, 0.3, 0.5, 1.0]
    for m in ("nashgat", "mix_gat_mappo", "gnn_mappo"):
        lo = c10["message_loss"][m]
        y = [0.0] + [lo["change_vs_p0"][str(p)]["mean_change"] for p in ps[1:]]
        e = [[0.0] + [y[j] - lo["change_vs_p0"][str(p)]["t_ci95"][0] for j, p in enumerate(ps) if j],
             [0.0] + [lo["change_vs_p0"][str(p)]["t_ci95"][1] - y[j] for j, p in enumerate(ps) if j]]
        off = {"nashgat": -0.015, "mix_gat_mappo": 0.0, "gnn_mappo": 0.015}[m]
        a1.errorbar([x + off for x in ps], y, yerr=e, color=col[m], marker=mk[m], ms=5, mec="white", mew=0.8, lw=1.5, capsize=2, label=LABEL[m])
    a1.axhline(0, color=ref, lw=0.8, zorder=0)
    a1.set_xlabel("Message-loss probability $p$ (1 = no messages)")
    a1.set_ylabel("ATT change from $p=0$ (s)")
    a1.legend(frameon=False, fontsize=7)
    a1.grid(axis="y", color=grid, lw=0.6)
    for m in ("nashgat", "mix_gat_mappo"):
        q = c10["traffic_analysis"][m]["transmit_rate_by_queue_quintile"]
        y = [q[f"Q{j}"]["mean"] for j in range(1, 6)]
        e = [[y[j - 1] - q[f"Q{j}"]["t_ci95"][0] for j in range(1, 6)], [q[f"Q{j}"]["t_ci95"][1] - y[j - 1] for j in range(1, 6)]]
        a2.errorbar([j + (-0.05 if m == "nashgat" else 0.05) for j in range(1, 6)], y, yerr=e, color=col[m], marker=mk[m], ms=5, mec="white", mew=0.8, lw=1.5, capsize=2, label=LABEL[m])
    a2.set_xticks(range(1, 6), ["Q1\n(short)", "Q2", "Q3", "Q4", "Q5\n(long)"])
    a2.set_xlabel("Quintile of the sender's local queue")
    a2.set_ylabel("Transmission rate")
    a2.set_ylim(0, 0.6)
    a2.legend(frameon=False, fontsize=7)
    a2.grid(axis="y", color=grid, lw=0.6)
    save(fig, "c10_communication")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    au = audit()
    ops = operations()
    au["pythonpath_c10"] = {
        "observation": "first attempt of comm_gnn_mappo, comm_nashgat and comm_mix_gat_mappo (2026-12-05T09:57Z): "
                       "rc 1 after 3.4 s, ModuleNotFoundError: No module named 'nashgat' raised in "
                       "common.verify_run, before any policy was loaded or any episode simulated",
        "cause": "at commit 128ae4c, scripts/revision/comm_eval.py puts only scripts/revision on sys.path; "
                 "common.verify_run imports nashgat.envs.cityflow_backend before common.load_run adds the repository "
                 "root. The other scripts of c09, c11 and c12 add the root themselves (run_traffic.py, run_br.py, "
                 "transfer_eval.py, benchmark.py, regime_eval.py).",
        "correction": "in the next Colab session (environment check 2026-12-05T19:08Z) PYTHONPATH was set to the "
                      "repository checkout before the campaign cell; the three jobs were re-run with the same command "
                      "(same cmd_sha256 in the markers) and succeeded (19:30Z-20:31Z)",
        "provenance": "an environment variable only: the manifest records commit 128ae4c, git_dirty false and the code "
                      "fingerprint of that commit; no file was modified; p = 0 results are bit-identical to the c04 "
                      "cross-evaluation in CityFlow on the same seeds"}
    (OUT / "c05_c08_c10_audit.json").write_text(json.dumps({"audit": au, "operations": ops}, indent=1, default=float))
    if not au["ok"]:
        raise SystemExit(f"audit failed: {au['problems'][:10]}")
    c08, c05, c10 = analyse_c08(), analyse_c05(), analyse_c10()
    c10["practical_summary"] = practical(c05, c08, c10)
    for name, o in (("c05", c05), ("c08", c08), ("c10", c10)):
        o["operations"] = ops[{"c05": "c05_reward_mixing", "c08": "c08_ablations", "c10": "c10_communication"}[name]]
        (OUT / f"{name}_analysis.json").write_text(json.dumps(o, indent=1, default=float))
    write_tables(c05, c08, c10)
    write_figures(c05, c08, c10)
    print(json.dumps({"audit_ok": au["ok"], "n_checks": len(au["checks"])}, indent=1))


if __name__ == "__main__":
    main()
