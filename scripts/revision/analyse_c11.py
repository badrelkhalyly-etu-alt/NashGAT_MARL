"""Audit and analysis of the exploratory campaign c11_scalability (commit 128ae4c, CityFlow deterministic-v1,
frozen protocol v1.1). No simulation is run here.

    python scripts/revision/analyse_c11.py

Outputs (results/revision/analysis/): c11_audit.json, c11_analysis.json, c11_table.tex, c11_cost_table.tex;
figure results/revision/figures/c11_scalability.{pdf,png}.

Statistical status (protocol v1.1, section 9): c11 is exploratory. No confirmatory test and no Holm family;
every comparison is reported with a 95% confidence interval. The unit is the training run (Hangzhou: 5 runs
per method; transfer: the 10 c04 runs per method, each the mean of 5 episodes; New York fine-tuning: 3 runs
per method). Between independent groups: Welch intervals (Mann-Whitney and Hedges' g as sensitivity for the
Hangzhou comparisons); within the same model: paired t-intervals.

Evaluation seeds (they differ between parts of the design, by construction of run_campaign.py at 128ae4c):
  * Hangzhou training: CRN seeds 20000-20019 (20 stochastic episodes), 21000 (greedy);
  * zero-shot transfer (transfer_eval.py): seeds 80000-80004 for every run of every method (paired between
    methods and cities);
  * New York fine-tuning (run_traffic.py --eval-protocol crn): seeds 20000-20004 and 21000 (greedy);
  * c04 Hangzhou transfer (robustness suite): seeds 28000-28009.
Fine-tuned and zero-shot New York values therefore come from the same initial model but different episode
seeds. The size of a pure seed-set effect is estimated, not assumed: (i) the same 30 c04 models evaluated on
Hangzhou with seeds 28000-28009 (c04) and 80000-80004 (c11), paired by model; (ii) the first training episode
of each fine-tuning run, which is collected with the unmodified c04 actor (update after the rollout) on a
third seed, compared with that model's zero-shot value.
Costs come from single-episode benchmarks run alone on the machine (bench jobs are exclusive) and are
descriptive; the memory figure is the process resident set size after each method, methods run in sequence in
one process, so it is an upper bound and not an exact per-method attribution.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyse_c04 import compare  # noqa: E402
from manifest import verify  # noqa: E402

ROOT = HERE.parents[1]
COLAB = ROOT / "results/revision/colab/commit_128ae4c022"
C04, C11 = COLAB / "c04_cityflow_main", COLAB / "c11_scalability"
SESSION = COLAB / "session_logs/2026-12-06T175051Z"
OUT = ROOT / "results/revision/analysis"
FIG = ROOT / "results/revision/figures"
COMMIT = "128ae4c022a4c14313676ca47ef672388c274d5b"
MODULE = "a48c34761fd89c97f6f904cbc91430a4ccf9f49da5b0595c6901a74937c5a143"
WHEEL = "59d87f03b8b24b36bc3d062e6c3fbfb7db57972a5347afa8ae5559ef3b47a791"
SIM = {"cityflow_variant": "deterministic-v1", "cityflow_module_sha256": MODULE}
MAIN5 = ["ippo", "mappo", "gnn_mappo", "nash_mappo", "nashgat"]
TRANSFER = ["ippo", "mappo", "nashgat"]
FT = ["ippo", "nashgat"]
S3, S5, S10 = [0, 1, 2], list(range(5)), list(range(10))
CITIES = ["jinan", "hangzhou", "newyork"]
LABEL = {"ippo": "IPPO", "mappo": "MAPPO", "gnn_mappo": "GNN-MAPPO", "nash_mappo": "Nash-MAPPO",
         "nashgat": "NashGAT-MARL"}
CITY = {"jinan": "Jinan 3x4", "hangzhou": "Hangzhou 4x4", "newyork": "New York 28x7"}
NON_SCIENTIFIC = {"algo.name", "args.tag", "args.out", "args.robust_eval_episodes", "args.skip_robustness",
                  "args.init_actor", "identity.config_sha256", "identity.init_actor_sha256"}
EXPECTED_HZ = {"args.city": "hangzhou", "env.roadnet": "Hangzhou/4_4/roadnet_4_4.json",
               "env.flow": "Hangzhou/4_4/anon_4_4_hangzhou_real.json"}
EXPECTED_NY = {"args.city": "newyork", "env.roadnet": "NewYork/28_7/roadnet_28_7.json",
               "env.flow": "NewYork/28_7/anon_28_7_newyork_real_double.json", "algo.episodes": 50,
               "args.episodes": 50, "args.eval_episodes": 5}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def flat(d: dict, p: str = "") -> dict:
    o = {}
    for k, v in d.items():
        if isinstance(v, dict) and k != "simulator":
            o.update(flat(v, f"{p}{k}."))
        else:
            o[f"{p}{k}"] = v
    return o


def tci(x) -> list[float]:
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


def desc(x) -> dict:
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "t_ci95": tci(x), "min": float(x.min()),
            "max": float(x.max()), "per_run": x.tolist()}


def welch(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = stats.ttest_ind(a, b, equal_var=False)
    ci = r.confidence_interval(0.95)
    return {"diff": float(a.mean() - b.mean()), "welch_ci95": [float(ci.low), float(ci.high)], "p_welch": float(r.pvalue)}


def paired(a, b) -> dict:
    d = np.asarray(a, float) - np.asarray(b, float)
    return {"mean_change": float(d.mean()), "t_ci95": tci(d), "p_paired": float(stats.ttest_1samp(d, 0).pvalue),
            "n_runs_higher": int((d > 0).sum()), "per_run": d.tolist()}


def hz_dir(m: str, s: int) -> Path:
    return C11 / "hangzhou" / m / f"seed{s}"


def ft_dir(m: str, s: int) -> Path:
    return C11 / "newyork" / f"{m}_ft50" / f"seed{s}"


def c04_dir(m: str, s: int) -> Path:
    return C04 / "runs" / m / f"seed{s}"


def ev(d: Path, cond: str = "nominal_stochastic", k: str = "avg_travel_time") -> float:
    return json.loads((d / "eval.json").read_text())[cond][k]


def transfer(m: str, city: str) -> dict:
    return json.loads((C11 / f"transfer_{m}_{city}.json").read_text())


def transfer_runs(m: str, city: str) -> list[dict]:
    """Runs of a transfer file ordered by c04 seed 0-9."""
    t = transfer(m, city)["runs"]
    return [t[next(k for k in t if k.replace("\\", "/").endswith(f"/{m}/seed{s}"))] for s in S10]


# ------------------------------------------------------------------------------------------ audit
def _run_checks(check, d: Path, base: Path, expected: dict, episodes: int, n_eval: int) -> int:
    """Identity, outputs, configuration and evaluation of one c11 training run; returns verified .pt count."""
    done = json.loads((d / "DONE.json").read_text())
    idn = done["identity"]
    check(f"{d.relative_to(C11)}: identity", idn["commit"] == COMMIT and idn["dirty"] is False and idn["simulator"] == SIM
          and done["eval_protocol"] == "crn" and done["episodes"] == episodes, idn)
    miss = [f for f, h in done["outputs"].items()
            if ((d / f).exists() and sha(d / f) != h) or (not (d / f).exists() and not f.endswith(".pt"))]
    check(f"{d.relative_to(C11)}: DONE outputs", not miss, miss)
    ri = json.loads((d / "RUN_IDENTITY.json").read_text())
    check(f"{d.relative_to(C11)}: RUN_IDENTITY", ri["commit"] == COMMIT and ri["config_sha256"] == idn["config_sha256"], ri)
    cf, cb = flat(json.loads((d / "config.json").read_text())), flat(json.loads((base / "config.json").read_text()))
    diff = {k: cf.get(k) for k in set(cf) | set(cb) if cf.get(k) != cb.get(k) and k not in NON_SCIENTIFIC}
    ok = set(diff) == set(expected) and all(str(diff[k]).replace("\\", "/").endswith(str(v)) for k, v in expected.items())
    check(f"{d.relative_to(C11)}: config = c04 {base.parent.name}/{base.name} + network change only", ok, diff)
    e = json.loads((d / "eval.json").read_text())
    check(f"{d.relative_to(C11)}: evaluation ({n_eval} stochastic + 1 greedy, conservation)",
          e["nominal_stochastic"]["n_episodes"] == n_eval and e["nominal_greedy"]["n_episodes"] == 1
          and e["nominal_stochastic"]["conservation_ok"] == 1 and e["nominal_greedy"]["conservation_ok"] == 1, "")
    h = pd.read_csv(d / "history.csv")
    check(f"{d.relative_to(C11)}: history length {episodes}", h.episode.tolist() == list(range(episodes)), len(h))
    return sum((d / f).exists() for f in done["outputs"] if f.endswith(".pt"))


def audit() -> dict:
    a: dict = {"checks": {}, "problems": []}
    P = a["problems"]

    def check(name, ok, detail=""):
        a["checks"][name] = bool(ok)
        if not ok:
            P.append(f"{name}: {detail}")

    bad = verify(C11, allow_missing_checkpoints=True)
    check("manifest hashes", not bad, bad[:3])
    m = json.loads((C11 / "MANIFEST.json").read_text())
    check(f"manifest commit {COMMIT[:10]}, clean checkout", m["git_commit"] == COMMIT and m["git_dirty"] is False,
          (m["git_commit"], m["git_dirty"]))
    st = json.loads((C11 / "CAMPAIGN_STATUS.json").read_text())
    c = st["counts"]
    check("all 40 jobs complete", st["complete"] and c["jobs"] == c["complete"] == 40 and not st["failed"]
          and not st["blocked"], c)
    check("campaign identity commit", json.loads((C11 / "CAMPAIGN_IDENTITY.json").read_text())["commit"] == COMMIT, "")
    nbad, n = 0, 0
    for mk in sorted((C11 / "markers").glob("*.json")):
        k = json.loads(mk.read_text())
        o = C11 / k["output"]
        n += 1
        nbad += not (k["rc"] == 0 and k["commit"] == COMMIT and o.exists() and sha(o) == k["output_sha256"])
    check("markers (rc 0, commit, output hash)", nbad == 0 and n == 40, f"{nbad} bad of {n}")
    logs = list((C11 / "logs").glob("*.log"))
    multi = [f.stem for f in logs if len(re.findall(r"^=== start", f.read_text(errors="replace"), re.MULTILINE)) > 1]
    check("one attempt per job (no failure, no resume)", len(logs) == 40 and not multi, multi)
    n_pt = 0
    for mth in MAIN5:
        for s in S5:
            n_pt += _run_checks(check, hz_dir(mth, s), c04_dir(mth, s), EXPECTED_HZ, 250, 20)
    for mth in FT:
        for s in S3:
            d = ft_dir(mth, s)
            n_pt += _run_checks(check, d, c04_dir(mth, s), EXPECTED_NY, 50, 5)
            init = json.loads((d / "config.json").read_text())["identity"]["init_actor_sha256"]
            src = json.loads((c04_dir(mth, s) / "DONE.json").read_text())["outputs"]["model.pt"]
            check(f"newyork/{mth}_ft50/seed{s}: initial actor = c04 {mth}/seed{s} model.pt", init == src, (init, src))
            check(f"newyork/{mth}_ft50/seed{s}: evaluation seeds 20000-20004 (crn, cond 0)",
                  json.loads((d / "config.json").read_text())["args"]["eval_seed_base"] == 20000, "")
    a["checks"]["n_checkpoints_verified_locally"] = n_pt
    # zero-shot transfer: the evaluated models are the c04 runs; same seeds everywhere
    for mth in TRANSFER:
        for city in ("hangzhou", "newyork"):
            t = transfer(mth, city)
            check(f"transfer_{mth}_{city}: design", t["city"] == city and t["backend"] == "cityflow" and t["flow"] == "real"
                  and t["seeds"] == list(range(80000, 80005)) and len(t["runs"]) == 10, t["seeds"])
            rs = transfer_runs(mth, city)
            nid = sum(r["identity"] != json.loads((c04_dir(mth, s) / "DONE.json").read_text())["identity"]
                      for s, r in zip(S10, rs))
            check(f"transfer_{mth}_{city}: runs are the c04 runs (DONE identity)", nid == 0, nid)
            check(f"transfer_{mth}_{city}: 5 episodes per run, conservation", all(
                r["eval"]["n_episodes"] == 5 and r["eval"]["conservation_ok"] == 1 for r in rs), "")
    # benchmarks
    for city in CITIES:
        b = json.loads((C11 / f"benchmark_{city}.json").read_text())
        check(f"benchmark_{city}: CityFlow, one thread, CPU, 5 methods", b["backend"] == "cityflow" and b["torch_threads"] == 1
              and b["cuda"] is False and list(b["methods"]) == MAIN5, "")
    iv = []
    for mk in (C11 / "markers").glob("*.json"):
        k = json.loads(mk.read_text())
        e = datetime.fromisoformat(k["finished_utc"].replace("Z", "+00:00"))
        iv.append((k["job"], e - timedelta(seconds=k["wall_s"]), e))
    bench = [x for x in iv if x[0].startswith("bench_")]
    others = [x for x in iv if not x[0].startswith("bench_")]
    tol = timedelta(seconds=2)  # finished_utc has one-second resolution
    overlap = [(b[0], o[0]) for b in bench for o in iv if o is not b and o[1] < b[2] - tol and o[2] > b[1] + tol]
    check("benchmarks ran alone (no other job overlapping)", not overlap and max(b[2] for b in bench) <= min(o[1] for o in others) + tol,
          overlap)
    # same scheduled demand in every evaluation of a city
    sched = {"hangzhou": {ev(hz_dir(mm, s), k="n_scheduled_total") for mm in MAIN5 for s in S5}
             | {r["eval"]["n_scheduled_total"] for mm in TRANSFER for r in transfer_runs(mm, "hangzhou")},
             "newyork": {ev(ft_dir(mm, s), k="n_scheduled_total") for mm in FT for s in S3}
             | {r["eval"]["n_scheduled_total"] for mm in TRANSFER for r in transfer_runs(mm, "newyork")}}
    check("same scheduled demand within each city (training, transfer, fine-tuning)",
          all(len(v) == 1 for v in sched.values()), sched)
    a["checks"]["n_scheduled_vehicles"] = {k: next(iter(v)) for k, v in sched.items()}
    mod = json.loads((SESSION / "cityflow_module.json").read_text())
    check("session: CityFlow module and wheel", mod["module_sha256"] == MODULE and mod["variant"] == "deterministic-v1"
          and list(mod["wheels"].values()) == [WHEEL], mod)
    check("session: wheel installed from the content-addressed cache",
          "installed from cache" in next(SESSION.glob("cityflow_build_*.log")).read_text(), "")
    check("session: campaign return code 0", json.loads((SESSION / "campaign_return_codes.json").read_text())
          == {"c11_scalability": 0}, "")
    a["ok"] = not P
    return a


def operations() -> dict:
    iv = []
    for mk in (C11 / "markers").glob("*.json"):
        k = json.loads(mk.read_text())
        e = datetime.fromisoformat(k["finished_utc"].replace("Z", "+00:00"))
        iv.append((k["job"], e - timedelta(seconds=k["wall_s"]), e, k["wall_s"]))
    start, end = min(x[1] for x in iv), max(x[2] for x in iv)
    grp = {"bench": "bench_", "hangzhou_training": "hz_", "transfer": "transfer_", "newyork_finetuning": "ny_ft_"}
    return {"first_start_utc": start.isoformat(), "last_end_utc": end.isoformat(),
            "elapsed_h": (end - start).total_seconds() / 3600, "sum_job_wall_h": sum(x[3] for x in iv) / 3600,
            "by_group_process_h": {g: sum(x[3] for x in iv if x[0].startswith(p)) / 3600 for g, p in grp.items()},
            "workers": 8, "note": "one attempt per job; no interruption, no resume"}


# --------------------------------------------------------------------------------------- analysis
def analyse_hangzhou(rng) -> dict:
    o: dict = {"profiles": {}, "nashgat_vs": {}, "ippo_vs": {}, "variability_vs_jinan": {}, "training_end": {}}
    for m in MAIN5:
        def x(c="nominal_stochastic", k="avg_travel_time", m=m):
            return [ev(hz_dir(m, s), c, k) for s in S5]

        g = np.array(x("nominal_greedy"))
        o["profiles"][m] = {"att": desc(x()), "greedy_att": desc(g), "completed": desc(x(k="n_completed")),
                            "J_sum": desc(x(k="J_sum")), "msgs": desc(x(k="comm_per_agent_step")),
                            "episode_sd_mean": float(np.mean(x(k="avg_travel_time_episode_sd"))),
                            "train_h": desc([json.loads((hz_dir(m, s) / "DONE.json").read_text())["timings_s"]["train_s"] / 3600
                                             for s in S5])}
        jin = [ev(c04_dir(m, s)) for s in S5]
        o["variability_vs_jinan"][m] = {"sd_between_runs_hangzhou": float(np.std(x(), ddof=1)),
                                        "sd_between_runs_jinan_seeds0-4": float(np.std(jin, ddof=1)),
                                        "greedy_sd_hangzhou": float(g.std(ddof=1))}
        last = [pd.read_csv(hz_dir(m, s) / "history.csv").att_all.to_numpy() for s in S5]
        o["training_end"][m] = {"train_att_ep200-224": float(np.mean([h[200:225].mean() for h in last])),
                                "train_att_ep225-249": float(np.mean([h[225:250].mean() for h in last])),
                                "change_last_two_blocks": paired([h[225:250].mean() for h in last],
                                                                 [h[200:225].mean() for h in last])}
    hz = {m: o["profiles"][m]["att"]["per_run"] for m in MAIN5}
    for m in MAIN5:
        if m != "nashgat":
            o["nashgat_vs"][m] = compare(hz["nashgat"], hz[m], rng)
        if m != "ippo":
            o["ippo_vs"][m] = welch(hz[m], hz["ippo"])
    o["ranking"] = sorted(MAIN5, key=lambda m: o["profiles"][m]["att"]["mean"])
    o["jinan_gap_nashgat_minus_ippo_seeds0-4"] = welch([ev(c04_dir("nashgat", s)) for s in S5],
                                                       [ev(c04_dir("ippo", s)) for s in S5])
    return o


def analyse_transfer() -> dict:
    o: dict = {"by_city": {}, "between_methods": {}, "transfer_gap_hangzhou": {}, "seed_set_check_hangzhou": {}}
    for city in ("hangzhou", "newyork"):
        o["by_city"][city] = {}
        for m in TRANSFER:
            rs = transfer_runs(m, city)
            att = [r["eval"]["avg_travel_time"] for r in rs]
            jin = [ev(c04_dir(m, s)) for s in S10]
            o["by_city"][city][m] = {"att": desc(att), "completed": desc([r["eval"]["n_completed"] for r in rs]),
                                     "entry_backlog": desc([r["eval"]["n_entry_backlog"] for r in rs]),
                                     "msgs": desc([r["eval"]["comm_per_agent_step"] for r in rs]),
                                     "episode_sd_mean": float(np.mean([r["eval"]["avg_travel_time_episode_sd"] for r in rs])),
                                     "jinan_att_same_runs": desc(jin),
                                     "spearman_jinan_vs_target_across_runs": float(stats.spearmanr(jin, att).statistic)}
        a = {m: o["by_city"][city][m]["att"]["per_run"] for m in TRANSFER}
        o["between_methods"][city] = {"nashgat_minus_ippo": paired(a["nashgat"], a["ippo"]) | welch(a["nashgat"], a["ippo"]),
                                      "nashgat_minus_mappo": welch(a["nashgat"], a["mappo"]),
                                      "mappo_minus_ippo": welch(a["mappo"], a["ippo"])}
        # paired() over runs of different methods is not a pairing; keep only the Welch fields
        for k in o["between_methods"][city]:
            o["between_methods"][city][k] = {f: v for f, v in o["between_methods"][city][k].items()
                                             if f in ("diff", "welch_ci95", "p_welch")}
    for m in TRANSFER:
        t = o["by_city"]["hangzhou"][m]["att"]["per_run"]
        trained = [ev(hz_dir(m, s)) for s in S5]
        o["transfer_gap_hangzhou"][m] = welch(t, trained) | {"transferred_mean": float(np.mean(t)),
                                                            "trained_mean": float(np.mean(trained))}
        c04t = [ev(c04_dir(m, s), "transfer_hangzhou") for s in S10]
        o["seed_set_check_hangzhou"][m] = paired(t, c04t) | {"c04_seeds": "28000-28009", "c11_seeds": "80000-80004"}
    gaps = {m: o["transfer_gap_hangzhou"][m]["diff"] for m in TRANSFER}
    o["transfer_gap_hangzhou_nashgat_minus_ippo"] = gaps["nashgat"] - gaps["ippo"]
    return o


def analyse_finetune(tr: dict) -> dict:
    o: dict = {"runs": {}, "summary": {}, "seed_comparability": {}}
    for m in FT:
        zs, ep0, ft, ftg, comp_zs, comp_ft, curves = [], [], [], [], [], [], []
        for s in S3:
            z = tr["by_city"]["newyork"][m]["att"]["per_run"][s]
            h = pd.read_csv(ft_dir(m, s) / "history.csv")
            e = json.loads((ft_dir(m, s) / "eval.json").read_text())
            zs.append(z)
            ep0.append(float(h.att_all.iloc[0]))
            ft.append(e["nominal_stochastic"]["avg_travel_time"])
            ftg.append(e["nominal_greedy"]["avg_travel_time"])
            comp_zs.append(tr["by_city"]["newyork"][m]["completed"]["per_run"][s])
            comp_ft.append(e["nominal_stochastic"]["n_completed"])
            curves.append(h.att_all.tolist())
            o["runs"][f"{m}_s{s}"] = {
                "zero_shot_att_seeds80000": z, "train_episode0_att_unmodified_actor": ep0[-1],
                "finetuned_att_seeds20000": ft[-1], "finetuned_greedy_att": ftg[-1],
                "completed_zero_shot": comp_zs[-1], "completed_finetuned": comp_ft[-1],
                "train_att_ep0-4": float(h.att_all.iloc[:5].mean()), "train_att_ep45-49": float(h.att_all.iloc[45:].mean()),
                "first_episode_train_att_above_zero_shot_plus_50": next((int(i) for i, v in enumerate(h.att_all) if v > z + 50), None),
                "max_approx_kl": float(h.loss_kl.max()), "entropy_ep0": float(h.loss_ent.iloc[0]),
                "entropy_max": float(h.loss_ent.max()), "entropy_ep49": float(h.loss_ent.iloc[-1]),
                "train_h": json.loads((ft_dir(m, s) / "DONE.json").read_text())["timings_s"]["train_s"] / 3600}
        o["summary"][m] = {"zero_shot": desc(zs), "finetuned": desc(ft), "finetuned_greedy": desc(ftg),
                           "change_finetuned_minus_zero_shot": paired(ft, zs),
                           "completed_zero_shot": desc(comp_zs), "completed_finetuned": desc(comp_ft),
                           "train_curve_mean": np.mean(curves, axis=0).tolist()}
        o["seed_comparability"][m] = {"episode0_minus_zero_shot": paired(ep0, zs)}
    o["finetuned_nashgat_minus_ippo"] = welch(o["summary"]["nashgat"]["finetuned"]["per_run"],
                                              o["summary"]["ippo"]["finetuned"]["per_run"])
    sc = tr["seed_set_check_hangzhou"]
    o["seed_comparability"]["hangzhou_same_models_two_seed_sets_max_abs_mean_change"] = max(
        abs(sc[m]["mean_change"]) for m in TRANSFER)
    o["seed_comparability"]["newyork_episode_sd_zero_shot"] = {m: tr["by_city"]["newyork"][m]["episode_sd_mean"] for m in TRANSFER}
    return o


def analyse_costs() -> dict:
    o: dict = {"benchmark": {}, "critic_params_vs_agents": {}, "actor_params": {}}
    b = {c: json.loads((C11 / f"benchmark_{c}.json").read_text())["methods"] for c in CITIES}
    o["benchmark"] = b
    n = {c: b[c]["ippo"]["n_agents"] for c in CITIES}
    o["n_agents"] = n
    for m in MAIN5:
        cp = [b[c][m]["critic_params"] for c in CITIES]
        slope = (cp[2] - cp[0]) / (n["newyork"] - n["jinan"])
        o["critic_params_vs_agents"][m] = {"params": dict(zip(CITIES, cp)), "params_per_added_agent": slope,
                                           "linear_fit_exact": bool(cp[0] + slope * (n["hangzhou"] - n["jinan"]) == cp[1])}
        o["actor_params"][m] = sorted({b[c][m]["actor_params"] for c in CITIES})
    o["ratios_newyork"] = {
        "nashgat_over_gnn_inference": b["newyork"]["nashgat"]["inference_ms_per_decision"] / b["newyork"]["gnn_mappo"]["inference_ms_per_decision"],
        "nashgat_over_ippo_inference": b["newyork"]["nashgat"]["inference_ms_per_decision"] / b["newyork"]["ippo"]["inference_ms_per_decision"],
        "nashgat_update_s_over_mappo": b["newyork"]["nashgat"]["update_s"] / b["newyork"]["mappo"]["update_s"],
        "sim_share_of_episode": {m: b["newyork"][m]["sim_s"] / b["newyork"][m]["wall_s"] for m in MAIN5}}
    o["inference_growth_jinan_to_newyork"] = {m: b["newyork"][m]["inference_ms_per_decision"] / b["jinan"][m]["inference_ms_per_decision"]
                                              for m in MAIN5}
    o["decision_interval_s"] = 10
    o["notes"] = ("Single-episode, single-run benchmarks on a Colab CPU (one torch thread), run alone; descriptive. "
                  "Inference: median of 200 joint actor forward passes on one real observation, excluding the simulator. "
                  "rss_mb is the resident set size of the process after each method, methods in sequence in one "
                  "process: an upper bound, not an exact per-method attribution.")
    return o


def architecture(costs: dict, hz: dict, tr: dict) -> dict:
    b = costs["benchmark"]
    return {
        "shared_by_all_parameter_shared_actors": [
            ("actor size independent of the number of intersections (IPPO/MAPPO/Nash-MAPPO 10,952; GNN-MAPPO 19,336; "
            "NashGAT-MARL 27,785 parameters on all three networks), so every method transfers to a new topology"),
            "local-critic IPPO also has a constant critic (6,921 parameters)"],
        "shared_by_graph_methods_gnn_mappo_and_nashgat": [
            (f"graph critic of constant size (36,361 parameters) against the centralised critic of MAPPO/Nash-MAPPO, "
            f"which grows by {costs['critic_params_vs_agents']['mappo']['params_per_added_agent']:.0f} parameters per "
            f"intersection ({b['newyork']['mappo']['critic_params']:,} on New York)"),
            (f"lower update time than MAPPO on New York ({b['newyork']['nashgat']['update_s']:.1f} and "
            f"{b['newyork']['gnn_mappo']['update_s']:.1f} s vs {b['newyork']['mappo']['update_s']:.1f} s per episode), "
            f"but higher than IPPO ({b['newyork']['ippo']['update_s']:.2f} s)"),
            "message passing over the road graph, which neither communicating method used for control (c10)"],
        "specific_to_nashgat": [
            ("learned gates: fewer messages than the static graph (c08: -54 % on Jinan at equal ATT); on Hangzhou "
            f"{hz['profiles']['nashgat']['msgs']['mean']:.2f} vs {hz['profiles']['gnn_mappo']['msgs']['mean']:.2f} "
            "messages per agent and decision (GNN-MAPPO)"),
            ("the exploitability regulariser (c08: -15 s ATT on Jinan relative to lambda = 0; c06: still more exploitable "
             "than IPPO and both mixing controls)")],
        "costs_specific_to_nashgat": [
            (f"largest actor (27,785 parameters, x1.4 GNN-MAPPO, x2.5 MLP actors) and slowest inference "
            f"({b['newyork']['nashgat']['inference_ms_per_decision']:.2f} ms per network decision on New York, "
            f"x{costs['ratios_newyork']['nashgat_over_gnn_inference']:.2f} GNN-MAPPO, "
            f"x{costs['ratios_newyork']['nashgat_over_ippo_inference']:.1f} IPPO)")],
        "not_demonstrated": [
            ("a performance advantage from either graph component on Hangzhou (trained or transferred) or New York "
            "(transferred or fine-tuned)"),
            "a smaller transfer gap than MLP actors"],
    }


def generalisation_hypotheses() -> list[dict]:
    return [
        {"hypothesis": "Out-of-distribution observations: queues on New York (double demand, 28x7) far exceed those seen "
                       "on Jinan; observations are scaled by a fixed constant (obs_scale 20).",
         "evidence_consistent": "New York: 15-25 % of scheduled vehicles complete, ATT about 4x Jinan; transfer to the "
                                "milder Hangzhou costs 18-23 s for all methods.",
         "status": "untested; would need a demand-matched New York condition"},
        {"hypothesis": "Messages carry no control value on these networks, so graph actors have no route to a transfer "
                       "advantage.",
         "evidence_consistent": "c10 (no degradation at p = 1) and c08 (MLP actor equivalent) on Jinan; on Hangzhou the "
                                "transfer gap of NashGAT-MARL is not smaller than IPPO's.",
         "status": "consistent, not tested on Hangzhou/New York (no message-loss runs there)"},
        {"hypothesis": "Team (welfare) reward dilutes per-intersection credit as N grows (12 -> 196), which would make "
                       "fine-tuning of team-reward methods harder on New York.",
         "evidence_consistent": "IPPO (individual reward) improves with fine-tuning; NashGAT-MARL degrades in 3/3 runs. "
                                "c05: team reward costs 36.7 s on Jinan with the same critic.",
         "status": "untested; MAPPO was not fine-tuned, so reward and architecture are confounded"},
        {"hypothesis": "Fine-tuning instability from a newly initialised critic: --init-actor copies the actor only; the "
                       "graph critic and the Q-based gap term start untrained on 196 agents.",
         "evidence_consistent": "NashGAT-MARL approximate KL per update reaches 0.06-0.5 (IPPO at most 0.004) while ATT "
                                "departs from the zero-shot value (episodes 4-8); entropy is not used (IPPO's rises too).",
         "status": "untested; IPPO also starts with a new critic but improves"},
        {"hypothesis": "Topology and phase differences (degree distribution, lane counts, phase timings).",
         "evidence_consistent": "none specific; ranking preserved on Hangzhou",
         "status": "untested"},
    ]


# ------------------------------------------------------------------------------------------ outputs
def _ci(lo: float, hi: float) -> str:
    f = lambda v: f"$-${abs(v):.1f}" if v < 0 else f"{v:.1f}"  # noqa: E731
    return f"\\ci{{{f(lo)}}}{{{f(hi)}}}"


def _sgn(v: float) -> str:
    return f"$-${abs(v):.1f}" if v < 0 else f"+{v:.1f}"


def write_tables(hz: dict, tr: dict, ft: dict, costs: dict) -> None:
    L = ["\\begin{tabular}{lccccc}", "\\toprule",
         ("\\textbf{Method} & \\textbf{Hangzhou, trained} & \\textbf{Greedy} & \\textbf{Hangzhou, zero-shot} & "
         "\\textbf{New York, zero-shot} & \\textbf{New York, fine-tuned} \\\\"),
         " & (5 runs) & (5 runs) & (10 runs) & (10 runs) & (3 runs) \\\\", "\\midrule"]
    for m in MAIN5:
        p = hz["profiles"][m]
        cells = [f"{p['att']['mean']:.1f}{_ci(*p['att']['t_ci95'])}", f"{p['greedy_att']['mean']:.0f}"]
        if m in TRANSFER:
            for city in ("hangzhou", "newyork"):
                d = tr["by_city"][city][m]["att"]
                cells.append(f"{d['mean']:.1f}{_ci(*d['t_ci95'])}")
        else:
            cells += ["---", "---"]
        if m in FT:
            d = ft["summary"][m]["finetuned"]
            cells.append(f"{d['mean']:.0f} [{d['min']:.0f}, {d['max']:.0f}]")
        else:
            cells.append("---")
        L.append(f"{LABEL[m]} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "c11_table.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    b = costs["benchmark"]
    L = ["\\begin{tabular}{llrrrrrr}", "\\toprule",
         ("\\textbf{Network} ($N$) & \\textbf{Method} & \\textbf{Actor} & \\textbf{Critic} & \\textbf{Episode (s)} & "
         "\\textbf{Simulator (s)} & \\textbf{Update (s)} & \\textbf{Inference (ms)} \\\\"), "\\midrule"]
    for c in CITIES:
        for i, m in enumerate(MAIN5):
            r = b[c][m]
            name = CITY[c].replace("x", "$\\times$")
            head = f"{name} ({r['n_agents']})" if i == 0 else ""
            L.append(f"{head} & {LABEL[m]} & {r['actor_params']:,} & {r['critic_params']:,} & {r['wall_s']:.1f} & "
                     f"{r['sim_s']:.1f} & {r['update_s']:.2f} & {r['inference_ms_per_decision']:.2f} \\\\")
        if c != CITIES[-1]:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "c11_cost_table.tex").write_text("\n".join(L).replace(",", "{,}") + "\n", encoding="utf-8")


def write_figure(hz: dict, tr: dict, ft: dict, costs: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    ink, grid = "#1a1a1a", "#e5e5e5"
    col = {"ippo": "#257de0", "mappo": "#f47230", "nashgat": "#00b894", "gnn_mappo": "#8a63d2", "nash_mappo": "#c0392b"}
    mk = {"ippo": "o", "mappo": "s", "nashgat": "^", "gnn_mappo": "D", "nash_mappo": "v"}
    FIG.mkdir(parents=True, exist_ok=True)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    # (a) Hangzhou: trained (5 runs) vs zero-shot transfer from Jinan (10 runs)
    for i, m in enumerate(MAIN5):
        p = hz["profiles"][m]["att"]
        a1.scatter([i - 0.12] * 5, p["per_run"], s=10, color=col[m], alpha=0.6, lw=0)
        a1.plot([i - 0.12], [p["mean"]], marker=mk[m], color=col[m], ms=6, mec="white", mew=0.8)
        if m in TRANSFER:
            t = tr["by_city"]["hangzhou"][m]["att"]
            a1.scatter([i + 0.12] * 10, t["per_run"], s=10, facecolor="none", edgecolor=col[m], alpha=0.7, lw=0.6)
            a1.plot([i + 0.12], [t["mean"]], marker=mk[m], color="white", mec=col[m], ms=6, mew=1.2)
    a1.set_xticks(range(5), ["IPPO", "MAPPO", "GNN-\nMAPPO", "Nash-\nMAPPO", "NashGAT\n-MARL"], fontsize=6.5)
    a1.set_ylabel("ATT, Hangzhou (s)")
    a1.set_title("(a) Hangzhou: trained (filled)\nvs zero-shot from Jinan (open)", fontsize=8)
    a1.grid(axis="y", color=grid, lw=0.6)
    # (b) New York: zero-shot vs fine-tuned, per run
    for m in FT:
        for s in S3:
            r = ft["runs"][f"{m}_s{s}"]
            a2.plot([0, 1], [r["zero_shot_att_seeds80000"], r["finetuned_att_seeds20000"]], color=col[m], lw=1,
                    marker=mk[m], ms=5, mec="white", mew=0.8)
        a2.annotate(LABEL[m], (1, ft["summary"][m]["finetuned"]["mean"]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=ink)
    a2.set_xticks([0, 1], ["zero-shot\n(c04 actor)", "after 50\nepisodes"])
    a2.set_xlim(-0.2, 1.9)
    a2.set_ylabel("ATT, New York (s)")
    a2.set_title("(b) New York fine-tuning,\nper run", fontsize=8)
    a2.grid(axis="y", color=grid, lw=0.6)
    # (c) inference time per network decision vs number of intersections
    n = [costs["n_agents"][c] for c in CITIES]
    for m in MAIN5:
        y = [costs["benchmark"][c][m]["inference_ms_per_decision"] for c in CITIES]
        a3.plot(range(3), y, color=col[m], marker=mk[m], ms=5, lw=1.2, mec="white", mew=0.8, label=LABEL[m])
    a3.set_yscale("log")
    a3.set_xticks(range(3), [f"{c}\n{v}" for c, v in zip(("Jinan", "Hangzhou", "New York"), n)], fontsize=6.5)
    a3.set_yticks([0.1, 0.2, 0.5, 1.0], ["0.1", "0.2", "0.5", "1"])
    a3.minorticks_off()
    a3.set_xlim(-0.3, 2.3)
    a3.set_xlabel("Network, intersections")
    a3.set_ylabel("Actor inference per decision (ms)")
    a3.set_title("(c) Inference cost, CPU, 1 thread", fontsize=8)
    a3.legend(frameon=False, fontsize=6, loc="center", bbox_to_anchor=(0.6, 0.5))
    a3.grid(color=grid, lw=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "c11_scalability.pdf")
    fig.savefig(FIG / "c11_scalability.png", dpi=300)
    plt.close(fig)


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main() -> None:
    rng = np.random.default_rng(0)
    OUT.mkdir(parents=True, exist_ok=True)
    a = audit() | {"operations": operations()}
    (OUT / "c11_audit.json").write_text(json.dumps(_clean(a), indent=1), encoding="utf-8")
    print("audit:", "ok" if a["ok"] else a["problems"][:5], f"({len(a['checks'])} checks)")
    hz = analyse_hangzhou(rng)
    tr = analyse_transfer()
    ft = analyse_finetune(tr)
    costs = analyse_costs()
    res = {"status": "exploratory (protocol v1.1 section 9): confidence intervals only, no Holm family",
           "hangzhou": hz, "transfer": tr, "newyork_finetuning": ft, "costs": costs,
           "architecture": architecture(costs, hz, tr), "generalisation_hypotheses": generalisation_hypotheses()}
    (OUT / "c11_analysis.json").write_text(json.dumps(_clean(res), indent=1), encoding="utf-8")
    write_tables(hz, tr, ft, costs)
    write_figure(hz, tr, ft, costs)
    print("wrote c11_analysis.json, c11_table.tex, c11_cost_table.tex, c11_scalability.{pdf,png}")


if __name__ == "__main__":
    main()
