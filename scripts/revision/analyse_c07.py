"""Audit and analysis of c07_br_sensitivity (commit 128ae4c), frozen protocol v1.1, sections 4, 6 and 9.

    python scripts/revision/analyse_c07.py

Outputs: results/revision/analysis/c07_audit.json, c07_analysis.json and c07_budget_table.tex (copied to
latex/tables/ by hand).

Status: EXPLORATORY (protocol section 9: no confirmatory test, no Holm family, results with CIs only).

Design (protocol section 4, fixed before c04): IPPO, MAPPO, NashGAT-MARL x c04 seeds 0-2; all 12 agents;
budgets 50 and 100 with two initialisations (deviation streams --dev-seed-offset 0 and 1), budget 200 with
one, budget 20 with a second one. Budget 20 / initialisation 0 is the c06 run of the same model, read from
c06_full_br (same evaluation seeds 50000-50019, same baseline). The training run (c04 seed) is the unit: per
model, the statistic is S = raw sum over the 12 agents of the paired gain; agents and evaluation episodes are
never replicates. With 3 runs per method, every interval has 2 degrees of freedom and is wide.

Questions (all descriptive):
  1. budget: how S changes from 20 to 50, 100 and 200 episodes (initialisation 0 chain), per run and per
     method, and the increment per doubling of the budget (does it shrink, i.e. do the estimates level off?);
  2. initialisation: at budgets 20, 50, 100, the difference between the two initialisations, per run and per
     agent, against the evaluation noise of the gains (paired SEs) and against the between-run spread;
  3. convergence of the deviation learner: the training-return curve of every deviating agent (slope over the
     second half, last tenth against the first tenth) and whether S still rises between 100 and 200;
  4. stability of the method order (S of the three methods) across budgets and initialisations;
  5. cost.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
COLAB = ROOT / "results/revision/colab/commit_128ae4c022"
CAMP = COLAB / "c07_br_sensitivity"
C06 = COLAB / "c06_full_br"
C04 = COLAB / "c04_cityflow_main"
OUT = ROOT / "results/revision/analysis"
COMMIT = "128ae4c022a4c14313676ca47ef672388c274d5b"
MODULE = "a48c34761fd89c97f6f904cbc91430a4ccf9f49da5b0595c6901a74937c5a143"
WHEEL = "59d87f03b8b24b36bc3d062e6c3fbfb7db57972a5347afa8ae5559ef3b47a791"
METHODS = ["ippo", "mappo", "nashgat"]
LABEL = {"ippo": "IPPO", "mappo": "MAPPO", "nashgat": "NashGAT-MARL"}
SEEDS = [0, 1, 2]
N_AGENTS = 12
# (budget, initialisation) -> directory; (20, 0) is the c06 run
CONDITIONS = [(20, 0), (20, 1), (50, 0), (50, 1), (100, 0), (100, 1), (200, 0)]
BUDGETS = [20, 50, 100, 200]
TWO_INITS = [20, 50, 100]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cdir(m: str, s: int, b: int, i: int) -> Path:
    return C06 / m / f"seed{s}" if (b, i) == (20, 0) else CAMP / m / f"seed{s}" / f"b{b}_init{i}"


def tci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return [None, None]
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


# --------------------------------------------------------------------------------------- audit
def audit() -> dict:
    a: dict = {"checks": {}, "problems": []}
    man = json.loads((CAMP / "MANIFEST.json").read_text())
    bad = [f for f, h in man["files"].items() if sha(CAMP / f) != (h if isinstance(h, str) else h["sha256"])]
    a["checks"].update(manifest_files=len(man["files"]), manifest_mismatch=bad, manifest_commit=man["git_commit"],
                       manifest_dirty=man["git_dirty"])
    if man["git_commit"] != COMMIT or man["git_dirty"]:
        a["problems"].append("manifest commit/dirty")
    st = json.loads((CAMP / "CAMPAIGN_STATUS.json").read_text())
    a["checks"]["campaign_status"] = st["counts"] | {"commit": st["commit"], "updated_utc": st["updated_utc"]}
    if st["counts"] != {"jobs": 54, "complete": 54, "failed": 0, "blocked": 0, "pending": 0} or st["commit"] != COMMIT:
        a["problems"].append("campaign status")
    n = dict(out=0, marker=0, model=0, state=0, baseline_identical=0, records=0, train_episodes=0)
    for m in METHODS:
        for s in SEEDS:
            c04done = json.loads((C04 / "runs" / m / f"seed{s}" / "DONE.json").read_text())
            base_ref = None
            for b, i in CONDITIONS:
                d = cdir(m, s, b, i)
                tag = f"{m}/seed{s}/b{b}_init{i}"
                done = json.loads((d / "DONE.json").read_text())
                nc = json.loads((d / "nashconv.json").read_text())
                bs = json.loads((d / "br_state.json").read_text())
                idn = done["identity"]
                for f, h in done["outputs"].items():
                    if sha(d / f) != h:
                        a["problems"].append(f"{tag}/{f}: output hash")
                    else:
                        n["out"] += 1
                if (b, i) != (20, 0):
                    mk = json.loads((CAMP / "markers" / f"br_{m}_s{s}_b{b}_i{i}.json").read_text())
                    if mk["rc"] == 0 and mk["commit"] == COMMIT and mk["output_sha256"] == sha(d / "DONE.json"):
                        n["marker"] += 1
                    else:
                        a["problems"].append(f"marker {tag}")
                if idn["commit"] != COMMIT or idn["source_identity"]["commit"] != COMMIT \
                        or idn["source_identity"]["dirty"] or idn["source_identity"]["simulator"] != {
                            "cityflow_variant": "deterministic-v1", "cityflow_module_sha256": MODULE}:
                    a["problems"].append(f"{tag}: identity")
                if idn["model_sha256"] == nc["source_model_sha256"] == c04done["outputs"]["model.pt"]:
                    n["model"] += 1
                else:
                    a["problems"].append(f"{tag}: source model hash")
                args = idn["args"]
                if (args["episodes"], args["dev_seed_offset"], args["eval_episodes"], args["eval_seed_base"], args["agents"]) \
                        != (b, i, 20, 50000, "all"):
                    a["problems"].append(f"{tag}: job arguments {args}")
                if (nc["br_episodes"], nc["dev_seed_offset"], nc["eval_episodes"], nc["n_agents_total"], nc["protocol"],
                        nc["eval_seeds"]) != (b, i, 20, 12, "network_br_v1", list(range(50000, 50020))):
                    a["problems"].append(f"{tag}: protocol parameters")
                per = {r["agent"]: r for r in nc["per_agent"]}
                ok = (sorted(per) == list(range(N_AGENTS)) and sorted(map(int, bs["agents_done"])) == list(range(N_AGENTS))
                      and all(bs["agents_done"][str(k)] == per[k] for k in per))
                n["state"] += ok
                if not ok:
                    a["problems"].append(f"{tag}: br_state vs nashconv")
                g = np.array([per[k]["gain"] for k in range(N_AGENTS)])
                if not (np.isclose(g.sum(), nc["sum_gain_raw"]) and np.isclose(np.maximum(g, 0).sum(), nc["sum_gain_clipped"])
                        and all(np.isclose(per[k]["J_br"] - per[k]["J_base"], per[k]["gain"]) for k in per)):
                    a["problems"].append(f"{tag}: gains do not recompute")
                if any(len(per[k]["train_curve"]) != b for k in per):
                    a["problems"].append(f"{tag}: training curve length")
                n["records"] += len(per)
                if (b, i) != (20, 0):
                    n["train_episodes"] += b * len(per)
                # the unchanged profile is evaluated on the same 20 seeds in every condition: identical baseline
                base = [per[k]["J_base"] for k in range(N_AGENTS)]
                if base_ref is None:
                    base_ref = base
                elif base == base_ref:
                    n["baseline_identical"] += 1
                else:
                    a["problems"].append(f"{tag}: baseline J differs from c06 (evaluation not paired across budgets)")
    a["checks"].update(run_output_hashes_verified=n["out"], markers_verified=n["marker"], source_models_verified=n["model"],
                       br_state_consistent=n["state"], agent_records=n["records"],
                       c07_best_responses=n["records"] - 9 * N_AGENTS, c07_deviation_training_episodes=n["train_episodes"],
                       baseline_bit_identical_to_c06=f"{n['baseline_identical']}/54")
    if n["records"] - 9 * N_AGENTS != 648 or n["train_episodes"] != 56160 or n["marker"] != 54:
        a["problems"].append("counts")
    sess = sorted((COLAB / "session_logs").glob("2026-12-05T063805Z"))[0]
    cm = json.loads((sess / "cityflow_module.json").read_text())
    rc = json.loads((sess / "campaign_return_codes.json").read_text())
    whl = sha(next(sess.glob("*.whl")))
    store = ROOT / "artifacts/cityflow/sha256" / WHEEL / "CityFlow-0.1-cp312-cp312-linux_x86_64.whl"
    from_cache = "wheel from cache" in next(sess.glob("cityflow_build_*.log")).read_text(errors="replace")
    a["checks"]["simulator_last_session"] = {"module_sha256": cm["module_sha256"], "module_matches_validated": cm["module_sha256"] == MODULE,
                                             "session_wheel_sha256": whl, "wheel_matches_content_addressed_store": whl == WHEEL == sha(store),
                                             "wheel_reused_from_cache_not_recompiled": from_cache}
    a["checks"]["campaign_return_codes_last_session"] = rc
    if cm["module_sha256"] != MODULE or rc.get("c07_br_sensitivity") != 0 or whl != WHEEL or not from_cache:
        a["problems"].append("session simulator / return code")
    a["ok"] = not a["problems"] and not bad
    return a


def operations() -> dict:
    starts = {}
    for f in sorted((CAMP / "logs").glob("br_*.log")):
        t = f.read_text(errors="replace")
        starts[f.stem] = re.findall(r"^=== start (\S+)", t, re.M)
    parse = lambda x: datetime.fromisoformat(x.replace("Z", "+00:00"))
    first = min(min(v) for v in starts.values())
    last = json.loads((CAMP / "CAMPAIGN_STATUS.json").read_text())["updated_utc"]
    per_ep, job_h = {b: [] for b in BUDGETS}, {m: [] for m in METHODS}
    tot = 0.0
    for m in METHODS:
        for s in SEEDS:
            for b, i in CONDITIONS:
                if (b, i) == (20, 0):
                    continue
                nc = json.loads((cdir(m, s, b, i) / "nashconv.json").read_text())
                tot += nc["time_s"]
                job_h[m].append(nc["time_s"] / 3600)
                per_ep[b] += [(r["train_s"] + r["eval_s"]) / (b + 20) for r in nc["per_agent"]]
    multi = {k: len(v) for k, v in starts.items() if len(v) > 1}
    return {"first_start_utc": first, "final_status_utc": last,
            "elapsed_h": (parse(last) - parse(first)).total_seconds() / 3600,
            "n_jobs_with_two_starts": len(multi), "jobs_with_two_starts": multi,
            "sum_job_time_h": tot / 3600,
            "median_job_h_by_method": {m: float(np.median(v)) for m, v in job_h.items()},
            "s_per_episode_median_by_budget": {b: float(np.median(v)) for b, v in per_ep.items() if v},
            "note": "A job interrupted by the end of a Colab session resumes at the next agent; agents already "
                    "finished are kept and the interrupted agent is recomputed from its own seed (deterministic)."}


# ---------------------------------------------------------------------------------- analysis
def slope_test(y):
    """OLS slope of y on episode index with its two-sided p-value (descriptive: episodes use different seeds)."""
    x = np.arange(len(y))
    r = stats.linregress(x, y)
    return float(r.slope), float(r.pvalue)


def analyse() -> dict:
    nc = {(m, s, b, i): json.loads((cdir(m, s, b, i) / "nashconv.json").read_text())
          for m in METHODS for s in SEEDS for b, i in CONDITIONS}
    rec = {k: sorted(v["per_agent"], key=lambda r: r["agent"]) for k, v in nc.items()}
    G = {k: np.array([r["gain"] for r in v]) for k, v in rec.items()}
    SE = {k: np.array([r["gain_se_paired"] for r in v]) for k, v in rec.items()}
    LO = {k: np.array([r["gain_ci95"][0] for r in v]) for k, v in rec.items()}
    HI = {k: np.array([r["gain_ci95"][1] for r in v]) for k, v in rec.items()}
    EXT = {k: np.array([r["others_J_change"] for r in v]) for k, v in rec.items()}
    S = {k: float(v.sum()) for k, v in G.items()}
    Cl = {k: float(np.maximum(v, 0).sum()) for k, v in G.items()}
    c06 = json.loads((OUT / "c06_analysis.json").read_text())

    o: dict = {"campaign": "c07_br_sensitivity", "commit": COMMIT, "protocol": "v1.1", "status": "EXPLORATORY",
               "statistic": "S = raw sum over the 12 agents of the paired best-response gain (20 CRN evaluation "
                            "episodes, seeds 50000-50019, identical in every condition); unit = training run; 3 runs "
                            "per method, so t-intervals have 2 degrees of freedom",
               "design": {"methods": METHODS, "seeds": SEEDS, "conditions": [f"b{b}_init{i}" for b, i in CONDITIONS],
                          "b20_init0_source": "c06_full_br (same model, same evaluation seeds)"}}

    # ---- per condition
    cond = {}
    for m in METHODS:
        cond[m] = {}
        for b, i in CONDITIONS:
            ks = [(m, s, b, i) for s in SEEDS]
            sv = np.array([S[k] for k in ks])
            cond[m][f"b{b}_init{i}"] = {
                "raw_sum_per_run": sv.tolist(), "raw_sum_mean": float(sv.mean()), "raw_sum_t_ci95": tci(sv),
                "clipped_sum_mean": float(np.mean([Cl[k] for k in ks])),
                "n_agents_ci_above_zero_mean": float(np.mean([(LO[k] > 0).sum() for k in ks])),
                "n_agents_ci_below_zero_mean": float(np.mean([(HI[k] < 0).sum() for k in ks])),
                "n_agents_gain_negative_mean": float(np.mean([(G[k] < 0).sum() for k in ks])),
                "externality_sum_mean": float(np.mean([EXT[k].sum() for k in ks])),
                "median_gain_se_paired": float(np.median(np.concatenate([SE[k] for k in ks])))}
    o["per_condition"] = cond

    # ---- 1. budget (initialisation-0 chain; budget 20 also averaged over both inits as a check)
    bud = {}
    for m in METHODS:
        chain = np.array([[S[(m, s, b, 0)] for b in BUDGETS] for s in SEEDS])  # 3 x 4
        inc = {"20->50": chain[:, 1] - chain[:, 0], "50->100": chain[:, 2] - chain[:, 1], "100->200": chain[:, 3] - chain[:, 2]}
        per_doubling = {"20->50": inc["20->50"] / np.log2(50 / 20), "50->100": inc["50->100"], "100->200": inc["100->200"]}
        # per agent: how many of the 12 agents gain more at 200 than at 100 (each run); approximate z of the difference
        # (the two deviations are evaluated on the same seeds, so the true SE of the difference is unknown; the
        # independent combination below is used only to flag clear changes)
        up = [int((G[(m, s, 200, 0)] > G[(m, s, 100, 0)]).sum()) for s in SEEDS]
        z = [((G[(m, s, 200, 0)] - G[(m, s, 100, 0)]) / np.sqrt(SE[(m, s, 200, 0)] ** 2 + SE[(m, s, 100, 0)] ** 2)) for s in SEEDS]
        logfit = [stats.linregress(np.log2(BUDGETS), chain[s]) for s in range(len(SEEDS))]
        bud[m] = {
            "S_init0_by_budget_mean": dict(zip(map(str, BUDGETS), chain.mean(0).tolist())),
            "S_init0_by_budget_t_ci95": dict(zip(map(str, BUDGETS), [tci(chain[:, j]) for j in range(4)])),
            "S_init0_per_run": {f"seed{s}": dict(zip(map(str, BUDGETS), chain[k].tolist())) for k, s in enumerate(SEEDS)},
            "ratio_S200_over_S20_per_run": (chain[:, 3] / chain[:, 0]).tolist() if (chain[:, 0] > 0).all() else None,
            "ratio_of_means_S200_over_S20": float(chain[:, 3].mean() / chain[:, 0].mean()) if chain[:, 0].mean() > 0 else None,
            "S200_minus_S20_mean": float((chain[:, 3] - chain[:, 0]).mean()),
            "S200_minus_S20_t_ci95": tci(chain[:, 3] - chain[:, 0]),
            "increments_mean": {k: float(v.mean()) for k, v in inc.items()},
            "increments_per_run": {k: v.tolist() for k, v in inc.items()},
            "increment_per_doubling_mean": {k: float(v.mean()) for k, v in per_doubling.items()},
            "runs_with_S_increasing_at_every_step": int(sum(all(np.diff(chain[s]) > 0) for s in range(len(SEEDS)))),
            "runs_with_S200_gt_S100": int((inc["100->200"] > 0).sum()),
            "S100_minus_S200_last_doubling_ratio_to_previous": float(inc["100->200"].mean() / inc["50->100"].mean())
            if inc["50->100"].mean() != 0 else None,
            "agents_gain200_gt_gain100_per_run": up,
            "agents_gain200_minus_gain100_z_gt_1.96_per_run": [int((zz > 1.96).sum()) for zz in z],
            "agents_gain200_minus_gain100_z_lt_-1.96_per_run": [int((zz < -1.96).sum()) for zz in z],
            "log2_budget_slope_per_run": [float(r.slope) for r in logfit],
            "log2_budget_fit_r2_per_run": [float(r.rvalue ** 2) for r in logfit],
            "n_agents_ci_above_zero_by_budget": {str(b): cond[m][f"b{b}_init0"]["n_agents_ci_above_zero_mean"] for b in BUDGETS},
            "n_agents_ci_below_zero_by_budget": {str(b): cond[m][f"b{b}_init0"]["n_agents_ci_below_zero_mean"] for b in BUDGETS},
            "clipped_by_budget": {str(b): cond[m][f"b{b}_init0"]["clipped_sum_mean"] for b in BUDGETS},
        }
    o["budget"] = bud

    # ---- 2. initialisation
    ini = {}
    for m in METHODS:
        rows = {}
        for b in TWO_INITS:
            d = np.array([S[(m, s, b, 1)] - S[(m, s, b, 0)] for s in SEEDS])
            pair = np.array([[S[(m, s, b, 0)], S[(m, s, b, 1)]] for s in SEEDS])  # 3 x 2
            # variance components of S in a seeds x inits layout (one-way, seeds as groups)
            within = float(np.mean(pair.var(axis=1, ddof=1)))          # between-initialisation variance
            between_means = float(pair.mean(1).var(ddof=1))           # variance of seed means
            between = max(between_means - within / 2, 0.0)            # between-run component
            dz, r_agents = [], []
            for s in SEEDS:
                g0, g1 = G[(m, s, b, 0)], G[(m, s, b, 1)]
                dz.append((g1 - g0) / np.sqrt(SE[(m, s, b, 0)] ** 2 + SE[(m, s, b, 1)] ** 2))
                r_agents.append(float(stats.pearsonr(g0, g1).statistic))
            dz = np.concatenate(dz)
            # expected |S(init1) - S(init0)| from evaluation noise alone (independent approximation)
            se_sum = np.array([np.sqrt((SE[(m, s, b, 0)] ** 2).sum() + (SE[(m, s, b, 1)] ** 2).sum()) for s in SEEDS])
            rows[str(b)] = {
                "S_init1_minus_init0_per_run": d.tolist(), "abs_diff_mean": float(np.abs(d).mean()),
                "sd_between_inits": float(np.sqrt(within)), "sd_between_runs": float(np.sqrt(between)),
                "share_of_variance_between_inits": float(within / (within + between)) if within + between > 0 else None,
                "abs_diff_over_mean_S": float(np.abs(d).mean() / np.abs(pair).mean()) if np.abs(pair).mean() > 0 else None,
                "eval_noise_se_of_diff_per_run": se_sum.tolist(),
                "agent_level_z_abs_gt_1.96": f"{int((np.abs(dz) > 1.96).sum())}/{dz.size}",
                "agent_level_share_z_abs_gt_1.96": float((np.abs(dz) > 1.96).mean()),
                "agent_level_sd_of_z": float(dz.std(ddof=1)),
                "pearson_agent_gains_init0_vs_init1_per_run": r_agents}
        ini[m] = rows
    o["initialisation"] = ini
    o["initialisation_note"] = ("agent_level_z: (gain_init1 - gain_init0) / sqrt(se0^2 + se1^2) with the paired SEs of "
                                "each estimate over the 20 evaluation episodes. Both deviations are evaluated on the "
                                "same seeds, so this ignores their positive correlation and overstates the noise; with "
                                "no initialisation effect, about 5% of |z| would exceed 1.96 and the SD of z would be "
                                "at most 1. Larger values indicate that the deviation learner's own randomness matters.")

    # ---- 3. convergence of the deviation learner (training curves)
    conv = {}
    for m in METHODS:
        conv[m] = {}
        for b, i in CONDITIONS:
            sl, pv, gain_tr, jb = [], [], [], []
            for s in SEEDS:
                for r in rec[(m, s, b, i)]:
                    c = np.asarray(r["train_curve"], float)
                    h = c[len(c) // 2:]
                    a, p = slope_test(h)
                    sl.append(a); pv.append(p)
                    t = max(2, len(c) // 10)
                    gain_tr.append(c[-t:].mean() - c[:t].mean())
                    jb.append(r["J_base"])
            sl, pv = np.array(sl), np.array(pv)
            conv[m][f"b{b}_init{i}"] = {
                "agents": len(sl),
                "second_half_slope_median": float(np.median(sl)),
                "second_half_slope_positive_p_lt_0.05": int(((sl > 0) & (pv < 0.05)).sum()),
                "second_half_slope_negative_p_lt_0.05": int(((sl < 0) & (pv < 0.05)).sum()),
                "last_tenth_minus_first_tenth_mean": float(np.mean(gain_tr)),
                "last_tenth_minus_first_tenth_t_ci95_over_agents_descriptive": tci(gain_tr)}
    o["convergence"] = conv
    o["convergence_note"] = ("Training returns are those of the deviating agent on its training episodes (each with its "
                             "own demand seed), so slopes are noisy and episodes are not replicates; counts of "
                             "agents with p < 0.05 are descriptive (no multiplicity correction). The direct evidence on "
                             "convergence is whether the evaluated gain still rises between 100 and 200 episodes "
                             "(section 'budget').")

    # ---- 4. method order across budgets and initialisations
    order = {}
    for b, i in CONDITIONS:
        means = {m: cond[m][f"b{b}_init{i}"]["raw_sum_mean"] for m in METHODS}
        order[f"b{b}_init{i}"] = {"order_low_to_high": sorted(METHODS, key=means.get),
                                  "means": means,
                                  "nashgat_minus_mappo_welch_ci95_descriptive": list(
                                      stats.ttest_ind(cond["nashgat"][f"b{b}_init{i}"]["raw_sum_per_run"],
                                                      cond["mappo"][f"b{b}_init{i}"]["raw_sum_per_run"],
                                                      equal_var=False).confidence_interval(0.95)),
                                  "runs_nashgat_below_mappo_same_seed_index": int(sum(
                                      S[("nashgat", s, b, i)] < S[("mappo", s, b, i)] for s in SEEDS)),
                                  "ratio_nashgat_over_mappo": means["nashgat"] / means["mappo"],
                                  "ratio_ippo_over_nashgat": means["ippo"] / means["nashgat"]}
    o["method_order"] = order
    o["method_order_same_in_all_conditions"] = len({tuple(v["order_low_to_high"]) for v in order.values()}) == 1

    # ---- context: are seeds 0-2 typical of the 10 c06 runs at budget 20?
    o["c06_context"] = {m: {"c06_raw_sum_mean_10_runs": c06["per_method"][m]["raw_sum_mean"],
                            "c06_raw_sum_t_ci95_10_runs": c06["per_method"][m]["raw_sum_t_ci95"],
                            "c06_raw_sum_seeds_0_2": c06["per_method"][m]["raw_sum_per_seed"][:3]} for m in METHODS}
    return o


def _minus(lines):
    return "\n".join(re.sub(r"(?<![\w$])-(\d)", r"$-$\1", x) for x in lines) + "\n"


def write_table(o):
    c = o["per_condition"]
    L = ["\\begin{tabular}{llrrrrrrr}", "\\toprule",
         " & & \\multicolumn{4}{c}{Initialisation 0} & \\multicolumn{3}{c}{Initialisation 1} \\\\",
         "\\cmidrule(lr){3-6}\\cmidrule(lr){7-9}",
         "Method & Quantity & 20$^\\ast$ & 50 & 100 & 200 & 20 & 50 & 100 \\\\", "\\midrule"]
    keys0 = [f"b{b}_init0" for b in BUDGETS]
    keys1 = [f"b{b}_init1" for b in TWO_INITS]
    for m in METHODS:
        row = lambda f: " & ".join(f(c[m][k]) for k in keys0 + keys1)
        L.append(f"{LABEL[m]} & $\\hat S$ raw & " + row(lambda v: f"{v['raw_sum_mean']:.1f}") + " \\\\")
        L.append(" & 95\\% CI & " + row(lambda v: f"[{v['raw_sum_t_ci95'][0]:.0f}, {v['raw_sum_t_ci95'][1]:.0f}]") + " \\\\")
        L.append(" & $\\hat S$ clipped$^\\dagger$ & " + row(lambda v: f"{v['clipped_sum_mean']:.1f}") + " \\\\")
        L.append(" & Agents CI$>$0 & " + row(lambda v: f"{v['n_agents_ci_above_zero_mean']:.1f}") + " \\\\")
        if m != METHODS[-1]:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "c07_budget_table.tex").write_text(_minus(L))


def write_figure(o, stem: Path):
    """S against the best-response budget (log scale): one thin line per training run (initialisation 0),
    the method mean as a thick line, initialisation 1 as open markers. Colours validated for colour-vision
    deficiency; identity is also carried by marker shape and a direct label."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    col = {"ippo": "#257de0", "mappo": "#f47230", "nashgat": "#00b894"}
    mk = {"ippo": "o", "mappo": "s", "nashgat": "^"}
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    ax.axhline(0, color="#9c9c9c", lw=0.8, zorder=0)
    for m in METHODS:
        b = o["budget"][m]
        for s in SEEDS:
            ax.plot(BUDGETS, [b["S_init0_per_run"][f"seed{s}"][str(x)] for x in BUDGETS], color=col[m], lw=0.8, alpha=0.45)
        mean = [b["S_init0_by_budget_mean"][str(x)] for x in BUDGETS]
        ax.plot(BUDGETS, mean, color=col[m], lw=2, marker=mk[m], ms=6, mec="white", mew=1, zorder=3)
        for x in TWO_INITS:
            ys = o["per_condition"][m][f"b{x}_init1"]["raw_sum_per_run"]
            ax.scatter([x * 1.06] * len(ys), ys, marker=mk[m], s=22, facecolors="none", edgecolors=col[m], lw=1, zorder=2)
        ax.annotate(LABEL[m], (200, mean[-1]), xytext=(8, 0), textcoords="offset points", va="center", color="#1a1a1a")
    ax.set_xscale("log")
    ax.set_xticks(BUDGETS, [str(x) for x in BUDGETS])
    ax.minorticks_off()
    ax.set_xlim(17, 330)
    ax.set_xlabel("Best-response training episodes per agent")
    ax.set_ylabel(r"$\hat S$ (raw sum over 12 agents)")
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    fig.tight_layout()
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    au = audit()
    ops = operations()
    (OUT / "c07_audit.json").write_text(json.dumps({"audit": au, "operations": ops}, indent=1))
    if not au["ok"]:
        raise SystemExit(f"audit failed: {au['problems'][:10]}")
    o = analyse()
    o["operations"] = ops
    (OUT / "c07_analysis.json").write_text(json.dumps(o, indent=1))
    write_table(o)
    write_figure(o, ROOT / "results/revision/figures/c07_budget")
    print(json.dumps({"audit_ok": au["ok"], "checks": au["checks"]}, indent=1))


if __name__ == "__main__":
    main()
