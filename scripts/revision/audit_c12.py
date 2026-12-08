"""Audit and supplementary (descriptive) analysis of campaign c12_operating_regimes.

    python scripts/revision/audit_c12.py

The pre-registered analysis is scripts/revision/analyse_c12.py (results/revision/analysis/c12_analysis.json);
this script does not change any of its tests, families, thresholds or decision rules. It adds:

1. an audit of the imported campaign (status, markers, logs of both attempts, identities, model hashes
   against the c04 import and the manifest, evaluation seeds, condition definitions, common vehicle lists,
   detector-noise level of MaxPressure, conservation, CityFlow build, Jinan data line endings);
2. descriptive companions, all labelled EXPLORATORY and outside the pre-registered families:
   checks of the preliminary claims, consistency with c04, E3 gaps by number of failures, comparability of
   observation noise and MaxPressure detector noise, secondary outcomes;
3. the manuscript tables and figure.

Nothing is simulated.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import regimes_design as D  # noqa: E402

COLAB = ROOT / "results/revision/colab"
C12 = COLAB / "commit_f8a7a5dd21/c12_operating_regimes"
ATTEMPT1 = COLAB / "commit_f8a7a5dd21/c12_attempt1_failed_20261207T000648Z"
SESSION = COLAB / "commit_f8a7a5dd21/session_logs/2026-12-07T030608Z"
C04 = COLAB / "commit_128ae4c022/c04_cityflow_main/runs"
OUT = ROOT / "results/revision/analysis"
FIG = ROOT / "results/revision/figures"
MANIFEST = ROOT / "revision/C12_SOURCE_MANIFEST.json"
COLIGHT = ROOT / "data/raw/colight"

RUN_COMMIT = "f8a7a5dd2149ccb17baed82a0c06ae218d0ecd65"
ARCHIVES = {"final": ("NashGAT_revision_f8a7a5dd21_20261207T030608Z.zip",
                      "99842686c97beb8492a3ce7c26753551654ae037f4b968941b0fa38d0f6db6db"),
            "attempt1_failed": ("NashGAT_revision_f8a7a5dd21_20261207T000648Z.zip",
                                "bc0b0182f6a1a02d57863551f569e21eb023cd14689af792dab55976f313f165")}
WHEEL_SHA256 = "59d87f03b8b24b36bc3d062e6c3fbfb7db57972a5347afa8ae5559ef3b47a791"
LABEL = {"nashgat": "NashGAT-MARL", "ippo": "IPPO", "mappo": "MAPPO", "mix_mappo": "Mix-MAPPO",
         "mix_gat_mappo": "Mix-GAT-MAPPO", "maxpressure": "MaxPressure", "fixedtime": "FixedTime"}
CONTROLLERS = D.METHODS + D.RULES
C04_REFS = {"fixedtime": 477.23574265289915, "maxpressure": 280.0004765687053}  # c04_analysis.json, 128ae4c
DATA_FILES = {"roadnet": "data/Jinan/3_4/roadnet_3_4.json", "flow": "data/Jinan/3_4/anon_3_4_jinan_real.json"}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def jload(p: Path):
    return json.loads(Path(p).read_text())


class Audit:
    def __init__(self):
        self.checks = []

    def __call__(self, name: str, ok: bool, detail=None):
        self.checks.append({"check": name, "ok": bool(ok), **({"detail": detail} if detail is not None else {})})
        return ok


# ------------------------------------------------------------------ audit
def load_all():
    res = {}
    for m in D.METHODS:
        for s in D.SEEDS:
            for e in D.EXPERIMENTS:
                res[(m, s, e)] = jload(C12 / m / f"seed{s}" / e / "results.json")
    rules = {e: jload(C12 / "rules" / e / "results.json") for e in D.EXPERIMENTS}
    return res, rules


def parse_log(text: str) -> list[dict]:
    att = []
    for block in re.split(r"(?m)^(?==== start )", text):
        if not block.startswith("=== start"):
            continue
        start = re.match(r"=== start (\S+) commit (\S+)", block)
        end = re.search(r"=== end rc=(-?\d+)", block)
        att.append({"start": start.group(1), "commit": start.group(2), "rc": int(end.group(1)) if end else None,
                    "provenance_error": "ProvenanceError" in block,
                    "jinan_roadnet_mismatch": "roadnet_3_4.json differs from the file used at commit" in block})
    return att


def audit(res, rules) -> dict:
    A = Audit()
    man = jload(MANIFEST)
    conds = {c["name"]: c for c in D.all_conditions()}
    jobs = [f"reg_{e}_{m}_s{s}" for e in D.EXPERIMENTS for m in D.METHODS for s in D.SEEDS] + \
           [f"reg_{e}_rules" for e in D.EXPERIMENTS]

    # status, manifest, markers
    st = jload(C12 / "CAMPAIGN_STATUS.json")
    A("status: 153/153 complete, none failed or blocked, commit f8a7a5d",
      st["complete"] and st["counts"] == {"jobs": 153, "complete": 153, "failed": 0, "blocked": 0, "pending": 0}
      and st["commit"] == RUN_COMMIT, st["counts"])
    mf = jload(C12 / "MANIFEST.json")
    bad = [f for f, h in mf["files"].items() if not (C12 / f).exists() or sha((C12 / f).read_bytes()) != h]
    A("manifest: every listed file present with its SHA-256", not bad, {"files": len(mf["files"]), "bad": bad[:5]})
    A("manifest: commit f8a7a5d, clean checkout", mf["git_commit"] == RUN_COMMIT and mf["git_dirty"] is False)
    marks = sorted(p.stem for p in (C12 / "markers").glob("*.json"))
    A("markers: one per job (153)", marks == sorted(jobs), len(marks))
    mbad = []
    for j in jobs:
        mk = jload(C12 / "markers" / f"{j}.json")
        o = C12 / mk["output"]
        if mk["rc"] != 0 or mk["commit"] != RUN_COMMIT or sha(o.read_bytes()) != mk["output_sha256"]:
            mbad.append(j)
    A("markers: rc 0, commit f8a7a5d, output DONE.json hash matches", not mbad, mbad[:5])

    # logs: attempt 1 failed at the Jinan data check before any policy was loaded, attempt 2 succeeded
    lbad, firsts, seconds = [], [], []
    for j in jobs:
        att = parse_log((C12 / "logs" / f"{j}.log").read_text())
        ok = (len(att) == 2 and att[0]["rc"] == 1 and att[0]["provenance_error"] and att[0]["jinan_roadnet_mismatch"]
              and att[1]["rc"] == 0 and not att[1]["provenance_error"] and all(a["commit"] == RUN_COMMIT for a in att))
        if not ok:
            lbad.append(j)
        else:
            firsts.append(att[0]["start"])
            seconds.append(att[1]["start"])
    A("logs: every job has exactly 2 attempts; attempt 1 rc 1 (ProvenanceError: Jinan roadnet hash), attempt 2 rc 0",
      not lbad, {"bad": lbad[:5], "attempt1_start": [min(firsts), max(firsts)] if firsts else None,
                 "attempt2_start": [min(seconds), max(seconds)] if seconds else None})
    A("logs: all attempt-1 starts precede all attempt-2 starts", firsts and max(firsts) < min(seconds))
    st1 = jload(ATTEMPT1 / "CAMPAIGN_STATUS.json")
    A("attempt-1 archive: 0 complete, 153 failed, same commit", st1["counts"]["complete"] == 0
      and st1["counts"]["failed"] == 153 and st1["commit"] == RUN_COMMIT, st1["counts"])
    same_block = all(parse_log((ATTEMPT1 / "logs" / f"{j}.log").read_text())[0]
                     == parse_log((C12 / "logs" / f"{j}.log").read_text())[0] for j in jobs)
    A("attempt-1 archive logs = first block of the final logs", same_block)
    m1 = jload(ATTEMPT1 / "MANIFEST.json")
    A("attempt 1 and 2: same commit, clean, same code fingerprint",
      m1["git_commit"] == mf["git_commit"] and m1["git_dirty"] is False
      and m1["code_fingerprint"] == mf["code_fingerprint"])

    # identities, model hashes, seeds, condition definitions
    man_sha = D.file_sha256(MANIFEST, normalise_eol=True)
    ibad, mhash_bad, cbad = [], [], []
    for (m, s, e), r in res.items():
        i = r["identity"]
        key = f"{m}/seed{s}"
        if (i["commit"] != RUN_COMMIT or i["source_commit"] != man["source_commit"] or i["experiment"] != e
                or i["preregistration_sha256"] != man["preregistration_sha256"] or i["manifest_sha256"] != man_sha
                or i["simulator"] != man["simulator"] or i["method"] != m or i["source_run"] != key):
            ibad.append(key + "/" + e)
        done04 = jload(C04 / m / f"seed{s}" / "DONE.json")
        if not (i["model_sha256"] == man["runs"][key]["model.pt"] == done04["outputs"]["model.pt"]):
            mhash_bad.append(key)
        for c, rec in r["conditions"].items():
            ci = rec["identity"]
            if (ci["eval_seeds"] != D.EVAL_SEEDS or rec["condition"] != conds[c] or rec["condition"]["experiment"] != e
                    or ci["condition_sha256"] != D.condition_sha256(conds[c]) or ci["commit"] != RUN_COMMIT
                    or ci["source"] != f"{key}:{i['model_sha256']}" or len(rec["episodes"]) != 10):
                cbad.append(f"{key}/{c}")
    for e, r in rules.items():
        i = r["identity"]
        if i["commit"] != RUN_COMMIT or i["preregistration_sha256"] != man["preregistration_sha256"]:
            ibad.append(f"rules/{e}")
        for c, rec in r["conditions"].items():
            ci = rec["identity"]
            if (ci["eval_seeds"] != D.EVAL_SEEDS or rec["condition"] != conds[c] or ci["source"] != "rules"
                    or ci["condition_sha256"] != D.condition_sha256(conds[c]) or len(rec["episodes"]) != 10):
                cbad.append(f"rules/{c}")
    A("identities: run commit, source commit 128ae4c, pinned pre-registration and manifest, CityFlow build, "
      "method and source run in all 153 results", not ibad, ibad[:5])
    A("source models: model SHA-256 = C12_SOURCE_MANIFEST = c04 DONE.json, 50/50 runs", not mhash_bad, mhash_bad[:5])
    A("conditions: 20 conditions per controller, definition and SHA-256 as regimes_design, eval seeds 90000-90009, "
      "10 episodes each", not cbad and all(len(r["conditions"]) == len(D.conditions(e)) for (_, _, e), r in res.items()),
      cbad[:5])
    A("pre-registration unchanged (SHA-256 458b19e3...)",
      D.file_sha256(ROOT / "revision/C12_PREREGISTRATION.md", normalise_eol=True) == man["preregistration_sha256"])

    # common vehicles, demand volumes, conservation, rule noise level
    veh, dep_bad = {}, []
    for c in conds:
        e = conds[c]["experiment"]
        per_ep = []
        for k in range(10):
            h = {res[(m, s, e)]["conditions"][c]["episodes"][k]["departures_sha256"] for m in D.METHODS for s in D.SEEDS}
            h |= {rules[e]["conditions"][c]["episodes"][k][p]["departures_sha256"] for p in D.RULES}
            if len(h) != 1:
                dep_bad.append((c, k))
            per_ep.append(h.pop())
        n = [res[("nashgat", 0, e)]["conditions"][c]["episodes"][k]["n_vehicles_scheduled"] for k in range(10)]
        veh[c] = {"distinct_vehicle_lists": len(set(per_ep)), "n_vehicles_mean": float(np.mean(n)),
                  "ratio_to_nominal": float(np.mean(n) / 6295)}
    A("same vehicle list for all 52 controllers in every (condition, episode): 200/200", not dep_bad, dep_bad[:5])
    fixed_flow = [c for c in conds if conds[c]["experiment"] in ("E1", "E3")]
    A("E1/E3: the nominal 6,295 vehicles, one vehicle list for all 10 episodes",
      all(veh[c]["n_vehicles_mean"] == 6295 and veh[c]["distinct_vehicle_lists"] == 1 for c in fixed_flow))
    want = {"demand_x1.15": 1.15, "demand_x1.3": 1.3, "demand_x1.5": 1.5, "demand_WE_x1.5": 1.22, "demand_NS_x1.5": 1.28}
    A("E4: a different demand realisation per episode; mean volume within 0.03 of the pre-registered factor",
      all(veh[c]["distinct_vehicle_lists"] == 10 and abs(veh[c]["ratio_to_nominal"] - f) < 0.03 for c, f in want.items()),
      {c: round(veh[c]["ratio_to_nominal"], 3) for c in want})
    eps = [ep for r in res.values() for rec in r["conditions"].values() for ep in rec["episodes"]]
    eps += [ep[p] for r in rules.values() for rec in r["conditions"].values() for ep in rec["episodes"] for p in D.RULES]
    A("conservation and schedule: every episode conserved (flag = 1) with no schedule mismatch (10,400 episodes)",
      len(eps) == 10400 and all(float(ep["conservation_ok"]) == 1.0 and float(ep["schedule_mismatch"]) == 0 for ep in eps),
      {"episodes": len(eps), "conservation_flag_types": sorted({type(ep["conservation_ok"]).__name__ for ep in eps})})
    nb = []
    for e, r in rules.items():
        for c, rec in r["conditions"].items():
            sd = conds[c]["env"].get("obs_noise_std", 0.0) * 20.0
            for ep in rec["episodes"]:
                if abs(ep["maxpressure"]["detector_noise_sd_vehicles"] - sd) > 1e-9 or \
                        ep["fixedtime"]["detector_noise_sd_vehicles"] != 0.0:
                    nb.append(c)
    A("MaxPressure detector noise SD = sigma x 20 vehicles in E1 and 0 elsewhere; FixedTime reads nothing", not nb, nb[:3])
    ref = rules["E1"]["conditions"]["noise_0"]["episodes"]
    bit = {p: sorted({ep[p]["avg_travel_time"] for ep in ref}) for p in D.RULES}
    A("FixedTime and MaxPressure at noise_0 reproduce the c04 references (128ae4c) bit for bit",
      all(bit[p] == [C04_REFS[p]] for p in D.RULES), bit)

    # session and build
    mod = jload(SESSION / "cityflow_module.json")
    exp = jload(SESSION / "campaign_return_codes.json")
    whl = sha((SESSION / "CityFlow-0.1-cp312-cp312-linux_x86_64.whl").read_bytes())
    A("session: CityFlow module a48c3476..., validated wheel, campaign return code 0",
      man["simulator"]["cityflow_module_sha256"] in json.dumps(mod) and whl == WHEEL_SHA256
      and exp == {"c12_operating_regimes": 0}, {"wheel": whl[:12]})

    # Jinan data line endings
    crlf = {}
    if (COLIGHT / ".git").exists():
        head = subprocess.run(["git", "-C", str(COLIGHT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        for k, f in DATA_FILES.items():
            lf = subprocess.run(["git", "-C", str(COLIGHT), "show", f"HEAD:{f}"], capture_output=True, check=True).stdout
            cr = lf.replace(b"\n", b"\r\n")
            crlf[k] = {"colight_commit": head, "upstream_blob_lf_sha256": sha(lf), "crlf_sha256": sha(cr),
                       "pinned_sha256": man["data_sha256"][k], "upstream_has_cr": b"\r" in lf,
                       "json_identical": json.loads(lf) == json.loads(cr)}
        A("Jinan data: pinned SHA-256 = upstream CoLight file with LF converted to CRLF; parsed JSON identical",
          all(v["crlf_sha256"] == v["pinned_sha256"] and v["json_identical"] and not v["upstream_has_cr"]
              for v in crlf.values()), crlf)
    return {"label": "audit of c12_operating_regimes (commit f8a7a5d; evaluation of frozen c04 policies)",
            "archives": ARCHIVES, "checks": A.checks, "ok": all(c["ok"] for c in A.checks),
            "n_checks": len(A.checks), "vehicles": veh, "jinan_line_endings": crlf}


# ------------------------------------------------------------------ descriptive companions (EXPLORATORY)
def per_run(res, rules, metric="avg_travel_time"):
    L = {m: {} for m in D.METHODS}
    for (m, s, e), r in res.items():
        for c, rec in r["conditions"].items():
            L[m].setdefault(c, np.zeros(10))[s] = np.mean([ep[metric] for ep in rec["episodes"]])
    R = {p: {} for p in D.RULES}
    for r in rules.values():
        for c, rec in r["conditions"].items():
            for p in D.RULES:
                R[p][c] = np.array([ep[p][metric] for ep in rec["episodes"]])
    return L, R


def welch(a, b):
    r = stats.ttest_ind(a, b, equal_var=False)
    ci = r.confidence_interval(0.95)
    return {"diff": float(np.mean(a) - np.mean(b)), "ci95": [float(ci.low), float(ci.high)], "p": float(r.pvalue)}


def tcI(a):
    a = np.asarray(a, float)
    h = stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
    return [float(a.mean() - h), float(a.mean() + h)]


def supplementary(res, rules, pre: dict) -> dict:
    L, R = per_run(res, rules)
    P = {(t["condition"], t["vs"]): t for t in pre["P_absolute"]}
    S = {(t["condition"], t["vs"]): t for t in pre["S_degradation"]}
    conds = [c["name"] for c in D.all_conditions()]
    mean = {**{m: {c: float(L[m][c].mean()) for c in conds} for m in D.METHODS},
            **{p: {c: float(R[p][c].mean()) for c in conds} for p in D.RULES}}
    rank = {c: sorted(CONTROLLERS, key=lambda k: mean[k][c]) for c in conds}
    out = {"label": "EXPLORATORY descriptive companions of c12; outside the pre-registered families P and S"}

    # 1. preliminary claims
    e1 = [c["name"] for c in D.conditions("E1")]
    k_of = {c["name"]: c["level"] for c in D.conditions("E3")}
    gap_k = {k: float(np.mean([P[(c, "ippo")]["diff"] for c in k_of if k_of[c] == k])) for k in (1, 2, 3, 6)}
    claims = {
        "E1_nashgat_below_maxpressure_from_sigma_0.2_on_means": {
            "mean_diff_vs_maxpressure": {c: P[(c, "maxpressure")]["diff"] for c in e1},
            "class": {c: P[(c, "maxpressure")]["class"] for c in e1},
            "verdict": "true on means from sigma 0.2 (-2.8 s, not significant); 'better, practical' and pre-registered "
                       "crossover only from sigma 0.3"},
        "sigma_0.5_values": {"nashgat": mean["nashgat"]["noise_0.5"], "maxpressure": mean["maxpressure"]["noise_0.5"],
                             "ippo": mean["ippo"]["noise_0.5"], "verdict": "confirmed"},
        "degradation_at_sigma_0.5": {
            "nashgat": mean["nashgat"]["noise_0.5"] - mean["nashgat"]["noise_0"],
            "ippo": mean["ippo"]["noise_0.5"] - mean["ippo"]["noise_0"],
            "mappo": mean["mappo"]["noise_0.5"] - mean["mappo"]["noise_0"],
            "S_vs_ippo": S[("noise_0.5", "ippo")], "S_vs_mappo": S[("noise_0.5", "mappo")],
            "verdict": "confirmed (28.75 vs 48.36 s); smaller than IPPO's (Holm p 0.040) but equal to MAPPO's"},
        "E3_gap_to_ippo_shrinks_without_crossing": {
            "mean_gap_by_k": {0: P[("noise_0", "ippo")]["diff"], **gap_k},
            "all_worse": all(P[(c, "ippo")]["class"] == "worse" for c in k_of),
            "verdict": "confirmed: 27.8 -> 21.9 -> 18.1 -> 17.3 -> 10.2 s, significantly worse in all 10 placements"},
        "E4_unfavourable": {"rank_of_nashgat": {c: rank[c].index("nashgat") + 1 for c in conds if c.startswith("demand")},
                            "verdict": "confirmed: worse than IPPO, both mixing controls and MaxPressure in all 5 "
                                       "conditions; rank 5 at x1.15 and 6 (of 7) in the other 4"},
        "never_first": {"best_rank": min(rank[c].index("nashgat") + 1 for c in conds),
                        "first_place": {c: rank[c][0] for c in conds},
                        "verdict": "confirmed: best rank 4 of 7 (sigma 0.2, 0.3, 0.5)"},
    }
    out["claims"] = claims
    out["mean_att"] = mean
    out["ci95_att"] = {m: {c: tcI(L[m][c]) for c in conds} for m in D.METHODS}
    out["rank"] = rank

    # 2. consistency with c04 (different evaluation seeds: c04 20000-20009, c12 90000-90009)
    pairs = {"noise_0": "nominal_stochastic", "noise_0.1": "obs_noise_0.1", "fail_4-7": "agent_fail_2",
             "demand_x1.3": "demand_x1.3"}
    cons = {}
    for c, k in pairs.items():
        cons[c] = {}
        for m in D.METHODS:
            v04 = np.array([jload(C04 / m / f"seed{s}" / "eval.json")[k]["avg_travel_time"] for s in D.SEEDS])
            d = L[m][c] - v04
            cons[c][m] = {"c04": float(v04.mean()), "c12": float(L[m][c].mean()), "paired_diff": float(d.mean()),
                          "ci95": tcI(d)}
    out["c04_consistency"] = {"pairs": pairs, "values": cons,
                              "note": "same frozen models; c04 used evaluation seeds 20000-20009, c12 90000-90009. "
                                      "demand_x1.3 realisations differ by seed."}

    # 3. E3 by number of failures, per placement
    out["E3_by_placement"] = {c: {"k": k_of[c], **{x: {"diff": P[(c, x)]["diff"], "class": P[(c, x)]["class"]}
                                                   for x in D.COMPARATORS}} for c in k_of}
    out["E3_gap_to_ippo_by_k"] = {0: P[("noise_0", "ippo")]["diff"], **gap_k}

    # 4. comparability of observation noise (learned) and detector noise (MaxPressure)
    deg = {m: {c: L[m][c] - L[m]["noise_0"] for c in e1} for m in D.METHODS}
    out["noise_comparability"] = {
        "same_sd_in_vehicles": "sigma x obs_scale (20) for both: learned observations are queue and approach counts "
                               "divided by 20 (noise SD sigma); MaxPressure counts in vehicles (noise SD 20 sigma). "
                               "Recorded per MaxPressure episode (detector_noise_sd_vehicles).",
        "same_distribution": "Gaussian, unclipped, independent per reading and decision, seeded by the episode seed "
                             "(separate streams).",
        "differences": [
            ("Readings. Learned actors: per-movement queue and approach count (2 x 12 features per agent); the phase "
             "one-hot is not perturbed. MaxPressure: per-movement queues and the vehicle count of every outgoing road; "
             "the latter enters the pressure as occupancy x 10, so its noise is scaled by 10/capacity."),
            ("Clean channel. The graph actors with edge features (NashGAT-MARL, Mix-GAT-MAPPO) also read "
             "traffic_env.edge_features() (occupancy of the connecting road, queued share), which E1 does not perturb. "
             "IPPO, MAPPO and Mix-MAPPO have no such channel."),
            ("Decision rule. MaxPressure takes a deterministic argmax of a sum of noisy readings at every decision, "
             "with no filtering; the learned policies sample from a softmax trained without noise."),
            ("Pre-registered status (Section 6): the MaxPressure sensor model is a modelling choice; an advantage over "
             "it is reported only with the noise level.")],
        "edge_channel_check": {
            "mix_gat_minus_mix_mappo_degradation": {c: welch(deg["mix_gat_mappo"][c], deg["mix_mappo"][c]) for c in e1[1:]},
            "nashgat_minus_mappo_degradation": {c: welch(deg["nashgat"][c], deg["mappo"][c]) for c in e1[1:]},
            "reading": "Two descriptive contrasts, each confounding the edge channel with the actor architecture. "
                       "(i) Under the same mixed reward, Mix-GAT-MAPPO (graph actor, unperturbed edge channel) "
                       "degrades 3.6-7.4 s less than Mix-MAPPO (MLP, no edge channel): the asymmetry is not "
                       "negligible. (ii) NashGAT-MARL (graph actor, edge channel) degrades like MAPPO (MLP, no edge "
                       "channel), and both degrade about 20 s less than IPPO at sigma 0.5: the larger part of the "
                       "smaller degradation goes with the team-reward component, which has no edge channel in "
                       "MAPPO. Neither contrast isolates the channel; the asymmetry is a limitation of E1."},
        "maxpressure_degradation": {c: float(R["maxpressure"][c].mean() - R["maxpressure"]["noise_0"].mean()) for c in e1},
        "learned_degradation": {m: {c: float(deg[m][c].mean()) for c in e1} for m in D.METHODS},
    }

    # 5. secondary outcomes (descriptive)
    sec = {}
    for metric in ("throughput", "n_entry_backlog", "avg_queue_per_intersection"):
        Lm, Rm = per_run(res, rules, metric)
        sec[metric] = {**{m: {c: float(Lm[m][c].mean()) for c in conds} for m in D.METHODS},
                       **{p: {c: float(Rm[p][c].mean()) for c in conds} for p in D.RULES}}
    out["secondary"] = sec
    out["tost_vs_ippo_noise"] = {c: P[(c, "ippo")]["tost_p_5s"] for c in e1}
    return out


# ------------------------------------------------------------------ tables and figure
def cls_cell(t: dict) -> str:
    v = f"{t['diff']:+.1f}".replace("-", "$-$")
    return {"better_practical": r"\textbf{" + v + "}$^{B}$", "better_below_threshold": v + "$^{b}$",
            "worse": v + "$^{W}$", "not_significant": "(" + v + ")"}[t["class"]]


def write_tables(pre: dict, sup: dict) -> None:
    conds = [c["name"] for c in D.all_conditions()]
    mean, rank = sup["mean_att"], sup["rank"]
    nice = {"noise_0": r"reference ($\sigma=0$)"}
    for c in D.conditions("E1")[1:]:
        nice[c["name"]] = rf"$\sigma={c['level']}$"
    for c in D.conditions("E3"):
        nice[c["name"]] = "{" + ",".join(map(str, c["env"]["failed_agents"])) + "}"
    nice.update({"demand_x1.15": r"$\times1.15$", "demand_x1.3": r"$\times1.3$", "demand_x1.5": r"$\times1.5$",
                 "demand_WE_x1.5": r"W--E $\times1.5$", "demand_NS_x1.5": r"N--S $\times1.5$"})
    group = {"noise_0": "E1 noise"}
    group.update({"fail_10": "E3 failed", "demand_x1.15": "E4 demand"})
    L = [r"\begin{tabular}{llrrrrrrrc}", r"\toprule",
         r" & Condition & NashGAT & IPPO & MAPPO & Mix-MAPPO & Mix-GAT & MaxPressure & FixedTime & Rank \\", r"\midrule"]
    for c in conds:
        if c in ("fail_10", "demand_x1.15"):
            L.append(r"\midrule")
        best = rank[c][0]
        cells = []
        for k in CONTROLLERS:
            v = f"{mean[k][c]:.1f}"
            cells.append(r"\textbf{" + v + "}" if k == best else v)
        L.append(f"{group.get(c, '')} & {nice[c]} & " + " & ".join(cells) + f" & {rank[c].index('nashgat') + 1}/7 \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "c12_table.tex").write_text("\n".join(L) + "\n")

    P = {(t["condition"], t["vs"]): t for t in pre["P_absolute"]}
    S = {(t["condition"], t["vs"]): t for t in pre["S_degradation"]}
    T = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
         (r" & & \multicolumn{6}{c}{P: absolute ATT, NashGAT-MARL $-$ comparator (s)} & "
          r"\multicolumn{2}{c}{S: degradation vs} \\"), r"\cmidrule(lr){3-8}\cmidrule(lr){9-10}",
         r" & Condition & IPPO & MAPPO & Mix-MAPPO & Mix-GAT & MaxPressure & FixedTime & IPPO & MAPPO \\", r"\midrule"]
    for c in conds:
        if c in ("fail_10", "demand_x1.15"):
            T.append(r"\midrule")
        cells = [cls_cell(P[(c, x)]) for x in D.COMPARATORS]
        cells += ["--", "--"] if c == D.REFERENCE else [cls_cell(S[(c, x)]) for x in ("ippo", "mappo")]
        T.append(f"{group.get(c, '')} & {nice[c]} & " + " & ".join(cells) + r" \\")
    T += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "c12_tests_table.tex").write_text("\n".join(T) + "\n")


def write_figure(sup: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    grid = "#e5e5e5"
    col = {"nashgat": "#00b894", "ippo": "#257de0", "mappo": "#f47230", "mix_mappo": "#8a63d2",
           "mix_gat_mappo": "#b5179e", "maxpressure": "#1a1a1a"}
    mk = {"nashgat": "^", "ippo": "o", "mappo": "s", "mix_mappo": "D", "mix_gat_mappo": "v", "maxpressure": "x"}
    mean, ci = sup["mean_att"], sup["ci95_att"]
    e3 = {}
    for c in D.conditions("E3"):
        e3.setdefault(c["level"], []).append(c["name"])
    axes = [("(a) E1: observation / detector noise", [0, 0.1, 0.2, 0.3, 0.5],
             [[c["name"]] for c in D.conditions("E1")], r"noise SD $\sigma$ (normalised; $\times 20$ vehicles)"),
            ("(b) E3: failed intersections", [0, 1, 2, 3, 6], [["noise_0"]] + [e3[k] for k in (1, 2, 3, 6)],
             "number of failed intersections k\n(mean over placements)"),
            ("(c) E4: uniform demand scaling", [1.0, 1.15, 1.3, 1.5],
             [["noise_0"], ["demand_x1.15"], ["demand_x1.3"], ["demand_x1.5"]], "demand factor")]
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8))
    for ax, (title, x, groups, xl) in zip(axs, axes):
        for k in D.METHODS + ["maxpressure"]:
            y = [np.mean([mean[k][c] for c in g]) for g in groups]
            if k in D.METHODS:
                lo = [np.mean([ci[k][c][0] for c in g]) for g in groups]
                hi = [np.mean([ci[k][c][1] for c in g]) for g in groups]
                ax.fill_between(x, lo, hi, color=col[k], alpha=0.12, lw=0)
            ax.plot(x, y, color=col[k], marker=mk[k], ms=4.5 if k != "maxpressure" else 5, lw=2 if k == "nashgat" else 1.2,
                    ls="--" if k == "maxpressure" else "-", mec="white" if k != "maxpressure" else col[k], mew=0.7,
                    label=LABEL[k], zorder=3 if k == "nashgat" else 2)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel(xl, fontsize=7)
        ax.set_xticks(x)
        ax.grid(color=grid, lw=0.6)
    axs[0].set_ylabel("ATT (s), mean of 10 runs")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"c12_operating_regimes.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    res, rules = load_all()
    au = audit(res, rules)
    (OUT / "c12_audit.json").write_text(json.dumps(au, indent=1))
    print(f"audit: {sum(c['ok'] for c in au['checks'])}/{au['n_checks']} ok")
    for c in au["checks"]:
        if not c["ok"]:
            print("  FAIL", c["check"], c.get("detail"))
    pre = jload(OUT / "c12_analysis.json")
    sup = supplementary(res, rules, pre)
    (OUT / "c12_supplementary.json").write_text(json.dumps(sup, indent=1))
    write_tables(pre, sup)
    write_figure(sup)
    print("written: c12_audit.json, c12_supplementary.json, c12_table.tex, c12_tests_table.tex, c12_operating_regimes.{pdf,png}")


if __name__ == "__main__":
    main()
