"""Pre-specified analysis of campaign c12_operating_regimes (EXPLORATORY, post-confirmatory).

    python scripts/revision/analyse_c12.py [--c12 <imported campaign dir>] [--out <json>]

The rules below were fixed in revision/C12_PREREGISTRATION.md before any c12 run; the script
refuses to run if that file no longer has the SHA-256 pinned in revision/C12_SOURCE_MANIFEST.json.
Every condition and every comparison is reported, whatever its direction.

Unit: the training run (10 per learned method). Per run and condition, ATT = mean over the 10
common evaluation episodes (seeds 90000-90009).

Integrity checks (the analysis stops on failure): every model and rule has the 10 episodes of every
condition; for each (condition, episode) the simulated vehicle list (SHA-256) is identical for
all 50 models and both rules; every result names the source commit and the pinned
pre-registration.

Family P (primary, absolute ATT): for each of the 20 conditions, NashGAT-MARL vs IPPO, MAPPO,
Mix-MAPPO, Mix-GAT-MAPPO (Welch, 10 vs 10 run means) and vs MaxPressure and FixedTime (one-sample
t-test over the 10 runs of NashGAT-MARL ATT minus the rule's mean over the SAME 10 episodes; the
rule is a fixed reference, its own episode variation is not a source of inference). 120 tests,
Holm. Family S (secondary, degradation from the paired nominal reference noise_0): same
comparators, 19 conditions, 114 tests, Holm.

Classification of an absolute comparison: 'better, practical' (Holm p < 0.05 and mean difference
<= -5 s), 'better, below threshold' (Holm p < 0.05, difference in (-5, 0)), 'not significant'
(with an uncorrected TOST at +-5 s, descriptive), 'worse' (Holm p < 0.05, difference > 0).

Attribution: an advantage over a comparator in a condition is called specific to NashGAT-MARL only
if, in the same condition, NashGAT-MARL is also 'better, practical' than MAPPO (same architecture
family trained on the team reward without the gap regulariser or attention). Otherwise it is
reported as not specific, with MAPPO's own difference from that comparator (Welch 95 % CI).

Crossover along an ordered axis (E1 noise SD; E3 number of failed intersections, every placement
of that k required; E4 uniform demand scale): the smallest level at which NashGAT-MARL is
'better, practical' than the comparator and at no higher level significantly worse. Descriptive
companion: the first sign change of the mean-difference curve, linearly interpolated, with a
percentile bootstrap over training runs (2000 resamples, seed 0).

Context (no new runs): best-response exploitability from c06 (raw and clipped sums, nominal
demand), messages per agent and decision in c12's reference condition. Dominance summaries exclude
training time (confounded by Colab contention and restarts).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import regimes_design as D  # noqa: E402

COLAB = ROOT / "results/revision/colab"
LEARNED_CMP = ["ippo", "mappo", "mix_mappo", "mix_gat_mappo"]


class IntegrityError(RuntimeError):
    pass


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


# ------------------------------------------------------------------ loading
def load(c12: Path) -> dict:
    """{'learned': {m: {s: {cond: [episode dicts]}}}, 'rules': {cond: {policy: [episode dicts]}}, 'identity': [...]}"""
    c12 = Path(c12)
    data = {"learned": {}, "rules": {}, "identities": []}
    for m in D.METHODS:
        for s in D.SEEDS:
            for e in D.EXPERIMENTS:
                r = json.loads((c12 / m / f"seed{s}" / e / "results.json").read_text())
                data["identities"].append(r["identity"])
                for c, rec in r["conditions"].items():
                    data["learned"].setdefault(m, {}).setdefault(s, {})[c] = rec["episodes"]
    for e in D.EXPERIMENTS:
        r = json.loads((c12 / "rules" / e / "results.json").read_text())
        data["identities"].append(r["identity"])
        for c, rec in r["conditions"].items():
            data["rules"][c] = {p: [ep[p] for ep in rec["episodes"]] for p in D.RULES}
    return data


def check_integrity(data: dict, man: dict) -> dict:
    conds = [c["name"] for c in D.all_conditions()]
    n = len(D.EVAL_SEEDS)
    for ident in data["identities"]:
        if ident.get("source_commit") != man["source_commit"] or \
                ident.get("preregistration_sha256") != man["preregistration_sha256"]:
            raise IntegrityError(f"result with another source commit or pre-registration: {ident}")
    for m in D.METHODS:
        for s in D.SEEDS:
            for c in conds:
                if len(data["learned"][m][s].get(c, [])) != n:
                    raise IntegrityError(f"{m} seed {s} {c}: not {n} episodes")
    for c in conds:
        for p in D.RULES:
            if len(data["rules"].get(c, {}).get(p, [])) != n:
                raise IntegrityError(f"rule {p} {c}: not {n} episodes")
    keys_learned, keys_rule = set(), set()
    for c in conds:
        for e in range(n):
            h = {data["learned"][m][s][c][e]["departures_sha256"] for m in D.METHODS for s in D.SEEDS}
            h |= {data["rules"][c][p][e]["departures_sha256"] for p in D.RULES}
            if len(h) != 1:
                raise IntegrityError(f"{c} episode {e}: controllers simulated different vehicles")
        keys_learned |= set(data["learned"][D.METHODS[0]][0][c][0])
        keys_rule |= set(data["rules"][c][D.RULES[0]][0])
    eps = [ep for m in D.METHODS for s in D.SEEDS for c in conds for ep in data["learned"][m][s][c]]
    eps += [ep for c in conds for p in D.RULES for ep in data["rules"][c][p]]
    # Learned-policy episodes come from the evaluator's per-episode averages, which store the boolean
    # conservation flag as a float (1.0 = conserved); rule episodes store a bool. Both must equal exactly 1.
    # (Deviation D1, 2026-12-07: the original test `is not True` rejected the float 1.0; the rule itself,
    # "no episode with a schedule mismatch or a conservation failure", is unchanged.)
    if any(float(ep.get("schedule_mismatch", 0)) != 0.0 or float(ep.get("conservation_ok", 1.0)) != 1.0
           or not isinstance(ep.get("conservation_ok", True), (bool, int, float)) for ep in eps):
        raise IntegrityError("an episode reports a vehicle schedule mismatch or a conservation failure")
    need = {"avg_travel_time", "throughput", "J_sum", "avg_queue_per_intersection", "n_entry_backlog"}
    missing = need - (keys_learned & keys_rule)
    if missing:
        raise IntegrityError(f"metrics not reported by both learned and rule controllers: {missing}")
    return {"conditions": len(conds), "episodes_per_condition": n, "same_vehicles_all_controllers": True,
            "common_metrics": sorted(keys_learned & keys_rule)}


# ------------------------------------------------------------------ statistics
def per_run(data: dict, metric: str = "avg_travel_time") -> dict:
    """{m: {cond: array over seeds}} of per-run means; rules: {p: {cond: array over episodes}}."""
    conds = [c["name"] for c in D.all_conditions()]
    L = {m: {c: np.array([np.mean([ep[metric] for ep in data["learned"][m][s][c]]) for s in D.SEEDS])
             for c in conds} for m in D.METHODS}
    R = {p: {c: np.array([ep[metric] for ep in data["rules"][c][p]]) for c in conds} for p in D.RULES}
    return {"learned": L, "rules": R}


def welch(a, b) -> dict:
    r = stats.ttest_ind(a, b, equal_var=False)
    ci = r.confidence_interval(0.95)
    return {"diff": float(np.mean(a) - np.mean(b)), "ci95": [float(ci.low), float(ci.high)], "p": float(r.pvalue)}


def one_sample(d) -> dict:
    d = np.asarray(d, dtype=float)
    if np.std(d) == 0:  # degenerate: identical differences across runs
        return {"diff": float(d.mean()), "ci95": [float(d.mean())] * 2, "p": 0.0 if d.mean() != 0 else 1.0}
    r = stats.ttest_1samp(d, 0.0)
    ci = r.confidence_interval(0.95)
    return {"diff": float(d.mean()), "ci95": [float(ci.low), float(ci.high)], "p": float(r.pvalue)}


def tost_p(a, b=None, margin: float = D.PRACTICAL_THRESHOLD_S) -> float:
    """Two one-sided tests (uncorrected): Welch if b is given, one-sample on a otherwise."""
    if b is None:
        d = np.asarray(a, float)
        if d.std() == 0:
            return 0.0 if abs(d.mean()) < margin else 1.0
        lo = stats.ttest_1samp(d, -margin, alternative="greater").pvalue
        hi = stats.ttest_1samp(d, margin, alternative="less").pvalue
    else:
        lo = stats.ttest_ind(np.asarray(a) + margin, b, equal_var=False, alternative="greater").pvalue
        hi = stats.ttest_ind(np.asarray(a) - margin, b, equal_var=False, alternative="less").pvalue
    return float(max(lo, hi))


def compare(X: dict, c: str, x: str, ref: str | None = None) -> tuple[dict, np.ndarray, object]:
    """NashGAT-MARL vs comparator x in condition c (absolute, or degradation from ref)."""
    L, R = X["learned"], X["rules"]
    ng = L["nashgat"][c] - (L["nashgat"][ref] if ref else 0)
    if x in L:
        other = L[x][c] - (L[x][ref] if ref else 0)
        return welch(ng, other), ng, other
    rule = R[{"maxpressure": "maxpressure", "fixedtime": "fixedtime"}[x]]
    rv = rule[c].mean() - (rule[ref].mean() if ref else 0)
    return one_sample(ng - rv), ng - rv, None


def classify(t: dict) -> str:
    if t["p_holm"] < D.ALPHA and t["diff"] <= -D.PRACTICAL_THRESHOLD_S:
        return "better_practical"
    if t["p_holm"] < D.ALPHA and t["diff"] < 0:
        return "better_below_threshold"
    if t["p_holm"] < D.ALPHA and t["diff"] > 0:
        return "worse"
    return "not_significant"


def families(X: dict) -> dict:
    conds = [c["name"] for c in D.all_conditions()]
    P, S = [], []
    for c in conds:
        for x in D.COMPARATORS:
            t, a, b = compare(X, c, x)
            t.update(condition=c, vs=x, tost_p_5s=tost_p(a, b))
            P.append(t)
            if c != D.REFERENCE:
                t2, a2, b2 = compare(X, c, x, ref=D.REFERENCE)
                t2.update(condition=c, vs=x)
                S.append(t2)
    for fam in (P, S):
        for t, h in zip(fam, holm([t["p"] for t in fam])):
            t["p_holm"] = h
            t["class"] = classify(t)
    return {"P_absolute": P, "S_degradation": S}


def attribution(X: dict, P: list[dict]) -> list[dict]:
    idx = {(t["condition"], t["vs"]): t for t in P}
    out = []
    for t in P:
        if t["class"] != "better_practical":
            continue
        c, x = t["condition"], t["vs"]
        specific = idx[(c, D.TEAM_REWARD_CONTROL)]["class"] == "better_practical"
        rec = {"condition": c, "vs": x, "diff": t["diff"], "p_holm": t["p_holm"],
               "specific_to_nashgat": bool(specific or x == D.TEAM_REWARD_CONTROL)}
        if x != D.TEAM_REWARD_CONTROL:
            L, R = X["learned"], X["rules"]
            mp = L[D.TEAM_REWARD_CONTROL][c]
            rec["mappo_vs_comparator"] = welch(mp, L[x][c]) if x in L else one_sample(mp - R[x][c].mean())
        out.append(rec)
    return out


def axes() -> dict:
    """Ordered axes: level -> condition names (the reference noise_0 is level 0 of every axis)."""
    e1 = {c["level"]: [c["name"]] for c in D.conditions("E1")}
    e3 = {0: [D.REFERENCE]}
    for c in D.conditions("E3"):
        e3.setdefault(c["level"], []).append(c["name"])
    e4 = {1.0: [D.REFERENCE]}
    for c in D.conditions("E4"):
        if c["factor"] == "demand_scale":
            e4[c["level"]] = [c["name"]]
    return {"E1_noise_sd": e1, "E3_n_failed": e3, "E4_uniform_scale": e4}


def crossover(X: dict, P: list[dict]) -> dict:
    idx = {(t["condition"], t["vs"]): t for t in P}
    rng = np.random.default_rng(D.BOOTSTRAP["seed"])
    out = {}
    for ax, levels in axes().items():
        lv = sorted(levels)
        out[ax] = {}
        for x in D.COMPARATORS:
            better = {l: all(idx[(c, x)]["class"] == "better_practical" for c in levels[l]) for l in lv}
            worse = {l: any(idx[(c, x)]["class"] == "worse" for c in levels[l]) for l in lv}
            star = next((l for i, l in enumerate(lv) if better[l] and not any(worse[k] for k in lv[i + 1:])), None)
            curve = lambda L_, R_: np.array([np.mean([L_["nashgat"][c].mean() - (L_[x][c].mean() if x in L_
                                                                                 else R_[x][c].mean())
                                                      for c in levels[l]]) for l in lv])
            mean_curve = curve(X["learned"], X["rules"])
            boot = []
            for _ in range(D.BOOTSTRAP["resamples"]):
                # resample training runs (the same runs in every condition of a method)
                ib = {m: rng.integers(0, len(D.SEEDS), len(D.SEEDS)) for m in X["learned"]}
                Lb = {m: {c: v[ib[m]] for c, v in d.items()} for m, d in X["learned"].items()}
                boot.append(_first_crossing(lv, curve(Lb, X["rules"])))
            hits = [b for b in boot if b is not None]
            out[ax][x] = {"levels": lv, "mean_difference_s": mean_curve.tolist(),
                          "better_practical_at": [l for l in lv if better[l]],
                          "significantly_worse_at": [l for l in lv if worse[l]],
                          "crossover_level": star,
                          "interpolated_sign_change": _first_crossing(lv, mean_curve),
                          "bootstrap_share_with_sign_change": len(hits) / len(boot),
                          "bootstrap_ci95_of_sign_change": [float(np.percentile(hits, 2.5)),
                                                            float(np.percentile(hits, 97.5))] if hits else None}
    return out


def _first_crossing(lv, d) -> float | None:
    """First level where the difference (NashGAT minus comparator) goes from > 0 to <= 0, interpolated."""
    for i in range(1, len(lv)):
        if d[i - 1] > 0 >= d[i]:
            return float(lv[i - 1] + (lv[i] - lv[i - 1]) * d[i - 1] / (d[i - 1] - d[i]))
    return None


def context(X: dict, data: dict) -> dict:
    """c06 exploitability (raw and clipped), messages, robustness summaries; no training time."""
    conds = [c["name"] for c in D.all_conditions()]
    nc = {m: [json.loads((COLAB / "commit_128ae4c022/c06_full_br" / m / f"seed{s}" / "nashconv.json").read_text())
              for s in D.SEEDS] for m in D.METHODS}
    msgs = {m: float(np.mean([np.mean([ep.get("comm_per_agent_step", 0.0) for ep in data["learned"][m][s][D.REFERENCE]])
                              for s in D.SEEDS])) for m in D.METHODS}
    L = X["learned"]
    crit = {m: {"reference_att": float(L[m][D.REFERENCE].mean()),
                "mean_att_all_conditions": float(np.mean([L[m][c].mean() for c in conds])),
                "worst_condition_att": float(max(L[m][c].mean() for c in conds)),
                "c06_exploitability_raw": float(np.mean([n["sum_gain_raw"] for n in nc[m]])),
                "c06_exploitability_clipped": float(np.mean([n["sum_gain_clipped"] for n in nc[m]])),
                "messages_per_agent_decision": msgs[m]} for m in D.METHODS}
    dom = {}
    for x in LEARNED_CMP:
        b = [k for k in crit[x] if crit[x][k] < crit["nashgat"][k]]
        w = [k for k in crit[x] if crit[x][k] > crit["nashgat"][k]]
        dom[x] = {"comparator_better_on": b, "nashgat_better_on": w,
                  "comparator_dominates_on_means": len(w) == 0 and len(b) > 0}
    return {"criteria_means": crit, "pareto_vs_nashgat_on_means": dom,
            "note": "c06 exploitability is a nominal-demand 20-episode best-response estimate (no new best responses "
                    "in c12); training time is excluded (confounded by Colab contention and restarts)."}


def analyse(data: dict, man: dict) -> dict:
    integ = check_integrity(data, man)
    X = per_run(data)
    F = families(X)
    out = {"label": "EXPLORATORY, post-confirmatory (c12, evaluation of frozen c04 policies); not part of F1-F4",
           "integrity": integ, "design": {"methods": D.METHODS, "comparators": D.COMPARATORS,
                                          "eval_seeds": D.EVAL_SEEDS, "practical_threshold_s": D.PRACTICAL_THRESHOLD_S,
                                          "n_tests_P": len(F["P_absolute"]), "n_tests_S": len(F["S_degradation"])},
           "mean_att": {m: {c: float(v.mean()) for c, v in d.items()} for m, d in X["learned"].items()},
           "rule_att": {p: {c: float(v.mean()) for c, v in d.items()} for p, d in X["rules"].items()},
           **F}
    out["counts_P"] = {k: sum(t["class"] == k for t in F["P_absolute"])
                       for k in ("better_practical", "better_below_threshold", "not_significant", "worse")}
    out["attribution"] = attribution(X, F["P_absolute"])
    out["crossover"] = crossover(X, F["P_absolute"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c12", default=None, help="imported c12 campaign directory")
    ap.add_argument("--out", default=str(ROOT / "results/revision/analysis/c12_analysis.json"))
    a = ap.parse_args()
    man = json.loads((ROOT / "revision/C12_SOURCE_MANIFEST.json").read_text())
    if D.file_sha256(ROOT / "revision/C12_PREREGISTRATION.md", normalise_eol=True) != man["preregistration_sha256"]:
        sys.exit("revision/C12_PREREGISTRATION.md differs from the pinned version: the analysis is not run")
    c12 = Path(a.c12) if a.c12 else next(COLAB.glob(f"commit_*/{D.CAMPAIGN}"))
    data = load(c12)
    out = analyse(data, man)
    out["context"] = context(per_run(data), data)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["counts_P"]), "->", a.out)


if __name__ == "__main__":
    main()
