"""Pilot verification (campaign c02_pilot): checks every technical link of the pipeline on
the artefacts the pilot produced. TECHNICAL VALIDATION ONLY: the pilot trains for a few
episodes; its traffic numbers and exploitability estimates are not scientific results.

    python scripts/revision/pilot_check.py <campaign_dir>

Checks:
  * every pilot run has DONE.json, and the SHA-256 of each output listed there matches;
  * training: history.csv has the requested number of episodes, training_state.pt and
    model.pt load, and the checkpointed actor equals the saved model;
  * evaluation: every condition is present with harmonised metrics, vehicle conservation
    holds in every condition, and re-running the greedy evaluation from model.pt
    reproduces eval.json exactly (deterministic, seeded evaluation);
  * best response: all 12 agents present with finite gains and confidence intervals;
    the cost per best-response training episode and per evaluation episode is measured;
  * resumption: resume_report.json (pilot_resume.py) has no failure;
  * export: a manifest is written on a copy of the campaign, verified, exported to a ZIP,
    restored elsewhere and verified again (the path used for Colab -> repository import).
Writes <campaign_dir>/pilot_report.json; exits with status 1 on any failure.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import atomic_json, load_run  # noqa: E402
from export_results import export, restore  # noqa: E402
from manifest import verify, write  # noqa: E402

CONDITIONS = ["nominal_stochastic", "nominal_greedy", "obs_noise_0.1", "comm_fail_0.3", "flow_2000", "flow_2500",
              "demand_x1.3", "agent_fail_2", "transfer_hangzhou"]
HARMONISED = ["att_all", "avg_wait_all", "n_completed", "n_in_network", "n_entry_backlog", "conservation_ok",
              "spillback_frac", "delay_completed"]


def check_run(rd: Path, fails: list[str]) -> dict:
    info = {"run": str(rd)}
    done = json.loads((rd / "DONE.json").read_text())
    for f, h in done["outputs"].items():
        if hashlib.sha256((rd / f).read_bytes()).hexdigest() != h:
            fails.append(f"{rd}: {f} changed after DONE.json")
    conf = json.loads((rd / "config.json").read_text())
    hist = pd.read_csv(rd / "history.csv")
    if len(hist) != conf["args"]["episodes"]:
        fails.append(f"{rd}: history has {len(hist)} episodes, expected {conf['args']['episodes']}")
    st = torch.load(rd / "training_state.pt", weights_only=False)
    md = torch.load(rd / "model.pt", weights_only=False)
    if not all(torch.equal(st["actor"][k], md["actor"][k]) for k in md["actor"]):
        fails.append(f"{rd}: checkpointed actor != saved model")
    ev = json.loads((rd / "eval.json").read_text())
    for c in CONDITIONS:
        if c not in ev:
            fails.append(f"{rd}: evaluation condition {c} missing")
            continue
        miss = [k for k in HARMONISED if k not in ev[c]]
        if miss:
            fails.append(f"{rd}: {c} lacks harmonised metrics {miss}")
        elif ev[c]["conservation_ok"] != 1.0:
            fails.append(f"{rd}: {c} violates vehicle conservation")
    tr, _ = load_run(rd)
    seeds = [conf["args"]["eval_seed_base"] + 1000 * 1]
    again = tr.evaluate(greedy=True, seeds=seeds)
    same = all((again[k] == ev["nominal_greedy"][k]) or (isinstance(again[k], float) and math.isnan(again[k]))
               for k in ("avg_travel_time", "avg_wait_all", "n_completed", "J_sum"))
    info["greedy_eval_reproduced"] = bool(same)
    if not same:
        fails.append(f"{rd}: greedy evaluation not reproduced from model.pt")
    nc = json.loads((rd / "nashconv.json").read_text())
    per = nc.get("per_agent", [])
    if len(per) != tr.N:
        fails.append(f"{rd}: best response covers {len(per)} agents, expected {tr.N}")
    if any(not math.isfinite(r["gain"]) or not math.isfinite(r["gain_se_paired"]) for r in per):
        fails.append(f"{rd}: non-finite best-response gain")
    br_ep, ev_ep = nc["br_episodes"], nc["eval_episodes"]
    info["br_cost"] = {"train_s_per_episode": sum(r["train_s"] for r in per) / max(1, len(per) * br_ep),
                       "eval_s_per_episode": sum(r["eval_s"] for r in per) / max(1, len(per) * ev_ep),
                       "base_eval_s_per_episode": (nc.get("base_eval_s") or float("nan")) / max(1, ev_ep)}
    info["train_s_per_episode"] = float(hist["wall_s"].median())
    info["sim_share"] = float(hist["sim_s"].sum() / hist["wall_s"].sum())
    info["eval_time_s"] = ev.get("eval_time_s")
    return info


def main(cdir: str) -> None:
    d = Path(cdir)
    fails: list[str] = []
    rep = {"label": "TECHNICAL VALIDATION ONLY - not scientific results", "runs": []}
    runs = sorted(p.parent for p in (d / "runs").glob("*/seed*/DONE.json"))
    if not runs:
        fails.append("no completed pilot run")
    for rd in runs:
        rep["runs"].append(check_run(rd, fails))
    rr = d / "resume/resume_report.json"
    if not rr.exists():
        fails.append("resume test did not run")
    else:
        r = json.loads(rr.read_text())
        rep["resume"] = r["checks"]
        fails += [f"resume: {x}" for x in r["failures"]]
    with tempfile.TemporaryDirectory() as td:  # manifest -> export -> restore -> verify, on a copy
        cp = Path(td) / "root" / d.name
        shutil.copytree(d, cp, ignore=shutil.ignore_patterns("pilot_report.json", "MANIFEST.json"))
        write(cp, d.name)
        if verify(cp):
            fails.append("manifest round trip failed")
        z = Path(td) / "export.zip"
        export(cp.parent, [d.name], z, checkpoints=False)
        restore(z, Path(td) / "restored")
        rep["export_zip_mb"] = z.stat().st_size / 1e6
        rep["export_restore_ok"] = not verify(Path(td) / "restored" / d.name, allow_missing_checkpoints=True)
        if not rep["export_restore_ok"]:
            fails.append("export/restore round trip failed")
    rep["failures"] = fails
    rep["passed"] = not fails
    atomic_json(rep, d / "pilot_report.json")
    print(json.dumps(rep, indent=1))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main(sys.argv[1])
